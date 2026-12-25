// grid_mg_levels.h  (the HMC's multigrid on Grid's library multigrid classes)
//
// GridMGLevels: the three-level fp32 multigrid of the HMC's light-quark rungs (settings in
// grid_mg_params.h), every level below the fine one assembled from Grid's multigrid library
// classes. In the HMC it is GridMGHierarchy's coarse levels: GridMGHierarchy makes the level-1
// near-null vectors and calls Build(); the rung solvers call OuterSolve().
//
// Grid's ready-made chain (PVdagMMultiGridCoarsening / PVdagMMultiGridSolver,
// PVdagMMultiGrid.h) asserts a 5D fine grid and hard-codes the domain-wall Pauli-Villars
// operator, so it cannot take a 4D Wilson-clover Schur operator on the Odd checkerboard. This
// file composes the classes underneath it, the way that chain does, for that operator:
//
//   piece                                 Grid class
//   coarse operators L1, L2               MultiGeneralCoarsenedOperator (unvectorised coarse
//                                         space, batched-GEMM apply on a D+1 grid)
//   transfers L1, L2                      MultiRHSBlockProject
//   V-cycles                              MrhsTwoLevelMG, MrhsCoarseThreeLevelPrec
//   Krylov (smoothers, coarse solves)     PrecGeneralisedConjugateResidualNonHermitian
//   outer Krylov (OuterSolve)             MrhsPGCRNonHermitian
//   the same, cycles in fp32              MrhsMixedPrecPGCRNonHermitian
//     (OuterSolveF, GRID_MG_OUTER_FP32)
//   fp64/fp32 seam                        MrhsMixedPrecPreconditioner
//   coarsest level                        Bottom::Dense: DenseCoarseMatrix (exact inverse of A2)
//                                         Bottom::GCR: one PGCR pass (coarse2_tol) on A2 + shift
//                                         Bottom::GCRStrong: the same with coarse2_strong_*
//                                         Bottom::GCREvenOdd: GCR's settings on the even-odd
//                                         Schur complement of A2 + coarse2_shift
//
// Every numerical setting is GridMGParams' (blocks, basis sizes, shifts, smoother and coarse
// steps and tolerances, outer restart length). The coarsening's probe momenta are the class's
// (MultiGeneralCoarsenedOperator::CoarsenMomenta, K ~ L/3): the 9-point level-1 stencil does not
// hold the 2-hop Schur operator exactly, so the truncated coarse operator depends on them
// (Galerkin defect, see CertifyLevel1).
//
// The level-1 near-null vectors are an INPUT to Build() (GridMGHierarchy makes them with
// GridMG::create_subspace_gcr): Grid's own generator, Aggregation::CreateSubspaceGCR, draws
// its noise on the Even checkerboard whatever the aggregation's parity, so it cannot be used on
// the Odd operator as it stands.
//
// Lifetimes: grids are created in the constructor and outlive every level object; the coarse
// operators hold their D+1 grid by pointer (SetGrid) and must let go before it dies, which
// DestroyLevels() and the member order guarantee. The dense bottom is made at the first build
// and re-imported by every later one, so that no build hands new device memory to MPI (freed
// memory that MPI has seen does not come back to the device: DestroyLevels).
//
// Refresh modes: Recoarsen() renews the coarse levels in place on a new gauge field, with the
// level-1 basis kept (recoarsen) or replaced by a refreshed one (GridMGHierarchy's refresh);
// Build() is the cold path.
//
// Requires MultiGeneralCoarsenedOperator::CoarsenOperator to give its probe phases the
// subspace's checkerboard, as this tree's Grid does; without it the Odd coarsening aborts in
// CBFromExpression.

#pragma once

#include <Grid/Grid.h>
#include <Grid/algorithms/multigrid/EvenOddCoarseOperator.h>
#include <Grid/algorithms/multigrid/PVdagMMultiGrid.h>  // MrhsMultiGrid.h, DenseCoarseMatrix.h,
                                                         // ShiftedLinearOperator (PVdagMOperators.h)
#include <Grid/algorithms/multigrid/MrhsMixedPrecPGCR.h>

#include "grid_mg_params.h"
#include "mg_solvers.h"  // GridMG::CountingLinearOperator, OpCounts

#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Grid {

// GRID_MG_MEM_LOG (GridMGParams::mem_log; logging only, default off): one line of device
// memory at a point of a multigrid setup action (build, recoarsen or refresh), labelled
// "MEMLOG build <n> <where>" with n the caller's setup action count (the label says build for
// every action). Collective: every rank of grid must call it (four reductions). Values in MB,
// as rank 0's value, the maximum and the mean over ranks:
//   used     device memory in use on the rank's GPU (cudaMemGetInfo: total - free)
//   mm       what Grid's MemoryManager holds from the device allocator, in use or in its
//            allocation cache (device allocator bytes minus device free bytes)
//   outside  used - mm: the CUDA context and kernel stacks, library workspaces, the buffers Grid
//            allocates directly (shm comms window), and memory the MPI library still maps
// plus rank 0's MemoryManager allocation cache (part of mm) and the multigrid's resident stores
// (GridMGLevels::DeviceBytes, part of mm). Grid has no value-returning device memory
// query (acceleratorMem() prints), hence the direct call.
inline void GridMGMemLog(GridBase *grid, const std::string &tag, int build,
                         const std::string &where, uint64_t stores)
{
  double used = 0.0;
#if defined(GRID_CUDA)
  size_t free_b = 0, total_b = 0;
  cudaMemGetInfo(&free_b, &total_b);
  used = (double)(total_b - free_b);
#elif defined(GRID_HIP)
  size_t free_b = 0, total_b = 0;
  auto discard = hipMemGetInfo(&free_b, &total_b);
  (void)discard;
  used = (double)(total_b - free_b);
#endif
  const double MB = 1024.0 * 1024.0;
  const double mm = (double)(MemoryManager::DeviceAllocBytes - MemoryManager::DeviceFreeBytes);
  const double cache = (double)MemoryManager::DeviceCacheBytes();
  const double outside = used - mm;
  RealD used_max = used, used_sum = used, out_max = outside, out_sum = outside;
  grid->GlobalMax(used_max);
  grid->GlobalSum(used_sum);
  grid->GlobalMax(out_max);
  grid->GlobalSum(out_sum);
  const double nranks = (double)grid->ProcessorCount();
  // Formatted apart, so std::cout's own format state (which every later line uses) is untouched.
  std::ostringstream os;
  os << std::fixed << std::setprecision(0) << "MEMLOG build " << build << " " << where
     << " used_r0 " << used / MB << " used_max " << used_max / MB << " used_mean "
     << used_sum / nranks / MB << " outside_r0 " << outside / MB << " outside_max "
     << out_max / MB << " outside_mean " << out_sum / nranks / MB << " mm_r0 " << mm / MB
     << " mmcache_r0 " << cache / MB << " stores_r0 " << (double)stores / MB << " (MB)";
  std::cout << GridLogMessage << tag << os.str() << std::endl;
}

class GridMGLevels {
 public:
  static constexpr int kNb1 = 2 * kNbasis;  // level-1 coarse dof per block (gamma5-doubled)
  static constexpr int kNb2 = kNbasis2;     // level-2 coarse dof per block

  // Unvectorised fp32 coarse space, as Grid's PVdagM chain (CoarseScalar_t = sTComplexF).
  typedef sTComplexF CComplexS;
  typedef MultiGeneralCoarsenedOperator<vSpinColourVectorF, CComplexS, kNb1> Level1Op;
  typedef Level1Op::CoarseVector CoarseVector1;
  typedef CoarseVector1::vector_object L1Site;
  typedef MultiGeneralCoarsenedOperator<L1Site, CComplexS, kNb2> Level2Op;
  typedef Level2Op::CoarseVector CoarseVector2;
  typedef MultiRHSBlockProject<LatticeFermionF> Projector1;
  typedef MultiRHSBlockProject<CoarseVector1> Projector2;
  typedef DenseCoarseMatrix<CComplexS, kNb2> DenseBottom;
  typedef PrecGeneralisedConjugateResidualNonHermitian<LatticeFermionF> PGCRF;
  typedef PrecGeneralisedConjugateResidualNonHermitian<CoarseVector1> PGCR1;
  typedef PrecGeneralisedConjugateResidualNonHermitian<CoarseVector2> PGCR2;
  typedef CommunicationAvoidingGCR<CoarseVector2> CAGCR2;
  typedef MrhsTwoLevelMG<LatticeFermionF, CoarseVector1, PGCRF, Projector1> VCycleF;
  typedef MrhsCoarseThreeLevelPrec<CoarseVector1, CoarseVector2> VCycle1;
  typedef MrhsMixedPrecPreconditioner<LatticeFermionD, LatticeFermionF> Seam;
  // Even-odd preconditioned coarse solves (GRID_MG_COARSE_EO, Bottom::GCREvenOdd).
  typedef EvenOddCoarseOperator<Level1Op, kNb1> EvenOdd1;
  typedef EvenOddCoarseOperator<Level2Op, kNb2> EvenOdd2;
  typedef EvenOddCoarseCycle<EvenOdd1, CoarseVector1, CoarseVector2> EvenOddCycle1;
  typedef EvenOddCoarseSolve<EvenOdd1, CoarseVector1> EvenOddSolve1;
  typedef EvenOddCoarseSolve<EvenOdd2, CoarseVector2> EvenOddSolve2;

  enum class Bottom { Dense = 0, GCR = 1, GCRStrong = 2, GCREvenOdd = 3 };
  static const char *BottomName(Bottom b)
  {
    return b == Bottom::Dense       ? "dense"
           : b == Bottom::GCR       ? "gcr"
           : b == Bottom::GCRStrong ? "gcr-strong"
                                    : "gcr-eo";
  }

  struct BuildTimes {
    double l1_coarsen = 0, l2_vectors = 0, l2_coarsen = 0, dense = 0, chains = 0, total = 0;
    bool l2_kept = false;  // Recoarsen with keep_level2: no level-2 vectors were made
  };

  // schurF: the fp32 Schur operator at the donor mass (its gauge field imported by the caller);
  //   any LinearOperatorBase on the fp32 red-black grid (Op = Mpc).
  // RBGridF / RBGridD: the fp32 and fp64 red-black fine grids (the seam converts between them).
  // with_dense / with_gcr / with_gcr_strong / with_gcr_eo: which coarsest-level chains to build
  //   (at least one).
  // counts: the operator-application tallies the solve chains write (the HMC's per-solve log
  //   line), owned by the caller and outliving this object: fine = Mpc applications of the
  //   V-cycle and fine smoother, coarse = level-1 applications of the level-1 solve, its
  //   smoother and the level-2 cycle.
  GridMGLevels(LinearOperatorBase<LatticeFermionF> &schurF, GridBase *GridF,
               GridBase *RBGridF, GridBase *RBGridD, int cb, const GridMGParams &params,
               bool with_dense, bool with_gcr, bool with_gcr_strong, bool with_gcr_eo,
               std::string name, GridMG::OpCounts &counts)
      : schurF_(schurF), GridF_(GridF), RBGridF_(RBGridF), RBGridD_(RBGridD), cb_(cb),
        params_(params), with_dense_(with_dense), with_gcr_(with_gcr),
        with_gcr_strong_(with_gcr_strong), with_gcr_eo_(with_gcr_eo), name_(std::move(name)),
        counts_(&counts), countedSchurF_(schurF, counts_->fine)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
    GRID_ASSERT(with_dense_ || with_gcr_ || with_gcr_strong_ || with_gcr_eo_);
    const Coordinate fine = GridF_->GlobalDimensions();
    const Coordinate procs = GridF_->_processors;
    GRID_ASSERT(fine.size() == 4);
    Coordinate c1 = fine, c2 = fine, ones4(std::vector<int>({1, 1, 1, 1}));
    for (int d = 0; d < 4; ++d) {
      GRID_ASSERT(fine[d] % params_.block[d] == 0);
      c1[d] = fine[d] / params_.block[d];
      GRID_ASSERT(c1[d] % params_.block2[d] == 0);
      c2[d] = c1[d] / params_.block2[d];
    }
    GRID_ASSERT(params_.block[0] % 2 == 0);  // the red-black grid halves x
    Coarse1_.reset(new GridCartesian(c1, ones4, procs));
    Coarse2_.reset(new GridCartesian(c2, ones4, procs));
    C1One_.reset(new GridCartesian(Mrhs(c1, 1), Ones5(), Mpi5(procs)));
    C2One_.reset(new GridCartesian(Mrhs(c2, 1), Ones5(), Mpi5(procs)));
    C1Batch_.reset(new GridCartesian(Mrhs(c1, kL2CoarsenBatch), Ones5(), Mpi5(procs)));
    // GRID_MG_STENCIL / GRID_MG_STENCIL2 (grid_mg_params.h): hops 1 = NearestStencilGeometry4D's
    // geometry exactly (9 points, the default), hops 2 = NextToNearestStencilGeometry4D's (33).
    geom1_.reset(new NonLocalStencilGeometry4D(Coarse1_.get(), params_.stencil1_hops));
    geom2_.reset(new NonLocalStencilGeometry4D(Coarse2_.get(), params_.stencil2_hops));
    rng1_.reset(new GridParallelRNG(C1One_.get()));
    if ((params_.coarse_eo && !EvenOdd1::Supports(Coarse1_.get())) ||
        (with_gcr_eo_ && !EvenOdd2::Supports(Coarse2_.get()))) {
      std::cout << GridLogError << Tag() << "an even-odd coarse solve needs even global extents: "
                << "level 1 is " << GridMGParams::CoordinateString(c1) << ", level 2 is "
                << GridMGParams::CoordinateString(c2) << std::endl;
      GRID_ASSERT(0);
    }
    GRID_ASSERT(!params_.coarse_eo || params_.stencil1_hops == 1);
    GRID_ASSERT(!with_gcr_eo_ || params_.stencil2_hops == 1);
    std::cout << GridLogMessage << Tag() << "cb " << (cb_ == Odd ? "Odd" : "Even")
              << " | level-1 " << GridMGParams::CoordinateString(c1) << " (npoint "
              << geom1_->npoint << ", nbasis " << kNb1 << ") level-2 "
              << GridMGParams::CoordinateString(c2) << " (npoint " << geom2_->npoint
              << ", nbasis " << kNb2 << ") | bottoms" << (with_dense_ ? " dense" : "")
              << (with_gcr_ ? " gcr" : "") << (with_gcr_strong_ ? " gcr-strong" : "")
              << (with_gcr_eo_ ? " gcr-eo" : "") << std::endl;
  }

  ~GridMGLevels() { DestroyLevels(); }
  GridMGLevels(const GridMGLevels &) = delete;
  GridMGLevels &operator=(const GridMGLevels &) = delete;

  // Build every level from the given level-1 near-null vectors (fp32, red-black, cb_). The
  // vectors are copied: CoarsenOperator block-orthonormalises its input in place.
  void Build(const std::vector<LatticeFermionF> &l1_vectors)
  {
    GRID_ASSERT((int)l1_vectors.size() == kNb1);
    for (auto &v : l1_vectors) GRID_ASSERT(v.Checkerboard() == cb_);
    const GridMGParams &p = params_;
    DestroyLevels();
    ++actions_;
    const double t0 = Sync();

    // ---- level 1: coarsen the fp32 Schur operator; the projector keeps the basis ----------
    L1_.reset(new Level1Op(*geom1_, Coarse1_.get()));
    P1_.reset(new Projector1());
    {
      std::vector<LatticeFermionF> sub(l1_vectors);
      CoarsenLevel1(sub);
    }
    L1_->SetGrid(C1One_.get());
    linop1_.reset(new NonHermitianLinearOperator<Level1Op, CoarseVector1>(*L1_));
    shifted1_.reset(new ShiftedLinearOperator<CoarseVector1>(p.coarse_shift, *linop1_));
    // The level-1 operator of the solve chains, tallied (the coarsening and the level-2 vector
    // generation below use shifted1_ itself, so builds do not count).
    counted1_.reset(new GridMG::CountingLinearOperator<CoarseVector1>(*shifted1_, counts_->coarse));
    const double t1 = Sync();
    MemLogStep("level-1-coarsened");

    // ---- level 2 near-null vectors: GCR inverse iteration on A1 + coarse_shift ------------
    std::vector<CoarseVector1> psi;
    MakeLevel2Vectors(psi);
    // GRID_MG_KEEP_LEVEL2: the raw vectors outlive the build, for the recoarsens that keep them
    // (a copy: the coarsening below orthonormalises psi in place).
    if (p.keep_level2) psi_kept_ = psi;
    const double t2 = Sync();
    MemLogStep("level-2-vectors");

    // ---- level 2: coarsen A1 + coarse_shift (multiRHS form, batch in the rhs direction) -----
    L2_.reset(new Level2Op(*geom2_, Coarse2_.get()));
    P2_.reset(new Projector2());
    CoarsenLevel2(psi);
    linop2_.reset(new NonHermitianLinearOperator<Level2Op, CoarseVector2>(*L2_));
    shifted2_.reset(new ShiftedLinearOperator<CoarseVector2>(p.coarse2_shift, *linop2_));
    const double t3 = Sync();
    MemLogStep("level-2-coarsened");

    // ---- coarsest level ----------------------------------------------------------------
    // The dense bottom is made at the first build and re-imported at every later one (Import
    // recomputes everything from the operator; its buffers are re-used as they are), so the
    // device buffers its apply hands to MPI (the ring allgather's) keep their addresses; see
    // DestroyLevels and BlockCyclicCommsBuffers (BlockCyclicSumma.h) for why that matters.
    if (with_dense_) {
      if (!dense_) dense_.reset(new DenseBottom(Coarse2_.get()));
      dense_->Import(*L2_);
      denseSolve_.reset(new MrhsDenseCCSolve<DenseBottom, CoarseVector2>(*dense_, 1));
    }
    const double t4 = Sync();
    MemLogStep("dense-bottom");
    if (with_gcr_) {
      gcrBottom_.reset(new PGCR2(p.coarse2_tol, p.coarse2_maxiter, *shifted2_, trivial2_,
                                 p.coarse2_mmax, p.coarse2_nstep));
      gcrBottom_->Level(5);
      gcrBottom_->Name("Cbottom");
      gcrBottom_->SetZeroGuess(1);
      gcrBottom_->SetReductionMode(p.gcr_reduce);
      // GRID_MG_COARSE2_CA: the same coarsest-level solve as s-step minimal residual, s =
      // coarse2_nstep, coarse2_maxiter cycles, one global sum per cycle; the iterate kept is
      // the first of the k <= s step ones below coarse2_tol, as GCR's stopping test.
      if (p.coarse2_ca) {
        caBottom_.reset(new CAGCR2(*shifted2_, p.coarse2_nstep, p.coarse2_maxiter));
        caBottom_->Name("Cbottom");
        caBottom_->SetZeroGuess(1);
        caBottom_->SetTolerance(p.coarse2_tol);
      }
    }
    if (with_gcr_strong_) {
      gcrStrongBottom_.reset(new PGCR2(p.coarse2_strong_tol, p.coarse2_maxiter, *shifted2_,
                                       trivial2_, p.coarse2_strong_mmax, p.coarse2_strong_nstep));
      gcrStrongBottom_->Level(5);
      gcrStrongBottom_->Name("CbottomStrong");
      gcrStrongBottom_->SetZeroGuess(1);
      gcrStrongBottom_->SetReductionMode(p.gcr_reduce);
    }

    if (with_gcr_eo_) {
      eo2_.reset(new EvenOdd2(Coarse2_.get(), C2One_.get(), nullptr));
      gcrEvenOdd_.reset(new PGCR2(p.coarse2_tol, p.coarse2_maxiter, *eo2_, trivial2_,
                                  p.coarse2_mmax, p.coarse2_nstep));
      gcrEvenOdd_->Level(5);
      gcrEvenOdd_->Name("CbottomEO");
      gcrEvenOdd_->SetZeroGuess(1);
      gcrEvenOdd_->SetReductionMode(p.gcr_reduce);
      if (p.coarse2_ca) {
        caEvenOdd_.reset(new CAGCR2(*eo2_, p.coarse2_nstep, p.coarse2_maxiter));
        caEvenOdd_->Name("CbottomEO");
        caEvenOdd_->SetZeroGuess(1);
        caEvenOdd_->SetTolerance(p.coarse2_tol);
        eoBottom_.reset(new EvenOddSolve2(*eo2_, *caEvenOdd_, C2One_.get()));
      } else {
        eoBottom_.reset(new EvenOddSolve2(*eo2_, *gcrEvenOdd_, C2One_.get()));
      }
    }
    if (p.coarse_eo) eo1_.reset(new EvenOdd1(Coarse1_.get(), C1One_.get(), &counts_->coarse));
    ImportEvenOdd();

    // ---- the solve chains, one per coarsest level ---------------------------------------
    shiftedSchurF_.reset(new ShiftedLinearOperator<LatticeFermionF>(p.smoother_shift, countedSchurF_));
    if (with_dense_) MakeChain(chains_[0], *denseSolve_);
    if (with_gcr_) {
      if (caBottom_) MakeChain(chains_[1], *caBottom_);
      else MakeChain(chains_[1], *gcrBottom_);
    }
    if (with_gcr_strong_) MakeChain(chains_[2], *gcrStrongBottom_);
    if (with_gcr_eo_) MakeChain(chains_[3], *eoBottom_);
    const double t5 = Sync();
    MemLogStep("chains");

    built_ = true;
    times_.l1_coarsen = (t1 - t0) / 1.0e6;
    times_.l2_vectors = (t2 - t1) / 1.0e6;
    times_.l2_coarsen = (t3 - t2) / 1.0e6;
    times_.dense = (t4 - t3) / 1.0e6;
    times_.chains = (t5 - t4) / 1.0e6;
    times_.total = (t5 - t0) / 1.0e6;
    times_.l2_kept = false;
    // No log line here: the caller prints this split (Times()) in its own build line.
    if (eo1_) CertifyEvenOdd(1, *eo1_, *shifted1_, C1One_.get());
    if (eo2_) CertifyEvenOdd(2, *eo2_, *shifted2_, C2One_.get());
  }

  // Renew the coarse levels IN PLACE on the fine operator's current gauge field (the caller has
  // imported it): Grid's fixed-basis rebuild, "the cheap HMC maintenance step"
  // (PVdagMMultiGrid.h, PVdagMMultiGridCoarsening::Coarsen with RetainSubspace). No level object
  // is made or freed: CoarsenOperator overwrites the coarse matrices in place and re-imports the
  // basis into the same projector store, the dense bottom re-imports into its own buffers, and
  // the GCR bottoms and the chains hold only references, so they see the new operators as they
  // are. So no new device memory reaches MPI either: the level-1 and level-2 operators exchange
  // halos through PaddedCell's persistent buffers, and the dense setup's transfers use the
  // process's BlockCyclicCommsBuffers (the same reasons as for a Build).
  // Times() gets the split (chains = 0).
  //   basis: a new level-1 basis (GridMGHierarchy's refresh), 2*nbasis fields on cb_; used as
  //     scratch (CoarsenOperator block-orthonormalises it in place) and freed. Null = keep the
  //     current basis (recoarsen): exported from the projector store, where it lives after a
  //     build (block-orthonormal already, so the coarsening's orthonormalisation is the identity
  //     up to rounding).
  //   keep_level2: re-coarsen level 2 with the raw level-2 vectors of the last build (needs
  //     params.keep_level2, which retains them); false = regenerate them as Build does (same
  //     seed). A new level-1 basis changes the level-1 coordinates the kept vectors are written
  //     in, so a refresh must pass false.
  void Recoarsen(std::vector<LatticeFermionF> *basis, bool keep_level2)
  {
    GRID_ASSERT(built_);
    GRID_ASSERT(!keep_level2 || (basis == nullptr && (int)psi_kept_.size() == kNb2));
    ++actions_;
    const double t0 = Sync();

    // ---- level 1 -------------------------------------------------------------------------
    std::vector<LatticeFermionF> exported;
    if (basis == nullptr) {
      exported.reserve(kNb1);
      for (int b = 0; b < kNb1; ++b) {
        exported.emplace_back(RBGridF_);
        exported.back().Checkerboard() = cb_;
      }
      P1_->SetHalfBasis(false);
      P1_->ExportFineGridVectors(exported, P1_->BLAS_V);
      basis = &exported;
    }
    GRID_ASSERT((int)basis->size() == kNb1);
    for (auto &v : *basis) GRID_ASSERT(v.Checkerboard() == cb_);
    CoarsenLevel1(*basis);  // L1_ stays on C1One_: the single-RHS coarsening never uses it
    const double t1 = Sync();
    MemLogStep("level-1-coarsened");

    // ---- level 2 -------------------------------------------------------------------------
    std::vector<CoarseVector1> psi;
    if (keep_level2) {
      psi = psi_kept_;  // a copy: the coarsening orthonormalises psi in place
    } else {
      MakeLevel2Vectors(psi);
      if (params_.keep_level2) psi_kept_ = psi;
    }
    const double t2 = Sync();
    MemLogStep("level-2-vectors");
    CoarsenLevel2(psi);
    const double t3 = Sync();
    MemLogStep("level-2-coarsened");

    ImportEvenOdd();

    // ---- coarsest level (the GCR bottoms reference L2_ through shifted2_: nothing to do) ---
    if (with_dense_) dense_->Import(*L2_);
    const double t4 = Sync();
    MemLogStep("dense-bottom");

    times_.l1_coarsen = (t1 - t0) / 1.0e6;
    times_.l2_vectors = (t2 - t1) / 1.0e6;
    times_.l2_coarsen = (t3 - t2) / 1.0e6;
    times_.dense = (t4 - t3) / 1.0e6;
    times_.chains = 0.0;
    times_.total = (t4 - t0) / 1.0e6;
    times_.l2_kept = keep_level2;
  }

  // The fp64 preconditioner an outer MrhsPGCRNonHermitian uses (the fp64/fp32 seam).
  MrhsLinearFunction<LatticeFermionD> &Preconditioner(Bottom b)
  {
    Chain &c = chains_[(int)b];
    GRID_ASSERT(built_ && c.seam);
    return *c.seam;
  }
  bool Has(Bottom b) const
  {
    return b == Bottom::Dense       ? with_dense_
           : b == Bottom::GCR       ? with_gcr_
           : b == Bottom::GCRStrong ? with_gcr_strong_
                                    : with_gcr_eo_;
  }

  // The fine smoother's orthogonalisation window for the solves that follow on the chain of
  // coarsest level b; 0 = the hierarchy's own (GRID_MG_SMOOTHER_MMAX). Solves of different
  // masses share a chain, so each solve sets it.
  void SetSmootherWindow(Bottom b, int window)
  {
    Chain &c = chains_[(int)b];
    GRID_ASSERT(built_ && c.smootherF && window >= 0);
    c.smootherF->SetWindow(window > 0 ? window : params_.smoother_mmax);
  }

  // GCR steps of the chains (GRID_MG_GCR_REDUCE=fused) whose |q|^2 had to be re-measured,
  // since the last Build (which makes the solvers anew).
  uint64_t ReductionFallbacks() const
  {
    uint64_t n = gcrBottom_ ? gcrBottom_->ReductionFallbacks() : 0;
    if (gcrStrongBottom_) n += gcrStrongBottom_->ReductionFallbacks();
    if (gcrEvenOdd_) n += gcrEvenOdd_->ReductionFallbacks();
    for (const Chain &c : chains_) {
      if (c.smootherF) n += c.smootherF->ReductionFallbacks();
      if (c.coarse1Solver) n += c.coarse1Solver->ReductionFallbacks();
      if (c.l1Smoother) n += c.l1Smoother->ReductionFallbacks();
    }
    return n;
  }

  // One fp64 Mpc solve of linop x = b from a zero guess at tolerance tol: Grid's outer Krylov
  // (MrhsPGCRNonHermitian, Nrhs 1, GridMGParams' outer restart length) preconditioned by the
  // chain of the chosen coarsest level. Returns the outer iteration count. The caller checks the
  // true residual. The PGCR classes print every step on GridLogMessage, which --log cannot turn
  // off: muted for the solve, restored after. MrhsPGCR applies the operator once more at
  // convergence for its own (muted) log line.
  int OuterSolve(LinearOperatorBase<LatticeFermionD> &linop, const LatticeFermionD &b,
                 LatticeFermionD &x, RealD tol, Bottom bottom, const std::string &name)
  {
    const GridMGParams &p = params_;
    x = Zero();
    x.Checkerboard() = b.Checkerboard();
    MrhsPGCRNonHermitian<LatticeFermionD> gcr(tol, p.outer_maxiter, linop, Preconditioner(bottom),
                                              p.outer_mmax, p.outer_nstep);
    gcr.Name("Fouter " + name);
    gcr.SetZeroGuess(1);
    std::vector<LatticeFermionD> vb(1, b), vx(1, x);
    {
      MuteSolverLog mute;
      gcr(vb, vx);
    }
    x = vx[0];
    x.Checkerboard() = b.Checkerboard();
    return gcr.steps;
  }

  // What OuterSolveF did, for the caller's log line.
  struct OuterStatsF {
    int iterations = 0;          // PGCR steps, both precisions
    int fp64_updates = 0;        // fp64 residuals after an fp32 cycle
    RealD worst_ratio = 0.0;     // largest fp64 residual / the fp32 cycle's own (1: in step)
    bool fp64_fallback = false;  // linopF was found not to be linop: finished in fp64
  };
  // OuterSolve with the restart cycles in fp32 (GRID_MG_OUTER_FP32=1): linopF is linop in fp32,
  // preconditioned by the V-cycle itself (no seam), and linop gives the fp64 residual at every
  // restart, which decides convergence at the same tolerance. If that residual shows linopF to
  // be another operator (MrhsMixedPrecPGCRNonHermitian::Mismatch), the solve says so and is
  // finished by the fp64 GCR of OuterSolve from the iterate it reached.
  OuterStatsF OuterSolveF(LinearOperatorBase<LatticeFermionD> &linop,
                          LinearOperatorBase<LatticeFermionF> &linopF, const LatticeFermionD &b,
                          LatticeFermionD &x, RealD tol, Bottom bottom, const std::string &name)
  {
    const GridMGParams &p = params_;
    MrhsLinearFunction<LatticeFermionD> &precD = Preconditioner(bottom);  // asserts the chain
    Chain &c = chains_[(int)bottom];
    OuterStatsF st;
    std::vector<LatticeFermionD> vb(1, b), vx(1, x);
    vx[0].Checkerboard() = b.Checkerboard();
    {
      MrhsMixedPrecPGCRNonHermitian<LatticeFermionD, LatticeFermionF> gcr(
          tol, p.outer_maxiter, linop, linopF, *c.vcycleF, p.outer_mmax, p.outer_nstep, RBGridF_,
          c.seam->_ws_d2f, c.seam->_ws_f2d);
      gcr.Name("FouterF " + name);
      gcr.SetZeroGuess(1);
      {
        MuteSolverLog mute;
        gcr(vb, vx);
      }
      st.iterations = gcr.steps;
      st.fp64_updates = gcr.ResidualUpdates;
      st.worst_ratio = gcr.WorstRatio;
      st.fp64_fallback = gcr.Mismatch;
    }
    if (st.fp64_fallback) {
      std::cout << GridLogMessage << Tag() << name << ": after " << st.iterations
                << " fp32 outer steps the fp64 residual is " << st.worst_ratio
                << " times the fp32 one or did not fall: the fp32 operator is not the fp64 one "
                << "(gauge field or mass). Finishing this solve in fp64" << std::endl;
      MrhsPGCRNonHermitian<LatticeFermionD> gcr(tol, p.outer_maxiter, linop, precD, p.outer_mmax,
                                                p.outer_nstep);
      gcr.Name("Fouter " + name);
      MuteSolverLog mute;
      gcr(vb, vx);
      st.iterations += gcr.steps;
    }
    x = vx[0];
    x.Checkerboard() = b.Checkerboard();
    return st;
  }

  // Free every level object (coarse operators, transfers, chains); the grids stay, and so does
  // the dense bottom, re-imported by the next Build (DestroyLevels says why). The caller's
  // rebuild frees the old levels before it makes new near-null vectors.
  void Release() { DestroyLevels(); }

  // GridLogMessage off for a scope, its previous state restored on exit.
  struct MuteSolverLog {
    int was;
    MuteSolverLog() : was(GridLogMessage.isActive()) { GridLogMessage.Active(0); }
    ~MuteSolverLog() { GridLogMessage.Active(was); }
  };

  // ---- diagnostics -------------------------------------------------------------------------
  // Level-1 Galerkin defect ||A1 x - P^dag Mpc P x|| / ||A1 x|| on a random coarse vector,
  // through the transfer the solve uses. At hops 1 the 9-point stencil cannot hold the 2-hop
  // Mpc, so this is a truncation error, not rounding; with GRID_MG_STENCIL=exact (33 points) it
  // is rounding.
  RealD CertifyLevel1()
  {
    GRID_ASSERT(built_);
    CoarseVector1 xc(C1One_.get()), Acx(C1One_.get()), PtAPx(C1One_.get());
    GridParallelRNG cRNG(C1One_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({21, 22, 23, 24}));
    random(cRNG, xc);
    L1_->M(xc, Acx);
    std::vector<LatticeFermionF> Px(1, RBGridF_), APx(1, RBGridF_);
    Px[0].Checkerboard() = cb_;
    APx[0].Checkerboard() = cb_;
    P1_->blockPromote(Px, xc);
    Px[0].Checkerboard() = cb_;
    schurF_.Op(Px[0], APx[0]);
    P1_->blockProject(APx, PtAPx);
    CoarseVector1 d(C1One_.get());
    d = Acx - PtAPx;
    return std::sqrt(norm2(d) / norm2(Acx));
  }
  // Level-2 Galerkin defect against A1 + coarse_shift (what level 2 coarsened). Exact (fp32
  // rounding) when level 2's stencil is at least level 1's (9 on 9, 33 on 33 points).
  RealD CertifyLevel2()
  {
    GRID_ASSERT(built_);
    CoarseVector2 xc(C2One_.get()), Acx(C2One_.get()), PtAPx(C2One_.get());
    GridParallelRNG cRNG(C2One_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({31, 32, 33, 34}));
    random(cRNG, xc);
    L2_->M(xc, Acx);
    CoarseVector1 Px(C1One_.get()), APx(C1One_.get());
    P2_->blockPromote(Px, xc);
    shifted1_->Op(Px, APx);
    P2_->blockProject(APx, PtAPx);
    CoarseVector2 d(C2One_.get());
    d = Acx - PtAPx;
    return std::sqrt(norm2(d) / norm2(Acx));
  }
  // ---- diagnostics of the recoarsen path (test_grid_mg_odd --recoarsen-check; read only) ----
  // The level-1 and level-2 operators and the dense bottom applied to fixed random vectors: the
  // test keeps a snapshot after a build and compares after a Recoarsen on the same gauge field.
  CoarseVector1 DiagL1Action()
  {
    GRID_ASSERT(built_);
    CoarseVector1 x(C1One_.get()), y(C1One_.get());
    GridParallelRNG cRNG(C1One_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({41, 42, 43, 44}));
    random(cRNG, x);
    L1_->M(x, y);
    return y;
  }
  CoarseVector2 DiagL2Action()
  {
    GRID_ASSERT(built_);
    CoarseVector2 x(C2One_.get()), y(C2One_.get());
    GridParallelRNG cRNG(C2One_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({51, 52, 53, 54}));
    random(cRNG, x);
    L2_->M(x, y);
    return y;
  }
  CoarseVector2 DiagDenseAction()
  {
    GRID_ASSERT(built_ && dense_);
    CoarseVector2 x(Coarse2_.get()), y(Coarse2_.get());
    GridParallelRNG cRNG(Coarse2_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({61, 62, 63, 64}));
    random(cRNG, x);
    (*dense_)(x, y);
    return y;
  }
  // The stored level-1 basis as Recoarsen(nullptr, ...) exports it from the projector.
  std::vector<LatticeFermionF> DiagExportBasis()
  {
    GRID_ASSERT(built_);
    std::vector<LatticeFermionF> v;
    v.reserve(kNb1);
    for (int b = 0; b < kNb1; ++b) {
      v.emplace_back(RBGridF_);
      v.back().Checkerboard() = cb_;
    }
    const bool half = P1_->HalfBasis;
    P1_->SetHalfBasis(false);
    P1_->ExportFineGridVectors(v, P1_->BLAS_V);
    P1_->SetHalfBasis(half);
    return v;
  }
  // max over vecs of |v - P P^dag v| / |v| through the level-1 transfer the solves use: how far
  // the vectors lie from the span of the stored basis (fp32 rounding if inside it).
  RealD DiagSpanDefect(const std::vector<LatticeFermionF> &vecs)
  {
    GRID_ASSERT(built_);
    RealD worst = 0.0;
    for (const auto &v : vecs) {
      std::vector<LatticeFermionF> f(1, v), g(1, RBGridF_);
      f[0].Checkerboard() = cb_;
      g[0].Checkerboard() = cb_;
      CoarseVector1 c(C1One_.get());
      P1_->blockProject(f, c);
      P1_->blockPromote(g, c);
      g[0].Checkerboard() = cb_;
      LatticeFermionF d(RBGridF_);
      d.Checkerboard() = cb_;
      d = g[0] - f[0];
      worst = std::max(worst, (RealD)std::sqrt(norm2(d) / norm2(f[0])));
    }
    return worst;
  }
  // The level-1 Galerkin defect on the coarse image of a fine vector, x = P^dag v (v a raw
  // near-null vector: the low modes the coarse correction exists for, which a random x does not
  // probe): {|A1 x - P^dag Mpc P x| / |P^dag Mpc P x|, |A1 x| / |x|, |P^dag Mpc P x| / |x|}.
  std::vector<RealD> DiagGalerkinOn(const LatticeFermionF &v)
  {
    GRID_ASSERT(built_);
    std::vector<LatticeFermionF> f(1, v), Px(1, RBGridF_), APx(1, RBGridF_);
    f[0].Checkerboard() = cb_;
    Px[0].Checkerboard() = cb_;
    APx[0].Checkerboard() = cb_;
    CoarseVector1 xc(C1One_.get()), Acx(C1One_.get()), PtAPx(C1One_.get()), d(C1One_.get());
    P1_->blockProject(f, xc);
    L1_->M(xc, Acx);
    P1_->blockPromote(Px, xc);
    Px[0].Checkerboard() = cb_;
    schurF_.Op(Px[0], APx[0]);
    P1_->blockProject(APx, PtAPx);
    d = Acx - PtAPx;
    const RealD nx = norm2(xc), nA = norm2(Acx), nG = norm2(PtAPx);
    return {std::sqrt(norm2(d) / nG), std::sqrt(nA / nx), std::sqrt(nG / nx)};
  }
  // GRID_MG_DIAG_HMC: the coarse operator against an fp64 fine operator on RBGridD (the rung
  // solver's Mpc), on a random coarse vector x through the solve's transfer:
  //   {|A1 x - P^dag MpcD P x| / |A1 x|,  |MpcF P x - MpcD P x| / |MpcD P x|}
  // the Galerkin defect against the solver's operator, and how far the hierarchy's own fp32 fine
  // operator is from it (fp32 rounding if both hold the same gauge field and mass).
  std::vector<RealD> DiagVsOperatorD(LinearOperatorBase<LatticeFermionD> &linopD)
  {
    GRID_ASSERT(built_);
    if (!wsDF_) {
      wsDF_.reset(new precisionChangeWorkspace(RBGridD_, RBGridF_));
      wsFD_.reset(new precisionChangeWorkspace(RBGridF_, RBGridD_));
    }
    CoarseVector1 xc(C1One_.get()), Acx(C1One_.get()), PtAPx(C1One_.get()), d(C1One_.get());
    GridParallelRNG cRNG(C1One_.get());
    cRNG.SeedFixedIntegers(std::vector<int>({81, 82, 83, 84}));
    random(cRNG, xc);
    L1_->M(xc, Acx);
    std::vector<LatticeFermionF> Px(1, RBGridF_), APx(1, RBGridF_);
    Px[0].Checkerboard() = cb_;
    P1_->blockPromote(Px, xc);
    Px[0].Checkerboard() = cb_;
    LatticeFermionD PxD(RBGridD_), APxD(RBGridD_);
    precisionChange(PxD, Px[0], *wsDF_);
    PxD.Checkerboard() = cb_;
    APxD.Checkerboard() = cb_;
    linopD.Op(PxD, APxD);
    precisionChange(APx[0], APxD, *wsFD_);
    APx[0].Checkerboard() = cb_;
    LatticeFermionF ownF(RBGridF_), diffF(RBGridF_);
    ownF.Checkerboard() = cb_;
    diffF.Checkerboard() = cb_;
    schurF_.Op(Px[0], ownF);
    diffF = ownF - APx[0];
    const RealD mismatch = std::sqrt(norm2(diffF) / norm2(APx[0]));
    P1_->blockProject(APx, PtAPx);
    d = Acx - PtAPx;
    return {std::sqrt(norm2(d) / norm2(Acx)), mismatch};
  }
  // Device memory held outside Grid's memory manager (BLAS stores, not evictable).
  uint64_t DeviceBytes()
  {
    uint64_t b = 0;
    if (P1_) b += P1_->DeviceBytes();
    if (P2_) b += P2_->DeviceBytes();
    if (L1_) b += L1_->DeviceBytes();
    if (L2_) b += L2_->DeviceBytes();
    if (eo1_) b += eo1_->DeviceBytes();
    if (eo2_) b += eo2_->DeviceBytes();
    if (dense_) b += dense_->DeviceBytes();
    // The dense setup's persistent transfer buffers (process-wide, kept between builds).
    if (with_dense_) b += BlockCyclicCommsBuffers::DeviceBytes();
    return b;
  }
  const BuildTimes &Times() const { return times_; }

 private:
  // Coarsening batches: level 1 projects this many phased basis vectors per call (fine fields
  // held: one per batch slot); level 2 carries this many in the rhs direction of its D+1 grid.
  static constexpr int kL1CoarsenBatch = 12;
  static constexpr int kL2CoarsenBatch = 16;

  struct Chain {
    std::unique_ptr<PGCR1> l1Smoother;
    std::unique_ptr<VCycle1> vcycle1;
    std::unique_ptr<EvenOddCycle1> eoCycle1;  // instead of vcycle1 with GRID_MG_COARSE_EO
    std::unique_ptr<PGCR1> coarse1Solver;
    std::unique_ptr<EvenOddSolve1> eoSolve1;  // around coarse1Solver with GRID_MG_COARSE_EO
    std::unique_ptr<PGCRF> smootherF;
    std::unique_ptr<VCycleF> vcycleF;
    std::unique_ptr<Seam> seam;
    void reset()
    {
      seam.reset();
      vcycleF.reset();
      smootherF.reset();
      eoSolve1.reset();
      coarse1Solver.reset();
      eoCycle1.reset();
      vcycle1.reset();
      l1Smoother.reset();
    }
  };

  double Sync()
  {
    accelerator_barrier();
    GridF_->Barrier();
    return usecond();
  }

  // ---- the build steps Build and Recoarsen share ------------------------------------------
  // Level-1 coarsening of the fp32 Schur operator into L1_ and P1_ (both made by the caller,
  // or kept from a build). Consumes sub: CoarsenOperator block-orthonormalises it in place and
  // imports it into P1_'s store, after which the fields are freed, then the projector scratch.
  void CoarsenLevel1(std::vector<LatticeFermionF> &sub)
  {
    L1_->CoarsenOperator(schurF_, sub, Coarse1_.get(), kL1CoarsenBatch, *P1_);
    sub.clear();
    P1_->ReleaseScratch();
    if (params_.half_basis) P1_->SetHalfBasis(true);  // the coarsening was its last fp32 use
  }
  // Level-2 near-null vectors: GCR inverse iteration on A1 + coarse_shift. As
  // GridMG::create_subspace_gcr (zero guess), on Grid's PGCR. The level-1 operator
  // applies only on its D+1 grid, so the iteration runs at Nrhs 1 (L1_ on C1One_) and each
  // vector is then extracted to the D dimensional level-1 grid the coarsening takes. The RNG is
  // reseeded every time: a build is a pure function of the gauge field and the parameters.
  void MakeLevel2Vectors(std::vector<CoarseVector1> &psi)
  {
    const GridMGParams &p = params_;
    psi.clear();
    psi.reserve(kNb2);
    rng1_->SeedFixedIntegers(std::vector<int>({p.seed + 4, p.seed + 5, p.seed + 6, p.seed + 7}));
    PGCR1 gen(p.l2_subspace_tol, p.l2_subspace_maxiter, *shifted1_, trivial1_, p.l2_subspace_mmax,
              p.l2_subspace_nstep);
    gen.Level(4);  // Level() renames, so it comes before Name()
    gen.Name("L2vectors");
    gen.SetZeroGuess(1);
    CoarseVector1 noise(C1One_.get()), guess(C1One_.get());
    MuteSolverLog mute;  // the PGCR's per-step lines
    for (int b = 0; b < kNb2; ++b) {
      gaussian(*rng1_, noise);
      RealD scale = std::pow(norm2(noise), -0.5);
      noise = scale * noise;
      for (int i = 0; i < p.l2_subspace_rounds; ++i) {
        guess = Zero();
        gen(noise, guess);
        scale = std::pow(norm2(guess), -0.5);
        noise = scale * guess;
      }
      psi.emplace_back(Coarse1_.get());
      ExtractSliceFast(psi.back(), noise, 0, 0);
    }
  }
  // Level-2 coarsening of A1 + coarse_shift into L2_ and P2_ (multiRHS form: L1_ moves to the
  // batch grid for it), then both operators back on their Nrhs-1 solve grids. Consumes psi.
  void CoarsenLevel2(std::vector<CoarseVector1> &psi)
  {
    L1_->SetGrid(C1Batch_.get());
    L2_->CoarsenOperator(*shifted1_, C1Batch_.get(), psi, Coarse2_.get(), *P2_);
    P2_->ReleaseScratch();
    psi.clear();
    L1_->SetGrid(C1One_.get());
    L2_->SetGrid(C2One_.get());
  }

  // The even-odd operators' matrices, from the current coarse operators; then level 1 in 16-bit
  // storage (GRID_MG_COARSE_HALF): nothing reads its fp32 matrix until the next coarsening.
  void ImportEvenOdd()
  {
    if (eo1_) eo1_->Import(*L1_, params_.coarse_shift);
    if (eo2_) eo2_->Import(*L2_, params_.coarse2_shift);
    if (params_.coarse_half) L1_->SetHalfLinks(true);
  }
  // How exact an even-odd operator's elimination is, on fixed random fields, and the time of an
  // application against one of the full operator. Stops the run if the elimination is wrong.
  template <class EvenOddOp, class Field>
  void CertifyEvenOdd(int level, EvenOddOp &op, LinearOperatorBase<Field> &full, GridBase *one)
  {
    Field b(one), y(one);
    GridParallelRNG cRNG(one);
    cRNG.SeedFixedIntegers(std::vector<int>({71, 72, 73, 74}));
    gaussian(cRNG, b);
    gaussian(cRNG, y);
    const RealD defect = op.Defect(full, b, y);
    const int napply = 20;
    long long *tally = op.count;
    op.count = nullptr;
    const double t0 = Sync();
    for (int i = 0; i < napply; ++i) op.Op(b, y);
    const double t1 = Sync();
    for (int i = 0; i < napply; ++i) full.Op(b, y);
    const double t2 = Sync();
    op.count = tally;
    std::cout << GridLogMessage << Tag() << "even-odd level " << level << ": elimination defect "
              << defect << ", apply " << (t1 - t0) / napply << " us (full operator "
              << (t2 - t1) / napply << " us)" << std::endl;
    GRID_ASSERT(defect < 1.0e-2);
  }

  // One full solve chain on a given coarsest-level solve; every setting is GridMGParams'.
  void MakeChain(Chain &c, LinearFunction<CoarseVector2> &bottom)
  {
    const GridMGParams &p = params_;
    // Level-1 post-smoother inside the level-2 cycle. The level-1 operator A1 + coarse_shift is
    // the tallied counted1_ throughout the chain, or its even-odd Schur complement eo1_.
    LinearOperatorBase<CoarseVector1> &op1 =
        eo1_ ? static_cast<LinearOperatorBase<CoarseVector1> &>(*eo1_)
             : static_cast<LinearOperatorBase<CoarseVector1> &>(*counted1_);
    c.l1Smoother.reset(new PGCR1(p.l1_smoother_tol, p.l1_smoother_maxiter, op1, trivial1_,
                                 p.l1_smoother_mmax, p.l1_smoother_nstep));
    c.l1Smoother->Level(4);
    c.l1Smoother->Name("Csmoother");
    c.l1Smoother->SetZeroGuess(1);
    c.l1Smoother->SetReductionMode(p.gcr_reduce);
    // Level-2 cycle preconditioning the level-1 solve. Residuals on A1 + coarse_shift.
    if (eo1_)
      c.eoCycle1.reset(new EvenOddCycle1(*eo1_, *c.l1Smoother, *P2_, bottom, C1One_.get(),
                                         C2One_.get()));
    else
      c.vcycle1.reset(new VCycle1(*counted1_, *c.l1Smoother, *P2_, bottom, Coarse1_.get(),
                                  Coarse2_.get(), C2One_.get(), 1));
    LinearFunction<CoarseVector1> &cycle1 =
        eo1_ ? static_cast<LinearFunction<CoarseVector1> &>(*c.eoCycle1)
             : static_cast<LinearFunction<CoarseVector1> &>(*c.vcycle1);
    // Level-1 solve.
    c.coarse1Solver.reset(new PGCR1(p.coarse_tol, p.coarse_maxiter, op1, cycle1, p.coarse_mmax,
                                    p.coarse_nstep));
    c.coarse1Solver->Level(3);
    c.coarse1Solver->Name("Couter");
    c.coarse1Solver->SetZeroGuess(1);
    c.coarse1Solver->SetReductionMode(p.gcr_reduce);
    if (eo1_) c.eoSolve1.reset(new EvenOddSolve1(*eo1_, *c.coarse1Solver, C1One_.get()));
    LinearFunction<CoarseVector1> &solve1 =
        eo1_ ? static_cast<LinearFunction<CoarseVector1> &>(*c.eoSolve1)
             : static_cast<LinearFunction<CoarseVector1> &>(*c.coarse1Solver);
    // Fine post-smoother on Mpc + smoother_shift.
    c.smootherF.reset(new PGCRF(p.smoother_tol, p.smoother_maxiter, *shiftedSchurF_, trivialF_,
                                p.smoother_mmax, p.smoother_nstep));
    c.smootherF->Level(2);
    c.smootherF->Name("Fsmoother");
    c.smootherF->SetZeroGuess(1);
    c.smootherF->SetReductionMode(p.gcr_reduce);
    // Fine V-cycle: residuals on the unshifted Mpc (tallied).
    c.vcycleF.reset(new VCycleF(countedSchurF_, *c.smootherF, *P1_, solve1, Coarse1_.get(),
                                C1One_.get()));
    c.seam.reset(new Seam(*c.vcycleF, RBGridD_, RBGridF_, 1));
  }

  void DestroyLevels()
  {
    // Reverse order of creation; the coarse operators release their D+1 grids on destruction,
    // and every grid is a member declared earlier, so it is still alive here.
    //
    // The dense bottom (dense_) is NOT freed: the next Build re-imports into it. Its apply
    // gathers the coarse-coarse vector through MPI from two device buffers of its own; made
    // anew at every build, each would be new memory to the MPI library, whose on-node peers
    // keep a CUDA IPC handle on it after the free, so the memory would not come back to the
    // device (the rest of the dense setup's transfers use the process's persistent
    // BlockCyclicCommsBuffers for the same reason). It holds no reference to a level object
    // (Import takes the operator by reference and keeps nothing of it), and is freed with the
    // hierarchy (member order: before the grids).
    chains_[3].reset();
    chains_[2].reset();
    chains_[1].reset();
    chains_[0].reset();
    shiftedSchurF_.reset();
    caBottom_.reset();
    eoBottom_.reset();
    caEvenOdd_.reset();
    gcrEvenOdd_.reset();
    eo2_.reset();
    eo1_.reset();
    gcrStrongBottom_.reset();
    gcrBottom_.reset();
    denseSolve_.reset();
    shifted2_.reset();
    linop2_.reset();
    P2_.reset();
    L2_.reset();
    counted1_.reset();
    shifted1_.reset();
    linop1_.reset();
    P1_.reset();
    L1_.reset();
    psi_kept_.clear();
    built_ = false;
  }

  static Coordinate Mrhs(const Coordinate &c, int n)
  {
    return Coordinate(std::vector<int>({n, c[0], c[1], c[2], c[3]}));
  }
  static Coordinate Ones5() { return Coordinate(std::vector<int>({1, 1, 1, 1, 1})); }
  static Coordinate Mpi5(const Coordinate &p)
  {
    return Coordinate(std::vector<int>({1, p[0], p[1], p[2], p[3]}));
  }
  std::string Tag() const { return "[GridMGLevels " + name_ + "] "; }
  // GRID_MG_MEM_LOG=2: a device memory line after a step of Build or Recoarsen (collective, see
  // GridMGMemLog), numbered by setup action (Build and Recoarsen calls).
  void MemLogStep(const char *where)
  {
    if (params_.mem_log >= 2) GridMGMemLog(GridF_, Tag(), actions_, where, DeviceBytes());
  }

  // ---- fixed for the hierarchy's life (declared first => destroyed last) ----
  LinearOperatorBase<LatticeFermionF> &schurF_;
  GridBase *GridF_;
  GridBase *RBGridF_;
  GridBase *RBGridD_;
  int cb_;
  GridMGParams params_;
  bool with_dense_, with_gcr_, with_gcr_strong_, with_gcr_eo_;
  std::string name_;
  GridMG::OpCounts *counts_;  // the caller's; initialised before countedSchurF_ (declaration order)
  GridMG::CountingLinearOperator<LatticeFermionF> countedSchurF_;
  std::unique_ptr<GridCartesian> Coarse1_, Coarse2_;     // D dimensional, unvectorised
  std::unique_ptr<GridCartesian> C1One_, C2One_;         // D+1, Nrhs 1: the solve grids
  std::unique_ptr<GridCartesian> C1Batch_;               // D+1: level-2 coarsening batch
  std::unique_ptr<NonLocalStencilGeometry4D> geom1_, geom2_;
  std::unique_ptr<GridParallelRNG> rng1_;
  TrivialPrecon<LatticeFermionF> trivialF_;
  TrivialPrecon<CoarseVector1> trivial1_;
  TrivialPrecon<CoarseVector2> trivial2_;

  // ---- level objects, destroyed and re-created by Build() ----
  std::unique_ptr<Level1Op> L1_;
  std::unique_ptr<Projector1> P1_;
  std::unique_ptr<NonHermitianLinearOperator<Level1Op, CoarseVector1>> linop1_;
  std::unique_ptr<ShiftedLinearOperator<CoarseVector1>> shifted1_;
  std::unique_ptr<GridMG::CountingLinearOperator<CoarseVector1>> counted1_;
  std::unique_ptr<Level2Op> L2_;
  std::unique_ptr<Projector2> P2_;
  std::unique_ptr<NonHermitianLinearOperator<Level2Op, CoarseVector2>> linop2_;
  std::unique_ptr<ShiftedLinearOperator<CoarseVector2>> shifted2_;
  std::unique_ptr<DenseBottom> dense_;
  std::unique_ptr<MrhsDenseCCSolve<DenseBottom, CoarseVector2>> denseSolve_;
  std::unique_ptr<PGCR2> gcrBottom_, gcrStrongBottom_;
  std::unique_ptr<CAGCR2> caBottom_;  // GRID_MG_COARSE2_CA, replaces gcrBottom_ in the chain
  std::unique_ptr<ShiftedLinearOperator<LatticeFermionF>> shiftedSchurF_;
  std::unique_ptr<EvenOdd1> eo1_;           // GRID_MG_COARSE_EO
  std::unique_ptr<EvenOdd2> eo2_;           // Bottom::GCREvenOdd
  std::unique_ptr<PGCR2> gcrEvenOdd_;       // on eo2_
  std::unique_ptr<CAGCR2> caEvenOdd_;       // on eo2_, with GRID_MG_COARSE2_CA
  std::unique_ptr<EvenOddSolve2> eoBottom_; // around gcrEvenOdd_ or caEvenOdd_
  Chain chains_[4];  // [Dense, GCR, GCRStrong, GCREvenOdd]
  // GRID_MG_KEEP_LEVEL2: the raw level-2 vectors of the last build or regeneration (empty when
  // off), re-coarsened by Recoarsen(..., keep_level2 = true). 32 vectors on the level-1 grid.
  std::vector<CoarseVector1> psi_kept_;
  // GRID_MG_DIAG_HMC (DiagVsOperatorD): fp32 <-> fp64 red-black maps, made at the first use.
  std::unique_ptr<precisionChangeWorkspace> wsDF_, wsFD_;

  bool built_ = false;
  int actions_ = 0;  // Build() and Recoarsen() calls, for the GRID_MG_MEM_LOG lines
  BuildTimes times_;
};

}  // namespace Grid
