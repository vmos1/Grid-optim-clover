// grid_mg_hierarchy.h  (the fp32 three-level multigrid hierarchy of the rung solvers)
//
// GridMGHierarchy: the fp32 three-level multigrid preconditioner of the HMC's light-quark ratio
// rungs, built on ONE fp32 compact-clover operator (the donor mass) and used by fp64 outer
// solves of the rungs' Schur operators. One hierarchy per donor mass; rungs that share it use
// it unchanged. The coarse levels are Grid's multigrid library classes.
//
// Who does what:
//   this class           the gauge field (fp64 U -> persistent fp32 copy -> opF), generations,
//                        gauge fingerprints, the state of the two rebuild tiers, and the level-1
//                        near-null vectors: GCR inverse iteration from Gaussian noise on the fp32
//                        Schur operator (GridMG::create_subspace_gcr, mg_solvers.h) into an
//                        Aggregation, then gamma5-doubled (QUDA's spin_block_size 2);
//   GridMGLevels         everything coarser, from Grid's library classes (grid_mg_levels.h):
//                        both coarse operators (MultiGeneralCoarsenedOperator), the transfers
//                        (MultiRHSBlockProject), the level-2 near-null vectors, the dense
//                        (DenseCoarseMatrix) and/or GCR coarsest level, the V-cycles, the
//                        fp64/fp32 seam, and the outer fp64 Krylov the rung solvers call
//                        (Levels().OuterSolve, from GridMGSchurSolver).
// Every numerical setting is GridMGParams' (grid_mg_params.h; its defaults unless overridden).
//
//   SetGauge(U)  fp64 U -> persistent fp32 UmuF (persistent precision-change map), then
//                opF.ImportGauge(UmuF); ++generation. A hierarchy that is not built yet, or has
//                a soft-tier rebuild pending, is marked needs-build. Nothing else: the coarse
//                levels stay frozen between rebuilds (a "thin update").
//   SetGaugeIfNew(U)  (the MG heatbath) imports U only if the CURRENT generation's import
//                was not of U: the gauge fingerprint (gauge_fingerprint.h) of U and of opF's
//                doubled links are recorded per generation once TrackGauge() is on; a
//                fingerprint recorded at an older generation never counts. TrackGauge() off
//                (every run without HASEN_GRID_MG_HEATBATH_RUNGS) = plain SetGauge.
//   Build()      frees the previous coarse levels, reseeds the setup RNG from params.seed, makes
//                the level-1 near-null vectors, hands them to GridMGLevels::Build (its
//                transfer keeps its own copy) and frees them. A build is a pure function of the
//                current gauge field and the parameters. Grids and RNGs are created once in the
//                constructor and reused.
//
// Refresh modes (switches in grid_mg_params.h). The solver calls Prepare() before every solve; it
// runs whichever setup action is due:
//   rebuild    Build(), the cold build above: first solve, hard tier (always), GRID_MG_TRAJ_RESET
//              (NoteTrajectoryEnd, from a driver observable; on by default), or the soft tier
//              with GRID_MG_SOFT_ACTION=rebuild;
//   recoarsen  Recoarsen(): the level-1 basis kept, the coarse operators renewed in place from
//              the current gauge field (GridMGLevels::Recoarsen); the soft tier's action
//              with GRID_MG_SOFT_ACTION=recoarsen, or every GRID_MG_RECOARSEN_EVERY gauge updates;
//   refresh    Refresh(): the raw level-1 vectors (raw1_, kept only when a refresh can happen)
//              improved by GRID_MG_REFRESH_ROUNDS warm rounds, then renewed in place as above;
//              the soft tier's action by default.
// The soft tier escalates one step when its trigger comes within GRID_MG_ESCALATE_WITHIN gauge
// updates of a weaker action (SoftAction). Each action logs one line ("build #", "recoarsen #",
// "refresh #") with its cost split, and a GRID_MG_MEM_LOG line at its end, numbered by setup
// action. The defaults: refresh on the soft trigger, cold rebuild at every trajectory start.
// GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0, the other switches at their defaults, is the
// code path without the modes.
//
// Lifetimes: GridMGLevels references schurF_ and counts_, so it is declared after them
// and destroyed before them. The OpCounts object is per hierarchy (never share one between
// hierarchies).

#pragma once

#include <Grid/Grid.h>
#include <Grid/qcd/action/pseudofermion/hasen/fast_import.h>  // ImportGaugeDispatch

#include "gauge_fingerprint.h"
#include "grid_mg_params.h"
#include "mg_solvers.h"
#include "grid_mg_levels.h"

#include <cstdlib>
#include <iomanip>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace Grid {

// GRID_MG_DIAG_HMC=1 (GridMGParams::diag_hmc, test-only, default off): MGDIAG lines at every
// import into the hierarchy's fp32 operator, every setup action and every rung solve
// (GridMGSchurSolver): gauge fingerprints, whether the operator's links and shared fields are
// still the ones of its last import, and level-1 Galerkin defects. Off = nothing computed,
// nothing printed.
// The first two (real parts of the) components of a gauge fingerprint, for the MGDIAG lines.
inline std::string GridMGDiagFp(const GaugeFingerprint &fp)
{
  std::ostringstream os;
  os << std::setprecision(15) << (fp.empty() ? 0.0 : (RealD)real(fp[0])) << ","
     << (fp.size() < 2 ? 0.0 : (RealD)real(fp[1]));
  return os.str();
}

// The solve chains a hierarchy carries, one per coarsest level (at least one), and the fp64
// red-black grid of the action operators the rung solvers solve on (the fp64/fp32 seam converts
// to it). At namespace scope, not nested, so a caller can brace-initialise it before the class.
struct GridMGChainOptions {
  bool dense = false;           // the exact dense coarsest level (DenseCoarseMatrix)
  bool gcr = true;              // one GCR pass at coarse2_tol on A2 + coarse2_shift
  bool gcr_strong = false;      // the same with the coarse2_strong_* settings
  bool gcr_eo = false;          // gcr's settings on A2's even-odd Schur complement
  GridBase *rbGridD = nullptr;  // required
};

class GridMGHierarchy {
 public:
  // The driver's WCF_f (gen_qcd_hasenbusch_tune_compact_schur.cc): the fp32 compact clover
  // operator with CompactCloverHelpers, one of the instantiations libGrid provides (the other
  // uses CompactExpCloverHelpers).
  typedef CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>> WCF_f;
  // The operator the HMC ratio action solves (SchurDifferentiableOperator is a
  // SchurDiagMooeeOperator): Mpc = M_oo - M_oe M_ee^-1 M_eo on the Odd checkerboard.
  typedef SchurDiagMooeeOperator<WCF_f, LatticeFermionF> SchurOpF;

  // Level-1 near-null vectors: kNbasis made by inverse iteration, gamma5-doubled to 2*kNbasis.
  typedef Aggregation<vSpinColourVectorF, vTComplexF, kNbasis> Subspace1Half;
  typedef Aggregation<vSpinColourVectorF, vTComplexF, 2 * kNbasis> Subspace1;
  typedef GridMGLevels::Bottom Bottom;
  typedef GridMGChainOptions ChainOptions;

  // Empty string = the geometry is usable; otherwise a message naming the offending dimension.
  // Checks every divisibility the grid constructors and subdivides() would assert on, so a bad
  // (lattice, --mpi, block, block2) combination fails with a readable line instead of a bare
  // assert: the coarse grids split over the same ranks as the fine one, and the level-1 blocks
  // must not straddle the fp32 fine grid's SIMD lanes. Public so a caller can test candidate
  // blocks.
  static std::string CheckGeometry(GridBase *GridF, const Coordinate &block,
                                   const Coordinate &block2)
  {
    const Coordinate fine = GridF->GlobalDimensions();
    const Coordinate procs = GridF->_processors;
    const Coordinate simd = GridF->_simd_layout;
    std::ostringstream err;
    if (fine.size() != 4 || block.size() != 4 || block2.size() != 4)
      return "lattice, block and block2 must all be 4D";
    if (block[0] % 2 != 0) {
      err << "block " << GridMGParams::CoordinateString(block)
          << ": x block must be even (the red-black grid halves x)";
      return err.str();
    }
    for (int d = 0; d < 4; ++d) {
      if (fine[d] % block[d] != 0) {
        err << "dim " << d << ": lattice " << fine[d] << " not divisible by block " << block[d];
        return err.str();
      }
      const int c1 = fine[d] / block[d];
      if (c1 % procs[d] != 0) {
        err << "dim " << d << ": level-1 extent " << c1 << " not divisible by " << procs[d]
            << " ranks";
        return err.str();
      }
      const int c1loc = c1 / procs[d];
      if (c1loc % simd[d] != 0) {
        err << "dim " << d << ": level-1 local extent " << c1loc
            << " not divisible by the fp32 SIMD layout " << simd[d] << " (change --mpi or block)";
        return err.str();
      }
      if (c1 % block2[d] != 0) {
        err << "dim " << d << ": level-1 extent " << c1 << " not divisible by block2 "
            << block2[d];
        return err.str();
      }
      const int c2 = c1 / block2[d];
      if (c2 % procs[d] != 0) {
        err << "dim " << d << ": level-2 extent " << c2 << " not divisible by " << procs[d]
            << " ranks";
        return err.str();
      }
    }
    return "";
  }

  GridMGHierarchy(WCF_f &opF, GridCartesian *GridF, GridRedBlackCartesian *RBGridF, int cb,
                  const GridMGParams &params, std::string name, const ChainOptions &chains)
      : opF_(opF), GridF_(GridF), RBGridF_(RBGridF), cb_(cb), params_(params),
        name_(std::move(name)), UmuF_(GridF), schurF_(opF)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
    GRID_ASSERT(chains.rbGridD != nullptr);
    GRID_ASSERT(chains.dense || chains.gcr || chains.gcr_strong || chains.gcr_eo);
    if (opF_.FermionRedBlackGrid() != (GridBase *)RBGridF_ || opF_.GaugeGrid() != (GridBase *)GridF_) {
      std::cout << GridLogError << Tag() << "opF was not built on the GridF/RBGridF passed in"
                << std::endl;
      GRID_ASSERT(0);
    }
    const std::string bad = CheckGeometry(GridF_, params_.block, params_.block2);
    if (!bad.empty()) {
      std::cout << GridLogError << Tag() << "unusable MG geometry: " << bad << " (lattice "
                << GridMGParams::CoordinateString(GridF_->GlobalDimensions()) << ", mpi "
                << GridMGParams::CoordinateString(GridF_->_processors) << ", fp32 simd "
                << GridMGParams::CoordinateString(GridF_->_simd_layout) << ", block "
                << GridMGParams::CoordinateString(params_.block) << ", block2 "
                << GridMGParams::CoordinateString(params_.block2) << ")" << std::endl;
      GRID_ASSERT(0);
    }
    // The level-1 grid of the near-null vectors' Aggregation (create_subspace_gcr works on the
    // fine grid only; the coarse operators live on GridMGLevels's own grids).
    Coordinate c1 = GridF_->GlobalDimensions();
    for (int d = 0; d < 4; ++d) c1[d] = c1[d] / params_.block[d];
    Coarse1F_.reset(new GridCartesian(c1, GridF_->_simd_layout, GridF_->_processors));
    subdivides(Coarse1F_.get(), RBGridF_);  // the gate the block transfers assert internally

    // Fine noise must come from an RNG on the FULL fp32 grid: GridParallelRNG::fill of a
    // checkerboarded field builds its temporary on the RNG's own grid (Lattice_rng.h:370).
    rngF_.reset(new GridParallelRNG(GridF_));

    std::cout << GridLogMessage << Tag() << "cb " << (cb_ == Odd ? "Odd" : "Even") << " mass "
              << opF_.Mass() << " | fine "
              << GridMGParams::CoordinateString(GridF_->GlobalDimensions())
              << " | Grid multigrid classes, coarsest level:"
              << (chains.dense ? " dense" : "") << (chains.gcr ? " gcr" : "")
              << (chains.gcr_strong ? " gcr-strong" : "") << (chains.gcr_eo ? " gcr-eo" : "")
              << std::endl;
    // Its solve chains tally their operator applications into counts_ (the per-solve log
    // line's op_applies, GridMGSchurSolver). Its log lines carry the tag [GridMGLevels <name>].
    levels_.reset(new GridMGLevels(schurF_, GridF_, RBGridF_, chains.rbGridD, cb_, params_,
                                   chains.dense, chains.gcr, chains.gcr_strong, chains.gcr_eo,
                                   name_, counts_));
    if (!params_.RefreshModesSet().empty())
      std::cout << GridLogMessage << Tag() << "refresh modes: " << params_.RefreshModesSet()
                << (params_.RefreshReachable()
                        ? " (a refresh can happen: the raw level-1 vectors are kept)"
                        : "")
                << std::endl;
  }

  ~GridMGHierarchy() { DestroyLevels(); }

  GridMGHierarchy(const GridMGHierarchy &) = delete;
  GridMGHierarchy &operator=(const GridMGHierarchy &) = delete;

  // ---- gauge update: fp32 import only (the "thin update") ------------------------------
  void SetGauge(const LatticeGaugeField &U)
  {
    ImportGaugeF(U);
    if (track_gauge_) RecordGauge(GaugeTraceFingerprint(U));  // only after TrackGauge()
    if (params_.diag_hmc) DiagAfterImport(U, "SetGauge");
  }

  // ---- gauge identity per generation (the MG heatbath, HASEN_GRID_MG_HEATBATH_RUNGS) ----
  // From now on every import records the fingerprint of U and of opF's doubled links, tagged
  // with the generation it produced. Call before the first SetGauge (the driver does, when it
  // builds the heatbath solvers); an earlier untracked generation simply never matches.
  void TrackGauge() { track_gauge_ = true; }
  // Import U unless the current generation already carries it. Returns true if it imported.
  bool SetGaugeIfNew(const LatticeGaugeField &U)
  {
    GRID_ASSERT(track_gauge_);
    const GaugeFingerprint fp = GaugeTraceFingerprint(U);
    if (Carries(fp)) {
      if (params_.diag_hmc && GridF_->IsBoss())
        std::cout << GridLogMessage << Tag() << "MGDIAG import skipped via SetGaugeIfNew (gen "
                  << generation_ << " carries U)" << std::endl;
      return false;
    }
    ImportGaugeF(U);
    RecordGauge(fp);
    if (params_.diag_hmc) DiagAfterImport(U, "SetGaugeIfNew");
    return true;
  }

  // ---- (re)build every level on the current fp32 operator --------------------------------
  void Build()
  {
    if (generation_ == 0) {
      std::cout << GridLogError << Tag() << "Build() before any SetGauge(): no gauge imported"
                << std::endl;
      GRID_ASSERT(0);
    }
    const GridMGParams &p = params_;
    const int inner_verbose = (p.verbose >= 3) ? 1 : 0;
    const std::string reason = !build_reason_.empty() ? build_reason_
                               : builds_ == 0         ? std::string("initial")
                               : traj_reset_due_      ? std::string("trajectory reset")
                               : rebuild_pending_     ? std::string("pending (soft tier)")
                                                      : std::string("explicit");
    build_reason_.clear();

    // GRID_MG_MEM_LOG=2: before and after the previous levels are freed (action #k's "start"
    // against action #k-1's "end" is what the solves in between left behind). The number is the
    // setup action's (builds, recoarsens and refreshes counted together), although the line's
    // label says "MEMLOG build" (GridMGMemLog).
    if (p.mem_log >= 2) MemLog(actions_ + 1, "start");
    DestroyLevels();
    ++builds_;
    ++actions_;
    if (p.mem_log >= 2) MemLog(actions_, "released");
    const double t0 = Sync();

    // ---- level 1: null vectors on the fp32 Schur operator, gamma5-doubled in fp32 --------
    rngF_->SeedFixedIntegers(
        std::vector<int>({p.seed, p.seed + 1, p.seed + 2, p.seed + 3}));
    UV_.reset(new Subspace1(Coarse1F_.get(), RBGridF_, cb_));
    {
      // A refresh can follow (RefreshReachable): the kNbasis raw vectors outlive the build in
      // raw1_, the warm start of the next refresh. Otherwise a local, freed at the end of this
      // block. DestroyLevels above freed the previous raw1_.
      std::unique_ptr<Subspace1Half> local;
      if (p.RefreshReachable())
        raw1_.reset(new Subspace1Half(Coarse1F_.get(), RBGridF_, cb_));
      else
        local.reset(new Subspace1Half(Coarse1F_.get(), RBGridF_, cb_));
      Subspace1Half &Agg = raw1_ ? *raw1_ : *local;
      GridMG::create_subspace_gcr(*rngF_, schurF_, Agg, kNbasis, p.subspace_tol,
                                  p.subspace_rounds, p.subspace_mmax, p.subspace_nstep,
                                  p.subspace_maxiter, /*from_subspace=*/false, inner_verbose);
      // gamma5 chirality doubling, as Test_general_coarse_wilson.cc (QUDA spin_block_size 2).
      Gamma G5(Gamma::Algebra::Gamma5);
      for (int b = 0; b < kNbasis; ++b) {
        UV_->subspace[b] = Agg.subspace[b];
        UV_->subspace[b + kNbasis] = G5 * Agg.subspace[b];
      }
    }
    for (int b = 0; b < 2 * kNbasis; ++b) GRID_ASSERT(UV_->subspace[b].Checkerboard() == cb_);
    const double t1 = Sync();
    if (p.mem_log >= 2) MemLog(actions_, "level-1-vectors");

    // ---- every coarser level: Grid's library classes from these vectors -----------------
    levels_->Build(UV_->subspace);
    UV_.reset();  // the level-1 transfer holds the basis (BLAS store): one copy, not two
    const double tu = Sync();
    built_ = true;
    needs_build_ = false;
    rebuild_pending_ = false;
    NoteSetupDone(GridMGParams::kRebuild);
    last_setup_s_ = (tu - t0) / 1.0e6;
    const GridMGLevels::BuildTimes &bt = levels_->Times();
    std::cout << GridLogMessage << Tag() << "build #" << builds_ << " (" << reason << ", gen "
              << generation_ << "): level-1 vectors " << (t1 - t0) / 1.0e6
              << " s, coarse levels " << (tu - t1) / 1.0e6 << " s (level-1 coarsen "
              << bt.l1_coarsen << ", level-2 vectors " << bt.l2_vectors << ", level-2 coarsen "
              << bt.l2_coarsen << ", dense bottom " << bt.dense << ", chains " << bt.chains
              << "), total " << last_setup_s_ << " s" << std::endl;
    if (p.mem_log >= 1) MemLog(actions_, "end");
  }

  // ---- interface used by GridMGSchurSolver -------------------------------------------------
  // Before every solve: run the setup action that is due, if any. A cold build when there is
  // no hierarchy or one is due (first solve, GRID_MG_TRAJ_RESET); else the soft tier's action
  // (SoftAction); else a scheduled recoarsen (GRID_MG_RECOARSEN_EVERY). With
  // GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0 and the other refresh switches at their
  // defaults this reduces to `if (!built_ || needs_build_ || soft_due_) Build();`: a soft
  // trigger is then a rebuild at the first solve after the next SetGauge.
  void Prepare()
  {
    // GRID_MG_DIAG_HMC: the state of opF before and after the action that is due.
    const int a0 = actions_;
    std::string before;
    if (params_.diag_hmc && built_ && (needs_build_ || soft_due_ || recoarsen_due_))
      before = DiagState();
    if (!built_ || needs_build_)
      Build();
    else if (soft_due_)
      SoftAction();
    else if (recoarsen_due_)
      Recoarsen("every " + std::to_string(params_.recoarsen_every) + " gauge update(s)");
    if (params_.diag_hmc && actions_ != a0) {
      const RealD g = levels_->CertifyLevel1();
      const RealD g2 = levels_->CertifyLevel2();
      // The stored level-1 basis against the kept raw vectors it came from (fp32 rounding unless
      // the store changed since the last build or refresh); -1 without raw vectors.
      RealD span = -1.0;
      if (raw1_) span = levels_->DiagSpanDefect(DiagRawBasisDoubled());
      const std::string after = DiagState();
      if (GridF_->IsBoss())
        std::cout << GridLogMessage << Tag() << "MGDIAG action " << GridMGParams::ActionName(last_action_)
                  << " gen " << generation_ << " | before: " << (before.empty() ? "-" : before)
                  << " | after: " << after << " galerkin_own " << g << " galerkin_L2 " << g2
                  << " basis_span_defect " << span << std::endl;
    }
  }
  // ---- GRID_MG_DIAG_HMC (test-only diagnostics; collective, call on every rank) -------------
  // opF's doubled links unchanged since the last import (fingerprint), and opF's shared fields
  // (HASEN_GRID_SHARE_OP_FIELDS) not written by another operator since its own import.
  bool DiagLinksIntact() { return GaugeTraceFingerprint(opF_.Umu) == diag_fpL_; }
  bool DiagSharedCurrent() const { return SharedFieldsCurrentFor(opF_); }
  const GaugeFingerprint &DiagImportFpU() const { return diag_fpU_; }
  int DiagImportGen() const { return diag_import_gen_; }
  int Actions() const { return actions_; }
  int LastAction() const { return last_action_; }
  bool IsBoss() const { return GridF_->IsBoss(); }
  // The kept raw near-null vectors v (raw1_: the last build's or refresh's) against the CURRENT
  // operators, means over v, x = P^dag v:
  //   {|MpcF v|/|v|, |A1 x|/|x|, |P^dag MpcF P x|/|x|, |A1 x - P^dag MpcF P x|/|P^dag MpcF P x|}
  // how near-null the basis still is for the fine operator, what the coarse operator makes of
  // it, the Galerkin value, and the low-mode defect. Empty without raw1_.
  std::vector<RealD> DiagNearNull()
  {
    std::vector<RealD> m;
    if (!raw1_ || !built_) return m;
    m.assign(4, 0.0);
    LatticeFermionF Av(RBGridF_);
    Av.Checkerboard() = cb_;
    for (int b = 0; b < kNbasis; ++b) {
      const LatticeFermionF &v = raw1_->subspace[b];
      schurF_.Op(v, Av);
      m[0] += std::sqrt(norm2(Av) / norm2(v));
      const std::vector<RealD> g = levels_->DiagGalerkinOn(v);
      m[1] += g[1];
      m[2] += g[2];
      m[3] += g[0];
    }
    for (auto &x : m) x /= (RealD)kNbasis;
    return m;
  }
  // Soft tier: a setup action at the next SetGauge, GRID_MG_SOFT_ACTION (default refresh),
  // escalated or not when it runs (SoftAction). The trigger's generation is what
  // GRID_MG_ESCALATE_WITHIN measures from.
  void NotePendingRebuild()
  {
    if (!rebuild_pending_) {
      soft_trigger_gen_ = generation_;
      if (params_.verbose >= 1)
        std::cout << GridLogMessage << Tag() << GridMGParams::ActionName(params_.soft_action)
                  << " pending (soft tier), executed at the next SetGauge" << std::endl;
    }
    rebuild_pending_ = true;
  }
  // GRID_MG_TRAJ_RESET (Chroma's per-trajectory setup): the driver calls this when a
  // trajectory ends (an HMC observable), so the next solve, the next trajectory's first (its
  // heatbath, or its first action solve), builds cold on the gauge field that solve sees.
  // On by default; a no-op with GRID_MG_TRAJ_RESET=0. A program that never calls it (the
  // standalone test, FORCES_ONLY) gets no trajectory reset, only the soft tier.
  void NoteTrajectoryEnd()
  {
    if (!params_.traj_reset || !built_) return;
    needs_build_ = true;
    traj_reset_due_ = true;
  }
  // Hard tier: rebuild now, on the fp32 operator's current gauge field.
  void ForceRebuildNow()
  {
    build_reason_ = "forced (hard tier)";
    Build();
  }
  // Which coarsest levels the solve chains carry.
  bool HasBottom(Bottom b) const { return levels_->Has(b); }
  uint64_t ReductionFallbacks() const { return levels_ ? levels_->ReductionFallbacks() : 0; }
  // The built coarse levels and solve chains (OuterSolve; the Galerkin checks of the test).
  GridMGLevels &Levels()
  {
    GRID_ASSERT(built_);
    return *levels_;
  }
  int Generation() const { return generation_; }
  bool RebuildPending() const { return rebuild_pending_; }
  int Builds() const { return builds_; }
  int Recoarsens() const { return recoarsens_; }
  int Refreshes() const { return refreshes_; }
  // Diagnostics (test_grid_mg_odd --recoarsen-check): the kept raw level-1 vectors,
  // gamma5-doubled as Build and Refresh hand them to the coarsening. Needs raw1_
  // (GridMGParams::RefreshReachable).
  std::vector<LatticeFermionF> DiagRawBasisDoubled() const
  {
    GRID_ASSERT(raw1_);
    std::vector<LatticeFermionF> basis;
    basis.reserve(2 * kNbasis);
    Gamma G5(Gamma::Algebra::Gamma5);
    for (int b = 0; b < kNbasis; ++b) basis.emplace_back(raw1_->subspace[b]);
    for (int b = 0; b < kNbasis; ++b) {
      basis.emplace_back(RBGridF_);
      basis.back() = G5 * raw1_->subspace[b];
    }
    for (auto &v : basis) v.Checkerboard() = cb_;
    return basis;
  }
  double LastSetupSeconds() const { return last_setup_s_; }
  int Checkerboard() const { return cb_; }
  const GridMGParams &Params() const { return params_; }
  const GridMG::OpCounts &Counts() const { return counts_; }

 private:
  std::string Tag() const { return "[GridMG " + name_ + "] "; }
  // GRID_MG_MEM_LOG: one device memory line (collective over GridF_'s ranks, see GridMGMemLog).
  // The number after the line's "MEMLOG build" label is the setup action's (builds, recoarsens
  // and refreshes counted together); a rebuild ends with "end", a recoarsen with
  // "end-recoarsen", a refresh with "end-refresh".
  void MemLog(int action, const char *where)
  {
    GridMGMemLog(GridF_, Tag(), action, where, levels_ ? levels_->DeviceBytes() : 0);
  }

  double Sync()
  {
    accelerator_barrier();
    GridF_->Barrier();
    return usecond();
  }

  // ---- refresh modes (see grid_mg_params.h) -------------------------------------------------
  // Every setup action ends here: the soft trigger and any scheduled action are consumed, and
  // the escalation and the recoarsen schedule count from this generation.
  void NoteSetupDone(int action)
  {
    rebuild_pending_ = false;
    soft_due_ = false;
    recoarsen_due_ = false;
    traj_reset_due_ = false;
    last_action_ = action;
    last_action_gen_ = generation_;
  }
  // The soft tier's action: GRID_MG_SOFT_ACTION, raised one step (recoarsen -> refresh ->
  // rebuild) when the trigger came within GRID_MG_ESCALATE_WITHIN gauge updates of the last
  // action and that action was the weaker one: a renewal that did not hold escalates. A
  // non-escalated rebuild keeps Build's own reason, "pending (soft tier)".
  void SoftAction()
  {
    int action = params_.soft_action;
    std::ostringstream why;
    why << "soft tier";
    const int since = soft_trigger_gen_ - last_action_gen_;
    if (params_.escalate_within > 0 && since <= params_.escalate_within) {
      const int up = last_action_ == GridMGParams::kRecoarsen ? GridMGParams::kRefresh
                     : last_action_ == GridMGParams::kRefresh ? GridMGParams::kRebuild
                                                              : 0;
      if (up > action) {
        why << ", escalated: trigger at gen " << soft_trigger_gen_ << ", " << since
            << " gauge update(s) after the " << GridMGParams::ActionName(last_action_)
            << " at gen " << last_action_gen_;
        action = up;
      }
    }
    if (action == GridMGParams::kRebuild) {
      if (action != params_.soft_action) build_reason_ = "pending (" + why.str() + ")";
      Build();
    } else if (action == GridMGParams::kRefresh) {
      Refresh(why.str());
    } else {
      Recoarsen(why.str());
    }
  }
  // One log line's worth of GridMGLevels's time split of the last Recoarsen.
  std::string RecoarsenSplit() const
  {
    const GridMGLevels::BuildTimes &bt = levels_->Times();
    std::ostringstream os;
    os << "level-1 coarsen " << bt.l1_coarsen << " s, level-2 vectors ";
    if (bt.l2_kept) os << "kept";
    else os << bt.l2_vectors << " s";
    os << ", level-2 coarsen " << bt.l2_coarsen << " s, dense bottom " << bt.dense << " s";
    return os.str();
  }
  // recoarsen: the level-1 basis kept (it lives in the level-1 projector), every coarse
  // operator rebuilt in place from the current gauge field; the level-2 vectors regenerated,
  // or kept with GRID_MG_KEEP_LEVEL2. No vector generation on the fine level.
  void Recoarsen(const std::string &reason)
  {
    GRID_ASSERT(built_);
    const GridMGParams &p = params_;
    if (p.mem_log >= 2) MemLog(actions_ + 1, "start");
    ++actions_;
    const double t0 = Sync();
    levels_->Recoarsen(nullptr, p.keep_level2);
    const double t1 = Sync();
    ++recoarsens_;
    NoteSetupDone(GridMGParams::kRecoarsen);
    last_setup_s_ = (t1 - t0) / 1.0e6;
    std::cout << GridLogMessage << Tag() << "recoarsen #" << recoarsens_ << " (" << reason
              << ", gen " << generation_ << "): " << RecoarsenSplit() << ", total "
              << last_setup_s_ << " s" << std::endl;
    if (p.mem_log >= 1) MemLog(actions_, "end-recoarsen");
  }
  // refresh: the kept raw level-1 vectors improved by GRID_MG_REFRESH_ROUNDS rounds of the
  // build's inverse iteration started from them (create_subspace_gcr from_subspace: no noise
  // is drawn), gamma5-doubled as in Build, then every coarse level renewed in place from them
  // (level-2 vectors regenerated: they are written in the level-1 basis, which has changed).
  void Refresh(const std::string &reason)
  {
    GRID_ASSERT(built_ && raw1_);
    const GridMGParams &p = params_;
    const int inner_verbose = (p.verbose >= 3) ? 1 : 0;
    if (p.mem_log >= 2) MemLog(actions_ + 1, "start");
    ++actions_;
    const double t0 = Sync();
    GridMG::create_subspace_gcr(*rngF_, schurF_, *raw1_, kNbasis, p.subspace_tol,
                                p.refresh_rounds, p.subspace_mmax, p.subspace_nstep,
                                p.subspace_maxiter, /*from_subspace=*/true, inner_verbose);
    std::vector<LatticeFermionF> basis;  // scratch, consumed by the coarsening
    basis.reserve(2 * kNbasis);
    Gamma G5(Gamma::Algebra::Gamma5);
    for (int b = 0; b < kNbasis; ++b) basis.emplace_back(raw1_->subspace[b]);
    for (int b = 0; b < kNbasis; ++b) {
      basis.emplace_back(RBGridF_);
      basis.back() = G5 * raw1_->subspace[b];
    }
    for (auto &v : basis) GRID_ASSERT(v.Checkerboard() == cb_);
    const double t1 = Sync();
    if (p.mem_log >= 2) MemLog(actions_, "level-1-vectors");
    levels_->Recoarsen(&basis, /*keep_level2=*/false);
    const double t2 = Sync();
    ++refreshes_;
    NoteSetupDone(GridMGParams::kRefresh);
    last_setup_s_ = (t2 - t0) / 1.0e6;
    std::cout << GridLogMessage << Tag() << "refresh #" << refreshes_ << " (" << reason
              << ", gen " << generation_ << "): level-1 vectors (" << p.refresh_rounds
              << " round" << (p.refresh_rounds == 1 ? "" : "s") << ", warm) " << (t1 - t0) / 1.0e6
              << " s, " << RecoarsenSplit() << ", total " << last_setup_s_ << " s" << std::endl;
    if (p.mem_log >= 1) MemLog(actions_, "end-refresh");
  }

  // The SetGauge body: fp64 U -> persistent fp32 UmuF_ -> import into opF_; ++generation.
  void ImportGaugeF(const LatticeGaugeField &U)
  {
    if (!ws_gauge_) {
      ws_gauge_.reset(new precisionChangeWorkspace(GridF_, U.Grid()));
      ws_gauge_in_ = U.Grid();
    }
    GRID_ASSERT(U.Grid() == ws_gauge_in_);
    precisionChange(UmuF_, U, *ws_gauge_);
    // The import dispatch of hasen/fast_import.h: device clover build and inverse when
    // HASEN_GRID_SHARE_FIELDSTRENGTH / HASEN_GRID_GPU_CLOVER_INV are on, the stock
    // opF_.ImportGauge(UmuF_) when both are off. The doubled links (opF_.Umu) are the stock
    // ones on either path, so the fingerprints of RecordGauge / Carries do not change.
    ImportGaugeDispatch(opF_, UmuF_);
    ++generation_;
    if (!built_) needs_build_ = true;
    if (rebuild_pending_) soft_due_ = true;  // Prepare: the soft action (a refresh by default)
    if (built_ && params_.recoarsen_every > 0 &&
        generation_ - last_action_gen_ >= params_.recoarsen_every)
      recoarsen_due_ = true;
  }
  // GRID_MG_DIAG_HMC: one line per import into opF, with the fingerprints the later checks use.
  void DiagAfterImport(const LatticeGaugeField &U, const char *via)
  {
    diag_fpU_ = GaugeTraceFingerprint(U);
    diag_fpL_ = GaugeTraceFingerprint(opF_.Umu);
    diag_import_gen_ = generation_;
    const RealD plaq = WilsonLoops<PeriodicGimplR>::avgPlaquette(U);
    const bool shared = SharedFieldsCurrentFor(opF_);
    if (GridF_->IsBoss())
      std::cout << GridLogMessage << Tag() << "MGDIAG import via " << via << " gen " << generation_
                << " opF " << static_cast<const void *>(&opF_) << " plaqU " << plaq << " fpU "
                << GridMGDiagFp(diag_fpU_) << " fpLinksF " << GridMGDiagFp(diag_fpL_) << " shared_current "
                << shared << std::endl;
  }
  std::string DiagState()
  {
    const bool intact = DiagLinksIntact();
    const bool shared = DiagSharedCurrent();
    std::ostringstream os;
    os << "opF holds import of gen " << diag_import_gen_ << " links_intact " << intact
       << " shared_current " << shared;
    return os.str();
  }
  // Tag the import just made (generation_) with U's fingerprint and opF's doubled links'.
  void RecordGauge(const GaugeFingerprint &fpU)
  {
    fp_gauge_ = fpU;
    fp_links_ = GaugeTraceFingerprint(opF_.Umu);
    fp_generation_ = generation_;
  }
  // True iff the current generation's import was of a field with fingerprint fpU AND opF still
  // holds the links that import produced (another importer into the same fp32 operator, e.g. a
  // mixed-CG heatbath on the rung below, is detected by the second check).
  bool Carries(const GaugeFingerprint &fpU) const
  {
    // The generation check: a fingerprint recorded for an older generation (an untracked
    // import happened since) never counts.
    if (!track_gauge_ || generation_ == 0 || fp_generation_ != generation_) return false;
    if (fpU != fp_gauge_) return false;
    return GaugeTraceFingerprint(opF_.Umu) == fp_links_;
  }

  void DestroyLevels()
  {
    // The coarse level objects reference only schurF_ and counts_ (fixed members).
    if (levels_) levels_->Release();
    UV_.reset();
    raw1_.reset();
    built_ = false;
  }

  // ---- fixed for the hierarchy's life (declared first => destroyed last) ----
  WCF_f &opF_;
  GridCartesian *GridF_;
  GridRedBlackCartesian *RBGridF_;
  int cb_;
  GridMGParams params_;
  std::string name_;
  std::unique_ptr<GridCartesian> Coarse1F_;  // the level-1 Aggregation's grid (constructor)
  std::unique_ptr<GridParallelRNG> rngF_;
  LatticeGaugeFieldF UmuF_;
  std::unique_ptr<precisionChangeWorkspace> ws_gauge_;
  GridBase *ws_gauge_in_ = nullptr;
  SchurOpF schurF_;
  GridMG::OpCounts counts_;
  // Grids made once in its constructor, levels by its Build. After schurF_ and counts_, which
  // it references, so it is destroyed before them.
  std::unique_ptr<GridMGLevels> levels_;

  // ---- made and freed by Build() ----
  std::unique_ptr<Subspace1> UV_;  // gamma5-doubled level-1 vectors, until levels_ copies them
  // The raw (un-doubled) level-1 vectors, kept from build to build only when a refresh can
  // happen (GridMGParams::RefreshReachable): the refresh's warm start.
  std::unique_ptr<Subspace1Half> raw1_;

  // ---- state ----
  bool built_ = false;
  bool needs_build_ = false;
  bool rebuild_pending_ = false;
  int generation_ = 0;
  int builds_ = 0;
  int actions_ = 0;  // setup actions (builds, recoarsens, refreshes): the MEMLOG line number
  double last_setup_s_ = 0.0;
  std::string build_reason_;
  // Refresh modes: what Prepare runs next, and the last action (escalation, schedule).
  bool soft_due_ = false;        // a soft trigger, made due by the SetGauge after it
  bool recoarsen_due_ = false;   // GRID_MG_RECOARSEN_EVERY
  bool traj_reset_due_ = false;  // GRID_MG_TRAJ_RESET (with needs_build_)
  int soft_trigger_gen_ = 0;
  int last_action_ = GridMGParams::kRebuild;
  int last_action_gen_ = 0;
  int recoarsens_ = 0;
  int refreshes_ = 0;
  // Gauge identity (TrackGauge); unused when off.
  bool track_gauge_ = false;
  int fp_generation_ = -1;
  GaugeFingerprint fp_gauge_, fp_links_;
  // GRID_MG_DIAG_HMC: the last import (fingerprints of U and of opF's links right after it).
  GaugeFingerprint diag_fpU_, diag_fpL_;
  int diag_import_gen_ = 0;
};

}  // namespace Grid
