// test_grid_mg_odd.cc  (standalone test of the multigrid rung solver)
//
// Standalone check of the Grid multigrid rung solver (src/grid_mg/) on the checkerboard the HMC
// uses (Odd) and, by default, on Even too, before any HMC run: GridMGHierarchy (the level-1
// near-null vectors, then Grid's multigrid library classes for every coarser level,
// grid_mg_levels.h) and GridMGSchurSolver, built as the driver builds them. Validates
// that MultiGeneralCoarsenedOperator::CoarsenOperator gives its probe phases the subspace's
// checkerboard (without it an Odd build aborts in CBFromExpression) and the solver.
//
// For each requested checkerboard it
//   1. builds a GridMGHierarchy with both solve chains (dense and GCR coarsest level) on the
//      fp32 compact-clover operator (stout-smeared gauge field, exactly as the driver builds
//      and smears it) and times the setup;
//   2. checks the Galerkin property of level 1 on a random coarse vector through the transfer
//      the solve uses, |A_1 v - P^dag Mpc P v| / |A_1 v| (expect a few 1e-2: the 9-point stencil
//      cannot hold the 2-hop Mpc exactly), and of level 2 against A_1 + coarse_shift (expect
//      fp32 rounding: the level-1 operator is 9-point, so a 9-point level 2 is exact);
//   3. solves the normal equation Mpc^dag Mpc x = src (the rung solver's contract) on a Gaussian
//      source of that parity at --tol: once with Grid's fp64 ConjugateGradient (the reference
//      solve), then with GridMGSchurSolver on each coarsest level; grades each multigrid solve
//      by its true residual |Mpc^dag Mpc x - src| / |src| in fp64 and by its distance to the
//      reference solution.
//
// Thresholds (PASS needs all, on every checkerboard run):
//   GALERKIN L1 rel < 1e-1; GALERKIN L2 rel < 1e-4;
//   SOLVE (dense and gcr): true_rel_residual <= 1e-10, sol.Checkerboard() == cb, no assert, and
//   |x - x_ref| / |x_ref| < 1e-6. Both solves stop near 1e-11 in the normal residual, so they
//   agree to about the condition number times that; a solve that converges to something else
//   (wrong parity, wrong operator, a broken chain) is off by O(1).
// GRID_MG_OUTER_FP32=1 (outer GCR cycles in fp32) runs the same solves that way and adds, on
// the GCR coarsest level, two solves whose fp32 operator is wrong at the start:
//   OUTERF stale-gauge  the fp32 operator holds another gauge field when the solver is called: the
//                       call must rewrite it (link_writes 1) and need the same iterations as
//                       the SOLVE line;
//   OUTERF wrong-mass   the solve is handed an fp32 operator of another mass, past the solver's
//                       own copy: the fp64 residual must expose it (fallback 1) and the solve
//                       still reach the tolerance.
//
// Usage (inside an allocation, 4 GPUs, one rank per GPU):
//   test_grid_mg_odd --grid 16.16.16.48 --mpi 1.1.2.2 --cfg <lime> [--mass -0.245]
//                    [--csw 1.24930970916466] [--tol 1e-11] [--cb even|odd|both]
//                    [--block2 auto|a.b.c.d] [--stout-rho 0.125] [--stout-nsmear 1]
//                    [--recoarsen-check [--rc-eps 0.03] [--rc-steps 4]]
// --cfg (a NERSC or LIME gauge configuration) is required. --cb defaults to both, in turn.
// --recoarsen-check adds the recoarsen and refresh checks after the solves (its block in main);
// --rc-eps and --rc-steps set the step and count of its molecular-dynamics gauge sequence.
// GRID_MG_* variables tune the hierarchy (grid_mg_params.h). --block2 overrides GRID_MG_BLOCK2;
// `auto` (default) keeps the configured block2 if the geometry admits it and otherwise lowers
// each dimension to the largest value whose level-2 local extent also divides the fp32 SIMD
// layout, printing the choice: the default 2.3.3.3 cannot divide the 16^3 level-1 lattice
// 4.4.4.12 on any decomposition (1.1.2.2 gives 2.2.1.3). --mpi 1.1.1.4 is unusable for any MG
// geometry at 16^3: the level-1 local T extent 3 does not divide the fp32 SIMD layout 1.2.2.2.
// Use 1.1.2.2 or 1.2.2.1 on 4 GPUs.

#include <Grid/Grid.h>

#include "grid_mg/grid_mg_hierarchy.h"
#include "grid_mg/grid_mg_params.h"
#include "grid_mg/grid_mg_schur_solver.h"

#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

using namespace Grid;

namespace {

typedef CompactWilsonCloverFermion<WilsonImplR, CompactCloverHelpers<WilsonImplR>> WCF;
typedef GridMGHierarchy::WCF_f WCF_f;

std::string arg_string(int argc, char **argv, const std::string &opt, const std::string &fallback)
{
  if (!GridCmdOptionExists(argv, argv + argc, opt)) return fallback;
  return GridCmdOptionPayload(argv, argv + argc, opt);
}
double arg_double(int argc, char **argv, const std::string &opt, double fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stod(s);
}
int arg_int(int argc, char **argv, const std::string &opt, int fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stoi(s);
}

bool parse_block(const std::string &s, Coordinate &out)
{
  std::vector<int> v;
  std::size_t pos = 0;
  while (pos <= s.size()) {
    const std::size_t dot = s.find('.', pos);
    const std::string item = s.substr(pos, dot == std::string::npos ? std::string::npos : dot - pos);
    if (item.empty()) return false;
    for (char c : item)
      if (c < '0' || c > '9') return false;
    v.push_back(std::stoi(item));
    if (dot == std::string::npos) break;
    pos = dot + 1;
  }
  if (v.size() != 4) return false;
  for (int x : v)
    if (x < 1) return false;
  out = Coordinate(v);
  return true;
}

// Largest block2 <= `want` per dimension that the geometry admits (see file header).
Coordinate auto_block2(GridBase *GridF, const Coordinate &block, const Coordinate &want)
{
  if (GridMGHierarchy::CheckGeometry(GridF, block, want).empty()) return want;
  const Coordinate fine = GridF->GlobalDimensions();
  const Coordinate procs = GridF->_processors;
  const Coordinate simd = GridF->_simd_layout;
  Coordinate b2 = want;
  for (int d = 0; d < 4; ++d) {
    const int c1 = fine[d] / block[d];
    int pick = 1;
    for (int b = want[d]; b >= 1; --b) {
      if (c1 % b != 0) continue;
      const int c2 = c1 / b;
      if (c2 % procs[d] != 0) continue;
      if ((c2 / procs[d]) % simd[d] != 0) continue;
      pick = b;
      break;
    }
    b2[d] = pick;
  }
  return b2;
}

}  // namespace

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  bool all_pass = true;
  {
    const std::string cfg = arg_string(argc, argv, "--cfg", "");
    if (cfg.empty()) {
      std::cerr << "test_grid_mg_odd: --cfg <gauge configuration, NERSC or LIME> is required"
                << std::endl;
      Grid_finalize();
      return 2;
    }
    const double mass = arg_double(argc, argv, "--mass", -0.245);
    const double csw = arg_double(argc, argv, "--csw", 1.24930970916466);
    const double tol = arg_double(argc, argv, "--tol", 1.0e-11);
    const std::string cb_arg = arg_string(argc, argv, "--cb", "both");
    const std::string block2_arg = arg_string(argc, argv, "--block2", "auto");
    const double stout_rho = arg_double(argc, argv, "--stout-rho", 0.125);
    const int stout_nsmear = arg_int(argc, argv, "--stout-nsmear", 1);
    // --recoarsen-check (diagnostic of the refresh modes' recoarsen; off = only the checks above):
    // after the checks above, recoarsen on the SAME gauge field in several ways and compare the
    // coarse operators, the stored basis and the solves with the build's (see the
    // --recoarsen-check block below).
    const bool rc_check = GridCmdOptionExists(argv, argv + argc, "--recoarsen-check");

    std::vector<int> cbs;
    if (cb_arg == "even") cbs = {Even};
    else if (cb_arg == "odd") cbs = {Odd};
    else if (cb_arg == "both") cbs = {Even, Odd};
    else {
      std::cerr << "test_grid_mg_odd: --cb must be even|odd|both, got " << cb_arg << std::endl;
      Grid_finalize();
      return 2;
    }

    // ---- grids: as the driver builds them ----
    const Coordinate latt = GridDefaultLatt();
    const Coordinate mpi = GridDefaultMpi();
    GridCartesian Grid_(latt, GridDefaultSimd(Nd, vComplex::Nsimd()), mpi);
    GridRedBlackCartesian RBGrid_(&Grid_);
    GridCartesian GridF(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
    GridRedBlackCartesian RBGridF(&GridF);
    const bool boss = Grid_.IsBoss();

    // ---- parameters ----
    GridMGParams params = GridMGParams::from_env();
    if (block2_arg == "auto") {
      const Coordinate chosen = auto_block2(&GridF, params.block, params.block2);
      if (boss && !(chosen == params.block2))
        std::cout << "BLOCK2 auto: " << GridMGParams::CoordinateString(params.block2)
                  << " does not fit this geometry; using " << GridMGParams::CoordinateString(chosen)
                  << std::endl;
      params.block2 = chosen;
    } else if (!parse_block(block2_arg, params.block2)) {
      std::cerr << "test_grid_mg_odd: --block2 must be auto or a.b.c.d, got " << block2_arg
                << std::endl;
      Grid_finalize();
      return 2;
    }
    if (rc_check) {
      // The build keeps what the recoarsens need (raw level-1 vectors, raw level-2 vectors); no
      // soft trigger may fire between the stages (a bad setup would otherwise act on itself).
      // None of this changes what Build computes.
      params.soft_action = GridMGParams::kRefresh;
      params.keep_level2 = true;
      params.threshold_count = 1000000;
      params.recoarsen_every = 0;
      params.traj_reset = false;
    }
    const std::string geom_err = GridMGHierarchy::CheckGeometry(&GridF, params.block, params.block2);
    if (!geom_err.empty()) {
      if (boss)
        std::cout << "GEOMETRY unusable: " << geom_err << " (lattice "
                  << GridMGParams::CoordinateString(latt) << ", mpi "
                  << GridMGParams::CoordinateString(mpi) << ")" << std::endl
                  << "TEST RESULT: FAIL" << std::endl;
      Grid_finalize();
      return 1;
    }
    if (boss) {
      std::cout << "PARAMS " << params.Summary() << std::endl;
      std::cout << "RUN lattice " << GridMGParams::CoordinateString(latt) << " mpi "
                << GridMGParams::CoordinateString(mpi) << " cfg " << cfg << " mass " << mass
                << " csw " << csw << " tol " << tol << " cb " << cb_arg << " stout rho "
                << stout_rho << " nsmear " << stout_nsmear << std::endl;
    }

    // ---- gauge field: read, as the driver's IMPORT_CFG branch ----
    LatticeGaugeField Umu(&Grid_);
    {
      FILE *fp = std::fopen(cfg.c_str(), "rb");
      if (!fp) {
        if (boss) std::cout << "cannot open --cfg " << cfg << std::endl << "TEST RESULT: FAIL" << std::endl;
        Grid_finalize();
        return 1;
      }
      char magic[16] = {0};
      const size_t nread = std::fread(magic, 1, sizeof(magic), fp);
      std::fclose(fp);
      FieldMetaData header;
      if (nread >= 12 && std::memcmp(magic, "BEGIN_HEADER", 12) == 0) {
        NerscIO::readConfiguration<GaugeStatistics<PeriodicGimplR>>(Umu, header, cfg);
      } else {
#ifdef HAVE_LIME
        IldgReader IR;
        IR.open(cfg);
        IR.readConfiguration(Umu, header);
        IR.close();
#else
        if (boss) std::cout << "this Grid has no LIME; cannot read " << cfg << std::endl;
        GRID_ASSERT(0);
#endif
      }
    }
    const double plaq = WilsonLoops<PeriodicGimplR>::avgPlaquette(Umu);

    // ---- stout smearing: as the driver (SmearedConfiguration over Smear_Stout, rho 0.125) ----
    Smear_Stout<PeriodicGimplR> Stout(stout_rho);
    SmearedConfiguration<PeriodicGimplR> Smear(&Grid_, stout_nsmear, Stout);
    Smear.set_Field(Umu);
    LatticeGaugeField &Usm = (stout_nsmear > 0) ? Smear.get_SmearedU() : Umu;
    const double plaq_sm = WilsonLoops<PeriodicGimplR>::avgPlaquette(Usm);
    if (boss)
      std::cout << "GAUGE plaquette " << plaq << " smeared " << plaq_sm << std::endl;

    // ---- operators: as the driver's LightOps / LightOpsF (antiperiodic T, cF = 1) ----
    WilsonImplParams impl_p, impl_pF;
    impl_p.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    impl_pF.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    WilsonAnisotropyCoefficients anis;
    WCF op(Usm, Grid_, RBGrid_, mass, csw, csw, /*cF=*/1.0, anis, impl_p);
    LatticeGaugeFieldF UsmF(&GridF);
    precisionChange(UsmF, Usm);
    WCF_f opF(UsmF, GridF, RBGridF, mass, csw, csw, /*cF=*/1.0, anis, impl_pF);
    // The operator the ratio action hands its solver.
    SchurDifferentiableOperator<WilsonImplR> Mpc(op);

    for (const int cb : cbs) {
      const std::string cbn = (cb == Odd) ? "odd" : "even";
      bool pass = true;

      // ---- the hierarchy, with every coarsest level, on the action operators' fp64 grid ----
      GridMGHierarchy::ChainOptions chains;
      chains.dense = true;
      chains.gcr = true;
      chains.gcr_strong = true;
      chains.gcr_eo = params.coarse_eo;  // with GRID_MG_COARSE_EO=1, both levels even-odd too
      chains.rbGridD = &RBGrid_;
      GridMGHierarchy H(opF, &GridF, &RBGridF, cb, params, "test_" + cbn, chains);
      H.SetGauge(Usm);
      H.Build();
      const double setup_s = H.LastSetupSeconds();

      // ---- Galerkin defects of both coarse levels, through the solve's own transfers ----
      const double g1 = H.Levels().CertifyLevel1();
      const double g2 = H.Levels().CertifyLevel2();
      const bool g1_ok = (g1 < 1.0e-1);
      const bool g2_ok = (g2 < 1.0e-4);
      pass = pass && g1_ok && g2_ok;
      if (boss) {
        std::cout << "GALERKIN L1 cb=" << cbn << " rel=" << g1 << (g1_ok ? " ok" : " BAD")
                  << std::endl;
        std::cout << "GALERKIN L2 cb=" << cbn << " rel=" << g2 << (g2_ok ? " ok" : " BAD")
                  << std::endl;
      }

      // ---- the source, and the reference solve: fp64 CG on Mpc^dag Mpc ----
      GridParallelRNG RNG4(&Grid_);
      RNG4.SeedFixedIntegers(std::vector<int>({11, 22, 33, 44}));
      LatticeFermionD full(&Grid_);
      gaussian(RNG4, full);
      LatticeFermionD src(&RBGrid_), ref(&RBGrid_), res(&RBGrid_);
      pickCheckerboard(cb, src, full);
      ref = Zero();
      ref.Checkerboard() = cb;
      res.Checkerboard() = cb;
      double ref_s = 0.0, ref_rel = 0.0;
      int ref_iters = 0;
      {
        ConjugateGradient<LatticeFermionD> CG(tol, 100000);
        const double t0 = usecond();
        CG(Mpc, src, ref);
        ref_s = (usecond() - t0) / 1.0e6;
        ref_iters = CG.IterationsToComplete;
        Mpc.HermOp(ref, res);
        res = res - src;
        ref_rel = std::sqrt(norm2(res) / norm2(src));
      }
      const double ref_norm2 = norm2(ref);
      if (boss)
        std::cout << "REFERENCE cb=" << cbn << " CG iters=" << ref_iters
                  << " true_rel_residual=" << ref_rel << " solve_s=" << ref_s << std::endl;

      // ---- one normal-equation solve per coarsest level through the rung solver ----
      int gcr_iters[2] = {0, 0};
      typedef GridMGHierarchy::Bottom Bottom;
      for (const Bottom bottom :
           {Bottom::Dense, Bottom::GCR, Bottom::GCRStrong, Bottom::GCREvenOdd}) {
        if (!H.HasBottom(bottom)) continue;
        const std::string bn = GridMGLevels::BottomName(bottom);
        GridMGSchurSolver S(H, tol, cb, "test_" + cbn + "_" + bn, /*donor=*/bottom == Bottom::Dense,
                            bottom);
        S.SetGauge(Usm);  // what the action wrapper does before each solve (the donor imports)
        if (params.outer_fp32) S.OuterCyclesInFP32(opF);
        LatticeFermionD sol(&RBGrid_), diff(&RBGrid_);
        sol = Zero();
        sol.Checkerboard() = cb;
        const double ts = usecond();
        S(Mpc, src, sol);
        const double solve_s = (usecond() - ts) / 1.0e6;
        const bool cb_ok = (sol.Checkerboard() == cb);
        Mpc.HermOp(sol, res);
        res = res - src;
        const double rel = std::sqrt(norm2(res) / norm2(src));
        diff = sol - ref;
        const double dist = std::sqrt(norm2(diff) / ref_norm2);
        const bool solve_ok = cb_ok && (rel <= 1.0e-10) && (dist < 1.0e-6);
        pass = pass && solve_ok;
        if (boss)
          std::cout << "SOLVE cb=" << cbn << " bottom=" << bn << " iters1=" << S.Last(1).iterations
                    << " iters2=" << S.Last(2).iterations << " true_rel_residual=" << rel
                    << " rel_dist_to_reference=" << dist << " setup_s=" << setup_s
                    << " solve_s=" << solve_s << " mpc_residuals=" << S.Last(1).true_residual
                    << "," << S.Last(2).true_residual << " builds=" << H.Builds()
                    << " sol_cb=" << sol.Checkerboard() << (solve_ok ? " ok" : " BAD")
                    << std::endl;
        if (bottom == Bottom::GCR) {
          gcr_iters[0] = S.Last(1).iterations;
          gcr_iters[1] = S.Last(2).iterations;
        }
      }
      // ---- fp32 outer cycles from a wrong fp32 operator (file header) ----
      if (params.outer_fp32) {
        {
          LatticeGaugeFieldF Uother(&GridF);
          precisionChange(Uother, Umu);  // the unsmeared field
          opF.ImportGauge(Uother);
          GridMGSchurSolver S(H, tol, cb, "test_" + cbn + "_stale", /*donor=*/false, Bottom::GCR);
          S.OuterCyclesInFP32(opF);
          LatticeFermionD sol(&RBGrid_);
          sol = Zero();
          sol.Checkerboard() = cb;
          S(Mpc, src, sol);
          Mpc.HermOp(sol, res);
          res = res - src;
          const double rel = std::sqrt(norm2(res) / norm2(src));
          const bool ok = (rel <= 1.0e-10) && S.OuterOperator()->LinkWrites() == 1 &&
                          S.Last(1).iterations == gcr_iters[0] &&
                          S.Last(2).iterations == gcr_iters[1] &&
                          !S.Last(1).outer.fp64_fallback && !S.Last(2).outer.fp64_fallback;
          pass = pass && ok;
          if (boss)
            std::cout << "OUTERF stale-gauge cb=" << cbn << " iters " << S.Last(1).iterations << "/"
                      << S.Last(2).iterations << " (SOLVE " << gcr_iters[0] << "/" << gcr_iters[1]
                      << ") link_writes " << S.OuterOperator()->LinkWrites()
                      << " true_rel_residual=" << rel << (ok ? " ok" : " BAD") << std::endl;
        }
        {
          WCF_f opWrong(UsmF, GridF, RBGridF, mass + 0.5, csw, csw, /*cF=*/1.0, anis, impl_pF);
          SchurDiagMooeeOperator<WCF_f, LatticeFermionF> wrongF(opWrong);
          LatticeFermionD x(&RBGrid_);
          const GridMGLevels::OuterStatsF w = H.Levels().OuterSolveF(
              Mpc, wrongF, src, x, tol, GridMGLevels::Bottom::GCR, "test_" + cbn + "_wrong_mass");
          Mpc.Op(x, res);
          res = res - src;
          const double rel = std::sqrt(norm2(res) / norm2(src));
          const bool ok = w.fp64_fallback && (rel <= 1.0e-10);
          pass = pass && ok;
          if (boss)
            std::cout << "OUTERF wrong-mass cb=" << cbn << " fallback " << w.fp64_fallback
                      << " iters " << w.iterations << " fp64_updates " << w.fp64_updates
                      << " fp64_over_fp32 " << w.worst_ratio << " true_rel_residual=" << rel
                      << (ok ? " ok" : " BAD") << std::endl;
        }
      }
      // ---- --recoarsen-check: recoarsen on the SAME gauge field must change nothing ----
      // Stages, each followed by the same measurements against the build's: the level-1 and
      // level-2 operators and the dense bottom on fixed random vectors (relative change), both
      // Galerkin defects, the stored basis (norms of exported vectors, and how far the raw
      // build vectors and the exported ones lie from its span), and one normal-equation solve per
      // coarsest level (outer iterations, as the SOLVE lines above).
      //   recoarsen-keep0      GridMGLevels::Recoarsen(nullptr, false): basis exported from
      //                        the projector store, level-2 vectors regenerated
      //   recoarsen-keep0-2    the same again (does it accumulate?)
      //   recoarsen-keep1      Recoarsen(nullptr, true): level-2 vectors kept
      //   recoarsen-keep1-2    the same again
      //   rawbasis-keep0       Recoarsen(&raw, false) with the build's own raw vectors, doubled
      //                        as Build does: the refresh path's coarsening without the warm
      //                        rounds. If it reproduces the build while recoarsen-keep0 does
      //                        not, the in-place coarsening is sound and the exported basis is
      //                        what differs.
      //   build-exported       GridMGLevels::Build (fresh level objects) from the exported
      //                        basis; build-raw: the same from the raw vectors (= the build)
      if (rc_check) {
        typedef GridMGLevels::CoarseVector1 CV1;
        typedef GridMGLevels::CoarseVector2 CV2;
        GridMGLevels &U = H.Levels();
        struct Snap {
          CV1 l1;
          CV2 l2, d;
        };
        auto snap = [&]() { return Snap{U.DiagL1Action(), U.DiagL2Action(), U.DiagDenseAction()}; };
        const Snap s_build = snap();
        auto rel1 = [](const CV1 &a, const CV1 &b) {
          CV1 d(b.Grid());
          d = a - b;
          return std::sqrt(norm2(d) / norm2(b));
        };
        auto rel2 = [](const CV2 &a, const CV2 &b) {
          CV2 d(b.Grid());
          d = a - b;
          return std::sqrt(norm2(d) / norm2(b));
        };
        // The gauge field of the fine operators (fp64 action operator and the hierarchy's fp32
        // one), as the driver's SetGauge does before a solve.
        auto set_gauge = [&](const LatticeGaugeField &Ug) {
          op.ImportGauge(Ug);
          H.SetGauge(Ug);
        };
        // Wall-clock progress lines (local time only: no collective inside a boss-only print).
        const double t_rc0 = usecond();
        auto progress = [&](const std::string &what) {
          if (!boss) return;
          std::ostringstream os;  // formatted apart: std::cout's format state stays as it is
          os << std::fixed << std::setprecision(1) << (usecond() - t_rc0) / 1.0e6;
          std::cout << "RC-PROGRESS t=" << os.str() << " s " << what << std::endl;
        };
        // ref: the snapshot the operators are compared with (-1 when none). full = false (the
        // part-2 steps but the last): Galerkin defects on a random vector, the change against ref
        // and the dense-chain solve only; the basis checks, the low-mode probes and the GCR-chain
        // solve print -1. Every collective is evaluated on every rank before the boss prints.
        auto measure = [&](const std::string &stage, const LatticeGaugeField &Ug, const Snap *ref,
                           bool full = true) {
          progress("measure " + stage + " start");
          const RealD c1 = U.CertifyLevel1(), c2 = U.CertifyLevel2();
          RealD dl1 = -1.0, dl2 = -1.0, dd = -1.0;
          if (ref) {
            dl1 = rel1(U.DiagL1Action(), ref->l1);
            dl2 = rel2(U.DiagL2Action(), ref->l2);
            dd = rel2(U.DiagDenseAction(), ref->d);
          }
          std::vector<RealD> low = {-1.0, -1.0, -1.0};
          RealD span_raw = -1.0, span_ex = -1.0, n0 = -1.0, nl = -1.0, ip01 = -1.0;
          if (full) {
            std::vector<LatticeFermionF> raw = H.DiagRawBasisDoubled();
            // Galerkin defect on the coarse images of the raw (un-doubled) near-null vectors: the
            // worst one, with the coarse and the Galerkin action's size there.
            low = {0.0, 0.0, 0.0};
            for (std::size_t b = 0; b < raw.size() / 2; ++b) {
              const std::vector<RealD> g = U.DiagGalerkinOn(raw[b]);
              if (g[0] > low[0]) low = g;
            }
            std::vector<LatticeFermionF> ex = U.DiagExportBasis();
            span_raw = U.DiagSpanDefect(raw);
            span_ex = U.DiagSpanDefect(ex);
            n0 = norm2(ex[0]);
            nl = norm2(ex[ex.size() - 1]);
            const ComplexD z = innerProduct(ex[0], ex[1]);
            ip01 = std::sqrt(real(z) * real(z) + imag(z) * imag(z));
          }
          int it[2][2] = {{-1, -1}, {-1, -1}};
          for (const bool dense : {true, false}) {
            if (!dense && !full) continue;
            GridMGSchurSolver S(H, tol, cb, "rc_" + stage + (dense ? "_dense" : "_gcr"), dense,
                                dense ? Bottom::Dense : Bottom::GCR);
            S.SetGauge(Ug);
            if (params.outer_fp32) S.OuterCyclesInFP32(opF);
            LatticeFermionD sol(&RBGrid_);
            sol = Zero();
            sol.Checkerboard() = cb;
            S(Mpc, src, sol);
            it[dense ? 0 : 1][0] = S.Last(1).iterations;
            it[dense ? 0 : 1][1] = S.Last(2).iterations;
          }
          if (boss)
            std::cout << "RECOARSEN-CHECK cb=" << cbn << " stage " << stage << " | change vs ref: L1 "
                      << dl1 << " L2 " << dl2 << " dense " << dd << " | galerkin L1 " << c1 << " (build "
                      << g1 << ") L2 " << c2 << " (build " << g2 << ") | basis: |e0|^2 " << n0
                      << " |e_last|^2 " << nl << " |<e0,e1>| " << ip01 << " span defect raw " << span_raw
                      << " exported " << span_ex << " | solves iters dense " << it[0][0] << "/"
                      << it[0][1] << " gcr " << it[1][0] << "/" << it[1][1] << " | hierarchy builds "
                      << H.Builds() << " | lowmode galerkin max " << low[0] << " at |A1x|/|x| "
                      << low[1] << " |PtAPx|/|x| " << low[2] << std::endl;
          progress("measure " + stage + " end");
        };
        // ---- part 1: the SAME gauge field (ref = the build's operators) ----
        measure("build", Usm, &s_build);
        U.Recoarsen(nullptr, false);
        measure("recoarsen-keep0", Usm, &s_build);
        U.Recoarsen(nullptr, false);
        measure("recoarsen-keep0-2", Usm, &s_build);
        U.Recoarsen(nullptr, true);
        measure("recoarsen-keep1", Usm, &s_build);
        U.Recoarsen(nullptr, true);
        measure("recoarsen-keep1-2", Usm, &s_build);
        {
          std::vector<LatticeFermionF> b = H.DiagRawBasisDoubled();
          U.Recoarsen(&b, false);
        }
        measure("rawbasis-keep0", Usm, &s_build);
        // Fresh level objects (GridMGLevels::Build) from the exported basis, then from the
        // raw one: tells an exported basis that differs from one coarsened in place wrongly.
        {
          std::vector<LatticeFermionF> ex = U.DiagExportBasis();
          U.Build(ex);
        }
        measure("build-exported", Usm, &s_build);
        // The build again, with fresh level objects from the build's raw vectors on the build's
        // gauge field: the state every part-2 track starts from.
        auto restore = [&]() {
          set_gauge(Usm);
          std::vector<LatticeFermionF> b = H.DiagRawBasisDoubled();
          U.Build(b);
        };
        restore();
        measure("build-raw", Usm, &s_build);

        // ---- part 2: a gauge field that moves as in molecular dynamics ----
        // U_k = exp(eps P_k) U_{k-1} from U_0 = the build's (smeared) field, P_k Gaussian momenta
        // (the HMC's generate_momenta and update_field). Each track starts from the build on U_0:
        //   stale         no setup action (the hierarchy of U_0 on U_k): what a recoarsen must beat
        //   direct-keep1  one Recoarsen(nullptr, true) on U_k straight from the build
        //   seq-keep1     Recoarsen(nullptr, true) on U_1, U_2, ... in turn;
        //                 ref = direct-keep1 of the same k: a recoarsen is a function of the basis,
        //                 the kept level-2 vectors and U_k only, so any difference is state
        //   seq-keep0     Recoarsen(nullptr, false) in turn (level-2 vectors regenerated)
        //   rawbasis      Recoarsen(&raw, false) on U_k: the build's raw vectors, which span the
        //                 stored basis (the refresh path's coarsening without the warm rounds);
        //                 ref = seq-keep0 of the same k
        //   seq-refresh   GridMGHierarchy's refresh on U_1, U_2, ... in turn (the default soft action)
        //   rebuild       H.Build() on U_k (new level-1 vectors): the best a setup can do
        // Cheap per step: the gauge move, the setup action, the dense-chain solve (light measure);
        // the full measure (basis checks, low-mode probes, GCR chain) at the last step only.
        const double rc_eps = arg_double(argc, argv, "--rc-eps", 0.03);
        const int rc_steps = arg_int(argc, argv, "--rc-steps", 4);
        progress("part 2 start: eps " + std::to_string(rc_eps) + ", " + std::to_string(rc_steps) +
                 " steps");
        std::vector<LatticeGaugeField> Useq;
        {
          GridSerialRNG sRNG;
          sRNG.SeedFixedIntegers(std::vector<int>({71, 72, 73, 74}));
          GridParallelRNG pRNG(&Grid_);
          pRNG.SeedFixedIntegers(std::vector<int>({75, 76, 77, 78}));
          LatticeGaugeField P(&Grid_), Uk(&Grid_), dU(&Grid_);
          Uk = Usm;
          const RealD n_u0 = norm2(Usm);
          for (int k = 0; k < rc_steps; ++k) {
            PeriodicGimplR::generate_momenta(P, sRNG, pRNG);
            PeriodicGimplR::update_field(P, Uk, rc_eps);
            Useq.push_back(Uk);
            dU = Uk - Usm;
            // Collectives (global sums) on every rank, then the boss prints.
            const RealD plaq_k = WilsonLoops<PeriodicGimplR>::avgPlaquette(Uk);
            const RealD du_k = std::sqrt(norm2(dU) / n_u0);
            if (boss)
              std::cout << "RECOARSEN-CHECK cb=" << cbn << " gauge U_" << k + 1 << " eps " << rc_eps
                        << " plaquette " << plaq_k << " |U_k - U_0|/|U_0| " << du_k << std::endl;
          }
        }
        progress("gauge sequence made");
        auto tag = [](const std::string &t, int k) { return "drift-" + t + "-" + std::to_string(k + 1); };
        // One track: restore (when asked) and, per step k, the gauge move, the action, a measure.
        auto track = [&](const std::string &name, bool restore_each, bool restore_first,
                         const std::function<void(int)> &action,
                         const std::function<const Snap *(int)> &ref,
                         const std::function<void(int)> &after) {
          progress("track " + name + " start");
          if (restore_first) restore();
          for (int k = 0; k < rc_steps; ++k) {
            progress("track " + name + " step " + std::to_string(k + 1) + " start");
            if (restore_each) restore();
            set_gauge(Useq[k]);
            action(k);
            if (after) after(k);
            measure(tag(name, k), Useq[k], ref ? ref(k) : nullptr, k == rc_steps - 1);
            progress("track " + name + " step " + std::to_string(k + 1) + " end");
          }
          progress("track " + name + " end");
        };
        std::vector<Snap> s_direct1, s_seq0;
        auto no_action = [](int) {};
        auto recoarsen_keep1 = [&](int) { U.Recoarsen(nullptr, true); };
        auto recoarsen_keep0 = [&](int) { U.Recoarsen(nullptr, false); };
        track("stale", false, true, no_action, nullptr, nullptr);
        track("direct-keep1", true, false, recoarsen_keep1, nullptr,
              [&](int) { s_direct1.push_back(snap()); });
        track("seq-keep1", false, true, recoarsen_keep1, [&](int k) { return &s_direct1[k]; },
              nullptr);
        track("seq-keep0", false, true, recoarsen_keep0, nullptr,
              [&](int) { s_seq0.push_back(snap()); });
        track("rawbasis", false, true,
              [&](int) {
                std::vector<LatticeFermionF> b = H.DiagRawBasisDoubled();
                U.Recoarsen(&b, false);
              },
              [&](int k) { return &s_seq0[k]; }, nullptr);
        // The default soft action in sequence: GridMGHierarchy's refresh (warm rounds on the kept
        // raw vectors, then the coarsening) on every U_k, through the soft tier as the HMC
        // triggers it (the pending flag before the gauge import, the action at Prepare). It
        // changes the raw vectors, so it runs after every track that reads them.
        progress("track seq-refresh start");
        restore();
        for (int k = 0; k < rc_steps; ++k) {
          progress("track seq-refresh step " + std::to_string(k + 1) + " start");
          H.NotePendingRebuild();
          set_gauge(Useq[k]);
          H.Prepare();
          measure(tag("seq-refresh", k), Useq[k], nullptr, k == rc_steps - 1);
          progress("track seq-refresh step " + std::to_string(k + 1) + " end");
        }
        progress("track seq-refresh end");
        track("rebuild", false, false, [&](int) { H.Build(); }, nullptr, nullptr);
        progress("part 2 end");
      }
      if (boss) std::cout << "CHECKERBOARD " << cbn << (pass ? " PASS" : " FAIL") << std::endl;
      all_pass = all_pass && pass;
    }
    if (boss) std::cout << "TEST RESULT: " << (all_pass ? "PASS" : "FAIL") << std::endl;
  }
  Grid_finalize();
  return all_pass ? 0 : 1;
}
