// gen_qcd_hasenbusch_tune_compact_schur.cc
//
// HMC and Hasenbusch mass tuning for 2+1 flavour Wilson-clover QCD with stout-smeared links.
// The clover term is stored compactly (CompactWilsonCloverFermion, about 6x less host memory
// than WilsonCloverFermion), and the light sector is even-odd (Schur) preconditioned:
// det(M_l)^2 is a TwoFlavourSchurCloverAction monomial plus QCDLogDetCompactCloverEOAction,
// with TwoFlavourSchurCloverRatioAction levels when HASEN_LADDER is set.
//
// The physics parameters (params.h, overridable by environment variables) default to a
// 16^3x48 ensemble at beta 6.1; the launchers set every value for the ensemble they run.
//
// Physics: represents det(M_l)^2 as a Hasenbusch ratio chain (HASEN_LADDER)
//          capped by a bare-det tail at the heaviest ladder mass, matching the
//          ensemble's Chroma action (no Pauli-Villars).
// Prints a "FORCES traj=N ..." line per trajectory for easy grep + analysis.
// Checkpointing: opt-in via CKPT_DIR -- per-trajectory
// ILDG .lime config + RNG state, with CKPT_RESUME_TRAJ stream resume.  Unset =
// no configuration is written.  See the Checkpointer block in main.
//
// Key env vars:
//   HASEN_LADDER   Comma-separated masses light->heavy, e.g.
//                  "-0.2416,-0.2400,-0.2320,-0.2180,-0.1870"
//                  Lightest must equal MASS_LIGHT. Heaviest entry is the
//                  bare-det tail mass (no Pauli-Villars is appended).
//   HASEN_TAIL_LEVEL  "outer" (default) = tail integrates with the ladder
//                  rungs; "inner" = tail on the fine gauge level -- Chroma's
//                  has_cancel_2flav placement (the ensemble's Chroma input puts it
//                  in the inner n_steps=2 sub-integrator with lw_tree_gauge).
//   HASEN_GRID_MG_RUNGS  Comma-separated ratio-rung indices (the k of "PF<k>")
//                  whose deriv/action solves run through the Grid multigrid
//                  (src/grid_mg/: Grid's multigrid classes, tunables GRID_MG_*);
//                  the lowest listed rung donates the one shared hierarchy.  Unset = Grid CG.
//   HASEN_GRID_MG_HEATBATH_RUNGS  Ratio rungs (each also in HASEN_GRID_MG_RUNGS) whose
//                  heatbath solve (mass ladder[k+1]) runs through the same hierarchy.
//   HASEN_GRID_MG_DENSE_RUNGS, HASEN_GRID_MG_DENSE_HEATBATH_RUNGS  The Grid-MG rungs (resp.
//                  heatbaths) preconditioned with the exact dense coarsest-level solve; the
//                  others use the GCR coarsest level.  Unset = rungs 0,1 (heatbath: rung 0)
//                  where they use the multigrid; set EMPTY = none (GCR everywhere).
//                  The multigrid's refresh modes are GRID_MG_SOFT_ACTION, _ESCALATE_WITHIN,
//                  _REFRESH_ROUNDS, _RECOARSEN_EVERY, _KEEP_LEVEL2, _TRAJ_RESET
//                  (src/grid_mg/grid_mg_params.h). Defaults: a warm
//                  refresh on the soft trigger and a cold rebuild at the start of every
//                  trajectory. GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0 gives a
//                  rebuild on the soft trigger and keeps the setup across trajectories.
//   HASEN_GRID_MG_STRONG_RUNGS  Grid-MG rungs whose deriv/action solves use the stronger GCR
//                  coarsest level (GRID_MG_COARSE2_STRONG_TOL, _MMAX, _NSTEP) in place of the
//                  dense or the plain GCR one.  Unset or empty = none.
//   HASEN_GRID_MG_COARSE2_EO_RUNGS  Grid-MG rungs whose deriv/action solves use the GCR
//                  coarsest level on its even-odd Schur complement.  Unset or empty = none.
//                  GRID_MG_COARSE_EO=1 does the same for level 1, on every Grid-MG rung.
//   HASEN_GRID_MG_SMOOTHER_FULL_RUNGS  Grid-MG rungs whose deriv/action solves orthogonalise
//                  every fine smoother step against all before it.  Unset or empty = none.
//                  HASEN_GRID_MG_SMOOTHER_FULL_GROWTH (default 1.1): a rung goes back to the
//                  GRID_MG_SMOOTHER_MMAX window once a solve takes more than this times its
//                  iterations right after the last setup action, until the next one.  0 = never.
//   HASEN_GRID_MIXED_CG_RUNGS  Ratio rungs (none in HASEN_GRID_MG_RUNGS) whose deriv and
//                  action solves run Grid mixed-precision CG (one solver, cg_tol_drv).
//   HASEN_GRID_MIXED_CG_HEATBATH_RUNGS  Ratio rungs (none in HASEN_GRID_MG_HEATBATH_RUNGS)
//                  whose heatbath runs Grid mixed-precision CG (cg_tol_act).  All three:
//                  unset = the plain Grid CG route, byte-identical.
//   HASEN_GRID_REUSE_SOLUTION  1 = a rung in one of the lists above keeps its last deriv/action
//                  solution and returns it when the same solve is asked for again: the first
//                  force after the initial action, the final action after the last force
//                  (src/grid_mg/last_solution_rung_solver.h).  Unset, empty or 0 = every
//                  solve is done; other values exit(1).
//   HASEN_GRID_FUSED_CLOVER_FORCE  1 = fused clover force (hasen/fused_clover_force.h): the
//                  ratio rungs, the tail and the strange MP RHMC accumulate their MooDeriv/MeeDeriv
//                  outer products and run ONE clover-derivative pass per force call.  Unset,
//                  empty or 0 = the per-call derivatives, byte-identical; other values exit(1).
//   HASEN_GRID_RELIABLE_CG  1 = the light Grid mixed-precision CG solves (the tail's deriv and
//                  the HASEN_GRID_MIXED_CG_* rungs) run ONE fp32 CG with fp64 reliable updates
//                  (ConjugateGradientReliableUpdate) instead of restarted fp32 CGs and an fp64
//                  patch-up; same fp64 clean-up CG, same tolerance.  HASEN_GRID_RELIABLE_CG_DELTA
//                  in (0,1), default 0.01, on |r|^2 (= QUDA's delta 0.1, which acts on |r|).  Unset, empty
//                  or 0 = MixedPrecisionConjugateGradient, byte-identical; other values exit(1).
//   HASEN_GRID_PADDED_SMEAR, HASEN_GRID_FS_STENCIL, HASEN_GRID_FAST_LINKS,
//   HASEN_GRID_FUSED_CLOVER_BUILD  The force work outside the solves:
//                  padded-cell stout smearing and pullback, the
//                  import's field strength through a padded stencil, the doubled links with cached
//                  coordinates, the compact clover term in one kernel.
//                  DEFAULT ON: unset, empty or 1 = these paths, which give the same bits as
//                  Grid's generic code for the same steps; 0 = that generic code; other values
//                  stop the run with a GRID_ASSERT. Parsing:
//                  Grid/qcd/action/pseudofermion/hasen/default_on_switch.h.
//   N_TRAJ         Number of trajectories (default 5)
//   MDSTEPS        MD steps per trajectory (default 20)
//   IMPORT_CFG     Path to starting gauge config (NERSC or Chroma LIME)
//   MASS_LIGHT     Light quark mass (default -0.2450, params.h)
//   MASS_STRANGE   Strange quark mass (default -0.2450, params.h)
//   CSW            Clover coefficient (default 1.24930970916466, params.h)
//   BETA           Gauge coupling (default 6.1, params.h)
//   U0             Mean-field u0 for LW rect coefficient (default 1.0 = tree-level)
//   GAUGE_INNER_MULT  Gauge sub-steps per fermion step (legacy level family, default 2)

#include "params.h"
#include <chrono>
#include <cstring>
#include <iomanip>
#include <set>
#include <sstream>
#include <Grid/Grid.h>
#include <Grid/parallelIO/IldgIO.h>
#include <Grid/qcd/action/pseudofermion/QCDLogDetCompactCloverEOAction.h>
#include <Grid/qcd/action/pseudofermion/TwoFlavourSchurCloverAction.h>
#include <Grid/qcd/action/pseudofermion/TwoFlavourSchurCloverRatioAction.h>
#include <Grid/qcd/action/pseudofermion/OneFlavourSchurCloverRationalActionMP.h>
// EVEN-parity Grid-native Schur monomial — same parity as the QUDA force path,
// opt-in via STRANGE_EVEN=1 for same-parity grid-vs-quda force validation.
#include <Grid/qcd/action/pseudofermion/OneFlavourSchurCloverRationalActionEven.h>
#include <Grid/qcd/action/gauge/PlaqPlusRectangleAction.h>
#include <Grid/qcd/observables/plaquette.h>
#include <Grid/qcd/observables/polyakov_loop.h>
#include <Grid/algorithms/iterative/ConjugateGradientMixedPrec.h>
#include <Grid/algorithms/iterative/ConjugateGradientMultiShiftMixedPrec.h>
// Grid multigrid rung solver (HASEN_GRID_MG_RUNGS, _HEATBATH_RUNGS) and mixed-precision CG
// rung solver (HASEN_GRID_MIXED_CG_RUNGS, _HEATBATH_RUNGS): header-only, in src/grid_mg/.
// Nothing in them runs unless one of those variables is set.
#include "grid_mg/grid_mg_schur_solver.h"
#include "grid_mg/mixed_cg_rung_solver.h"
#include "grid_mg/ratio_action_rung_solver.h"
#include "grid_mg/last_solution_rung_solver.h"
// MD reversibility test (HASEN_GRID_REVERSIBILITY, validation runs): header-only, src/.  Unset =
// plain HybridMonteCarlo::evolve; see the HMC block at the end of main.
#include "hmc_reversibility.h"
// Fused clover force (HASEN_GRID_FUSED_CLOVER_FORCE): header-only; the Schur clover action
// headers include it too.  Nothing in it runs unless the variable is 1.
#include <Grid/qcd/action/pseudofermion/hasen/fused_clover_force.h>
// Padded-cell stout smearing and pullback (HASEN_GRID_PADDED_SMEAR): header-only.
#include <Grid/qcd/action/pseudofermion/hasen/padded_stout.h>

using namespace Grid;
using namespace HasenHMC;

// ---------------------------------------------------------------------------
// Subclass of TwoFlavourSchurCloverAction that re-syncs the SP operator from the
// raw gauge field before each deriv(), delegating the CG work to the MP wrapper
// installed as the DerivativeSolver, so the light Schur tail can run a mixed-precision
// force on the compact operator.  Templated on the operator types -> binds to
// CompactWilsonCloverFermion (the FermOpD_/FermOpF_ args below).
// ---------------------------------------------------------------------------
namespace Grid {
template <class ImplD, class ImplF,
          class FermOpD_ = WilsonCloverFermion<ImplD, CloverHelpers<ImplD>>,
          class FermOpF_ = WilsonCloverFermion<ImplF, CloverHelpers<ImplF>>>
class TwoFlavourSchurCloverActionMP
    : public TwoFlavourSchurCloverAction<ImplD, FermOpD_> {
 public:
  typedef TwoFlavourSchurCloverAction<ImplD, FermOpD_> Base;
  typedef FermOpD_ FermOpD;
  typedef FermOpF_ FermOpF;
  typedef typename ImplD::GaugeField GaugeField;

  TwoFlavourSchurCloverActionMP(typename Base::FermionOperator &opD,
                                FermOpF &opF,
                                OperatorFunction<typename Base::FermionField> &DS,
                                OperatorFunction<typename Base::FermionField> &AS)
      : Base(opD, DS, AS), opF_(opF) {}

  void deriv(const GaugeField &U, GaugeField &dSdU) override {
    // Refresh SP operator from the raw gauge field U (per-mu precisionChange).
    typename ImplF::GaugeField UmuF(opF_.GaugeGrid());
    // One precisionChange with a persistent workspace (HASEN_GRID_FAST_LINKS on, the default;
    // hasen/fast_import.h), or with =0 the per-direction loop: the same values.
    HasenGaugeToSingle(UmuF, U);
    // The import dispatch (hasen/fast_import.h), as for the fp64 operator in Base::deriv:
    // with HASEN_GRID_SHARE_FIELDSTRENGTH / HASEN_GRID_GPU_CLOVER_INV on, the fp32 clover term is
    // built and inverted on the device; with both off it is the stock opF_.ImportGauge(UmuF),
    // which builds and inverts the clover term on the host (Eigen). Not GuardedImportGauge: U is
    // new at every deriv, so its skip test never hits and its shadow gauge field only takes device memory.
    ImportGaugeDispatch(opF_, UmuF);
    Base::deriv(U, dSdU);
  }

 private:
  FermOpF &opF_;
};
}  // namespace Grid

// ---------------------------------------------------------------------------
// Mixed-precision CG wrapper.  Its one instance is CG_light_md, the tail's
// DerivativeSolver (TwoFlavourSchurCloverActionMP).
// reliable_delta > 0 (HASEN_GRID_RELIABLE_CG=1): the solve is
// ONE ConjugateGradientReliableUpdate instead (ReliableUpdateCGSolve, see
// grid_mg/mixed_cg_rung_solver.h for why and for the semantics), and prints the
// MixedPrecCGRungSolver's line under the tag "[GridMixedCG <name>]": the tail has
// no such line on the MPCG path, so this gives it per-solve counters there too.
// reliable_delta = 0 (default) = MixedPrecisionConjugateGradient (MPCG).
// ---------------------------------------------------------------------------
template <class FieldD, class FieldF, class SchurOpD, class SchurOpF>
class MixedPrecCGWrapper : public OperatorFunction<FieldD> {
 public:
  using OperatorFunction<FieldD>::operator();

  MixedPrecCGWrapper(RealD tol, int max_inner, int max_outer,
                     GridBase *rbgrid_f, SchurOpD &schur_d, SchurOpF &schur_f,
                     RealD reliable_delta = 0.0, std::string name = "")
      : tol_(tol), max_inner_(max_inner), max_outer_(max_outer),
        rbgrid_f_(rbgrid_f), schur_d_(schur_d), schur_f_(schur_f),
        reliable_delta_(reliable_delta), name_(std::move(name)) {
    GRID_ASSERT(reliable_delta_ == 0.0 || (reliable_delta_ > 0.0 && reliable_delta_ < 1.0));
  }

  void operator()(LinearOperatorBase<FieldD> &, const FieldD &src,
                  FieldD &sol) override {
    if (reliable_delta_ > 0.0) {
      const double t0 = usecond();
      const ReliableCGResult r = ReliableUpdateCGSolve<FieldD, FieldF>(
          tol_, max_inner_, reliable_delta_, rbgrid_f_, schur_f_, schur_d_, src, sol);
      ++calls_;
      // The MixedPrecCGRungSolver line's field names, in MPCG's slots: "restarts" carries the
      // reliable updates (fp64 residual recomputations) of the one fp32 CG.
      std::cout << GridLogMessage << "[GridMixedCG " << name_ << "] solve " << calls_
                << " inner " << r.fp32_iterations << " restarts " << r.reliable_updates
                << " final_fp64 " << r.cleanup_iterations << " true_rel_residual "
                << r.true_rel_residual << " tol " << tol_ << " seconds "
                << (usecond() - t0) / 1.0e6 << " | reliable_update delta "
                << reliable_delta_ << std::endl;
      return;
    }
    MixedPrecisionConjugateGradient<FieldD, FieldF> MPCG(
        tol_, max_inner_, max_outer_, rbgrid_f_, schur_f_, schur_d_);
    MPCG(src, sol);
  }

 private:
  RealD tol_; int max_inner_, max_outer_;
  GridBase *rbgrid_f_;
  SchurOpD &schur_d_; SchurOpF &schur_f_;
  RealD reliable_delta_;  // 0 = MPCG
  std::string name_;
  long long calls_ = 0;
};

// ---------------------------------------------------------------------------
// ForceNormObserver: prints one grep-able FORCES line per trajectory.
// Format: FORCES traj=N PF0=X PF1=X ... Tail=X Strange=X Gauge=X
// ---------------------------------------------------------------------------
struct ForceNormObserver : public HmcObservable<LatticeGaugeField> {
  struct Ref { std::string name; Action<LatticeGaugeField> *act; };
  std::vector<Ref> refs;

  void TrajectoryComplete(int traj, LatticeGaugeField &,
                          GridSerialRNG &, GridParallelRNG &) override {
    std::cout << GridLogMessage << "FORCES traj=" << traj;
    for (auto &r : refs)
      std::cout << " " << r.name << "=" << r.act->deriv_norm_average();
    std::cout << std::endl;
  }
};

// ---------------------------------------------------------------------------
// GridMGTrajResetObserver (GRID_MG_TRAJ_RESET=1, the default): tells the Grid-MG hierarchy that a
// trajectory ended, so it rebuilds cold before the next multigrid solve, the next trajectory's
// first (its heatbath). An observable because the trajectory loop is Grid's
// (HybridMonteCarlo::evolve calls every observable between trajectories, after the
// accept/reject); listed only when the switch is on.
// ---------------------------------------------------------------------------
struct GridMGTrajResetObserver : public HmcObservable<LatticeGaugeField> {
  GridMGHierarchy *H = nullptr;
  void TrajectoryComplete(int, LatticeGaugeField &, GridSerialRNG &, GridParallelRNG &) override
  {
    if (H) H->NoteTrajectoryEnd();
  }
};

// ---------------------------------------------------------------------------
// main
// ---------------------------------------------------------------------------
int main(int argc, char **argv) {
  Grid_init(&argc, &argv);
  InnerProductLanes();  // reads GRID_INNER_PRODUCT_LANES here: its log line is muted inside a solver

  // -- Grid setup ------------------------------------------------------------
  Coordinate latt = lattice_size();
  Coordinate simd = GridDefaultSimd(Nd, vComplex::Nsimd());
  Coordinate mpi  = GridDefaultMpi();
  GridCartesian         Grid_(latt, simd, mpi);
  GridRedBlackCartesian RBGrid_(&Grid_);

  // Single-precision grids for mixed-precision strange RHMC.
  GridCartesian         GridF(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
  GridRedBlackCartesian RBGridF(&GridF);

  // -- Run parameters --------------------------------------------------------
  int n_traj  = 5;
  int mdsteps = 20;
  if (const char *nt = std::getenv("N_TRAJ");  nt && *nt) n_traj  = std::atoi(nt);
  if (const char *ms = std::getenv("MDSTEPS"); ms && *ms) mdsteps = std::atoi(ms);
  std::cout << GridLogMessage << "N_TRAJ=" << n_traj
            << "  MDSTEPS=" << mdsteps << std::endl;
  // FORCES_ONLY=1: force evaluations at the imported configuration, no trajectory (the
  // FORCES_ONLY block below). A strict switch (params.h env_switch): unset, empty or 0 = HMC.
  const bool forces_only = HasenHMC::detail::env_switch("FORCES_ONLY");

  // -- TRAJL is MANDATORY for HMC (no compiled-in default) ---------------------
  // A silent trajL default lets runs differ in trajectory length unnoticed,
  // making HMC timings non-comparable.  Require TRAJL explicitly
  // and fail fast HERE -- before the config load.  Forces-only
  // runs don't use the integrator, so they are exempt.
  if (!forces_only) {
    const char *tl = std::getenv("TRAJL");
    if (!tl || !*tl) {
      std::cout << GridLogMessage
                << "FATAL: TRAJL is not set.  This driver has no default trajectory "
                   "length for HMC -- set it explicitly, e.g. TRAJL=1.0."
                << std::endl;
      Grid_finalize();
      return 1;
    }
  }

  // -- Hasenbusch ladder -----------------------------------------------------
  // HASEN_LADDER: comma-separated masses, strictly increasing (light->heavy).
  // Lightest entry must equal MASS_LIGHT.  Heaviest entry is the bare-det Tail
  // mass (no Pauli-Villars is appended -- see note below).
  // If unset: single-level (no Hasenbusch) -- use for baseline timing.
  std::vector<RealD> ladder;
  if (const char *hl = std::getenv("HASEN_LADDER"); hl && *hl) {
    std::string s(hl); size_t pos = 0, c;
    while ((c = s.find(',', pos)) != std::string::npos) {
      ladder.push_back(std::atof(s.substr(pos, c - pos).c_str())); pos = c + 1;
    }
    if (pos < s.size()) ladder.push_back(std::atof(s.substr(pos).c_str()));
    if (ladder.size() < 2) { std::cerr << "HASEN_LADDER needs >= 2 masses.\n"; exit(1); }
    for (size_t i = 1; i < ladder.size(); ++i)
      if (!(ladder[i] > ladder[i-1])) {
        std::cerr << "HASEN_LADDER must be strictly increasing.\n"; exit(1);
      }
  } else {
    ladder = { mass_light };
    std::cout << GridLogMessage << "HASEN_LADDER not set -- single-level baseline." << std::endl;
  }
  // No Pauli-Villars: the chain is capped by a bare-det tail on the heaviest
  // ladder mass (ladder.back()), matching the ensemble's Chroma action
  // (a TWO_FLAVOR_EOPREC_CONSTDET_FERM_MONOMIAL at that mass), so the telescoping
  // recovers det(M_l)^2 exactly with no leftover PV factor.

  std::cout << GridLogMessage << "Hasenbusch chain (" << (ladder.size()-1)
            << " ratios + bare-det tail at " << ladder.back() << "):";
  for (auto m : ladder) std::cout << " " << m;
  std::cout << std::endl;

  // -- RNG -------------------------------------------------------------------
  // HMC_SEED_OFFSET=k shifts every seed integer by k, giving an independent
  // momentum/pseudofermion stream. Unset/0 = the fixed seeds below.
  GridSerialRNG   sRNG;
  GridParallelRNG pRNG(&Grid_);
  int seed_off = 0;
  if (const char *so = std::getenv("HMC_SEED_OFFSET")) seed_off = std::atoi(so);
  if (seed_off)
    std::cout << GridLogMessage << "HMC_SEED_OFFSET=" << seed_off << std::endl;
  sRNG.SeedFixedIntegers({11 + seed_off, 12 + seed_off, 13 + seed_off,
                          14 + seed_off, 15 + seed_off});
  pRNG.SeedFixedIntegers({16 + seed_off, 17 + seed_off, 18 + seed_off,
                          19 + seed_off, 20 + seed_off});

  // -- Checkpointer (config I/O) ---------------------------------------------
  // CKPT_DIR=<dir> enables per-trajectory checkpointing via Grid's stock
  // ILDGHmcCheckpointer: gauge -> <dir>/ckpoint_lat.<traj> (ILDG .lime,
  // readable back through this driver's own IMPORT_CFG path and by Chroma
  // tooling), full RNG state (serial+parallel) -> <dir>/ckpoint_rng.<traj>.
  // Unset = no checkpointing (accepted configs are not saved).
  //   CKPT_INTERVAL=<n>     save every n-th trajectory (default 1).
  //   CKPT_START_TRAJ=<n>   trajectory-numbering offset for a FRESH start from
  //                         IMPORT_CFG (e.g. 2000 -> first save ckpoint_lat.2001).
  //   CKPT_RESUME_TRAJ=<n>  resume a stream: restore gauge + BOTH RNGs from
  //                         <dir>/ckpoint_{lat,rng}.<n> (IMPORT_CFG ignored, the
  //                         fixed seeds above overwritten) and continue at n+1.
  // Checkpoints are written after EVERY trajectory incl. rejects (the RNG state
  // must advance for stream continuity; a rejected trajectory re-saves the
  // reverted gauge field with the post-reject RNG).
  std::unique_ptr<ILDGHmcCheckpointer<PeriodicGimplR>> Ckpt;
  int ckpt_start = 0;
  if (const char *cd = std::getenv("CKPT_DIR"); cd && *cd) {
    CheckpointerParameters cp;
    cp.config_prefix  = std::string(cd) + "/ckpoint_lat";
    cp.smeared_prefix = std::string(cd) + "/ckpoint_lat_smr";
    cp.rng_prefix     = std::string(cd) + "/ckpoint_rng";
    cp.saveInterval   = 1;
    if (const char *ci = std::getenv("CKPT_INTERVAL"); ci && *ci)
      cp.saveInterval = std::atoi(ci);
    cp.saveSmeared    = false;
    cp.format         = "IEEE64BIG";
    Ckpt = std::make_unique<ILDGHmcCheckpointer<PeriodicGimplR>>(cp);
    std::cout << GridLogMessage << "[Ckpt] CKPT_DIR=" << cd
              << " interval=" << cp.saveInterval << std::endl;
  }
  if (const char *st = std::getenv("CKPT_START_TRAJ"); st && *st)
    ckpt_start = std::atoi(st);
  int ckpt_resume = -1;
  if (const char *rt = std::getenv("CKPT_RESUME_TRAJ"); rt && *rt)
    ckpt_resume = std::atoi(rt);
  if (ckpt_resume >= 0 && !Ckpt) {
    std::cout << GridLogMessage
              << "FATAL: CKPT_RESUME_TRAJ requires CKPT_DIR." << std::endl;
    Grid_finalize();
    return 1;
  }

  // -- Gauge field -----------------------------------------------------------
  LatticeGaugeField Umu(&Grid_);
  if (ckpt_resume >= 0) {
    std::cout << GridLogMessage << "[Ckpt] CKPT_RESUME_TRAJ=" << ckpt_resume
              << " -- restoring gauge + RNG state (IMPORT_CFG ignored)" << std::endl;
    Ckpt->CheckpointRestore(ckpt_resume, Umu, sRNG, pRNG);
    ckpt_start = ckpt_resume;
  } else if (const char *ic = std::getenv("IMPORT_CFG"); ic && *ic) {
    std::cout << GridLogMessage << "IMPORT_CFG=" << ic << std::endl;
    FILE *fp = std::fopen(ic, "rb"); char magic[16] = {0};
    if (fp) { std::fread(magic, 1, sizeof(magic), fp); std::fclose(fp); }
    FieldMetaData header;
    if (std::memcmp(magic, "BEGIN_HEADER", 12) == 0) {
      NerscIO::readConfiguration<GaugeStatistics<PeriodicGimplR>>(Umu, header, std::string(ic));
    } else {
      IldgReader IR; IR.open(std::string(ic));
      IR.readConfiguration(Umu, header); IR.close();
    }
  } else {
    std::cout << GridLogMessage << "No IMPORT_CFG -- cold start." << std::endl;
    SU<Nc>::ColdConfiguration(pRNG, Umu);
  }

  // Plaquette of the loaded/initial gauge field -- validates that IMPORT_CFG was
  // read correctly (compare to the plaquette recorded for the configuration).
  std::cout << GridLogMessage << "Initial plaquette = "
            << std::setprecision(10)
            << WilsonLoops<PeriodicGimplR>::avgPlaquette(Umu) << std::endl;

  // -- Fermion operator setup ------------------------------------------------
  // Compact operator must use CompactCloverHelpers -- that is what libGrid
  // explicitly instantiates (CloverHelpers would link-fail).
  typedef CompactWilsonCloverFermion<WilsonImplR, CompactCloverHelpers<WilsonImplR>> WCF;
  typedef CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>> WCF_f;

  // SP gauge field for mixed-precision strange.
  LatticeGaugeFieldF UmuF(&GridF);
  {
    LatticeColourMatrix  Ud(&Grid_); LatticeColourMatrixF Uf(&GridF);
    for (int mu = 0; mu < Nd; ++mu) {
      Ud = PeekIndex<LorentzIndex>(Umu, mu);
      precisionChange(Uf, Ud);
      PokeIndex<LorentzIndex>(UmuF, Uf, mu);
    }
  }

  // Antiperiodic BC in time (matches Chroma <boundary>1 1 1 -1</boundary>).
  WilsonImplParams impl_p, impl_pF;
  impl_p.boundary_phases  = std::vector<Complex>({1., 1., 1., -1.});
  impl_pF.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
  WilsonAnisotropyCoefficients anis;

  // One DP light operator per ladder mass (heaviest = bare-det tail mass; no PV).
  int n_ops = (int)ladder.size();
  std::vector<std::unique_ptr<WCF>> LightOps;
  for (int i = 0; i < n_ops; ++i)
    LightOps.emplace_back(std::make_unique<WCF>(
        Umu, Grid_, RBGrid_, ladder[i], csw, csw, /*cF=*/1.0, anis, impl_p));
  std::cout << GridLogMessage << "Built " << n_ops << " DP light operators." << std::endl;

  // SP light operators (one per ladder mass) for the mixed-precision light Schur
  // MD force -- mirrors the strange DP+SP pattern below.
  std::vector<std::unique_ptr<WCF_f>> LightOpsF;
  for (int i = 0; i < n_ops; ++i)
    LightOpsF.emplace_back(std::make_unique<WCF_f>(
        UmuF, GridF, RBGridF, ladder[i], csw, csw, /*cF=*/1.0, anis, impl_pF));

  // Strange: DP + SP for mixed-precision multishift RHMC.
  WCF   StrangeOp (Umu,  Grid_,  RBGrid_,  mass_strange, csw, csw, /*cF=*/1.0, anis, impl_p);
  WCF_f StrangeOpF(UmuF, GridF, RBGridF,  mass_strange, csw, csw, /*cF=*/1.0, anis, impl_pF);

  // -- Solvers ---------------------------------------------------------------
  // CG tolerances are env-overridable for fast Hasenbusch mass tuning -- the force
  // norms used for tuning are insensitive to solve precision.  Defaults reproduce
  // production (action/heatbath 1e-8, force 1e-6); e.g. TUNE_CG_TOL_ACTION=1e-4
  // TUNE_CG_TOL_DERIV=1e-4 cuts the dominant light-quark solves substantially.
  const RealD cg_tol_act = HasenHMC::detail::env_real("TUNE_CG_TOL_ACTION", cg_tol);
  const RealD cg_tol_drv = HasenHMC::detail::env_real("TUNE_CG_TOL_DERIV", 1e-6);
  // TUNE_CG_TOL_STRANGE loosens the strange RHMC's multishift CG (otherwise
  // pinned to the production cg_tol regardless of TUNE_CG_TOL_*) -- only
  // matters when the strange sector is actually evaluated (full HMC, or
  // FORCES_ONLY without FORCES_SKIP_STRANGE).
  const RealD cg_tol_strange = HasenHMC::detail::env_real("TUNE_CG_TOL_STRANGE", cg_tol);
  std::cout << GridLogMessage << "CG tol: action/heatbath=" << cg_tol_act
            << " deriv=" << cg_tol_drv << " strange=" << cg_tol_strange << std::endl;
  ConjugateGradient<LatticeFermion> CG_action(cg_tol_act, cg_max);  // ratio S() + heatbath
  ConjugateGradient<LatticeFermion> CG_deriv(cg_tol_drv,  cg_max);  // ratio deriv()

  // -- HASEN_GRID_FUSED_CLOVER_FORCE: fused clover force ----------------------
  // 1 = the TwoFlavourSchurCloverRatioAction, TwoFlavourSchurCloverAction (tail) and
  // OneFlavourSchurCloverRationalActionMP (strange) derivs accumulate their MooDeriv/MeeDeriv
  // outer products into one field and run ONE clover pass per force call
  // (hasen/fused_clover_force.h; the clover derivative is real-linear in the outer product).
  // Hopping derivatives, LogDets and STRANGE_EVEN are untouched.  Exact up to
  // summation order.  Strict parse: unset, empty or 0 = per-call derivatives (byte-identical,
  // nothing printed); 1 = on (one log line here, one per action at its first fused pass).
  if (HasenHMC::detail::env_switch("HASEN_GRID_FUSED_CLOVER_FORCE")) {
    FusedCloverForceEnabled() = true;
    std::cout << GridLogMessage
              << "HASEN_GRID_FUSED_CLOVER_FORCE=1: fused clover force ON (ratio rungs, tail, "
                 "strange MP RHMC: one accumulated outer product, one clover pass per force call)"
              << std::endl;
  }

  // -- HASEN_GRID_RELIABLE_CG: one reliable-update CG for the light mixed-CG solves ------
  // 1 = the light solves that run Grid's MixedPrecisionConjugateGradient -- the tail's deriv
  // (CG_light_md, below) and every MixedPrecCGRungSolver (HASEN_GRID_MIXED_CG_RUNGS deriv + S,
  // HASEN_GRID_MIXED_CG_HEATBATH_RUNGS heatbath) -- run ConjugateGradientReliableUpdate: ONE fp32
  // CG whose residual is recomputed in fp64 whenever |r|^2 has fallen by
  // HASEN_GRID_RELIABLE_CG_DELTA (default 0.01: QUDA's delta acts on |r|, so its 0.1 is 0.01 here)
  // since the last recomputation, then the same fp64 clean-up CG at the same tolerance as MPCG's
  // patch-up.  Why: MPCG restarts the fp32 CG and each restart discards the Krylov space, which
  // costs iterations.  Same
  // stopping test, so results agree to solver tolerance, not bitwise; semantics in
  // grid_mg/mixed_cg_rung_solver.h.  Untouched: CG_deriv / CG_action (plain fp64 CG), the strange
  // multishift, Grid-MG.  Strict parse: unset, empty or 0 = MPCG, byte-identical, nothing printed
  // and the DELTA variable not read; 1 = on (one log line here); other values exit(1).
  RealD grid_reliable_cg_delta = 0.0;  // 0 = off (the MixedPrecCG* solvers' MPCG)
  if (HasenHMC::detail::env_switch("HASEN_GRID_RELIABLE_CG")) {
    grid_reliable_cg_delta = 0.01;
    if (const char *d = std::getenv("HASEN_GRID_RELIABLE_CG_DELTA"); d && *d) {
      char *end = nullptr;
      grid_reliable_cg_delta = std::strtod(d, &end);
      if (end == d || *end != '\0' ||
          !(grid_reliable_cg_delta > 0.0 && grid_reliable_cg_delta < 1.0)) {
        std::cerr << "HASEN_GRID_RELIABLE_CG_DELTA=" << d << ": must be a number in (0,1).\n";
        exit(1);
      }
    }
    std::cout << GridLogMessage
              << "HASEN_GRID_RELIABLE_CG=1: light mixed-precision CG solves (tail deriv, "
                 "HASEN_GRID_MIXED_CG_* rungs) = ConjugateGradientReliableUpdate, Delta="
              << grid_reliable_cg_delta << " on |r|^2, fp32 iterations max " << cg_max
              << ", fp64 clean-up CG at the same tol" << std::endl;
  }

  // -- Actions ---------------------------------------------------------------
  // EO-SCHUR light sector.
  //   det(M_l)^2 = [Prod_k det(Schur(m_k))^2 / det(Schur(m_{k+1}))^2] * det(Schur(m_last))^2
  //                x det(M_ee(m_0))^2
  // The Schur ratios are EO ratio actions; the Schur tail is an EO-Schur monomial; the
  // clover-block (M_ee) determinants telescope across the ladder to a SINGLE log-det at the
  // LIGHTEST mass (Nf=2).  Single-level baseline (no HASEN_LADDER) -> one Schur monomial + one
  // light log-det.

  // Light EO log-det: det(M_ee(mass_light))^2  (Nf=2; lightest mass = LightOps[0]).
  QCDLogDetCompactCloverEOAction<WilsonImplR> LightLogDet(*LightOps[0], 2);
  LightLogDet.is_smeared = true;
  Action<LatticeGaugeField> *LightLogDetPtr = &LightLogDet;

  // Hasenbusch ratio levels (EO/Schur-preconditioned, clover-correct).
  //   det(Schur(ladder[k]))^2 / det(Schur(ladder[k+1]))^2  via
  //   TwoFlavourSchurCloverRatioAction(NumOp=heavy, DenOp=light, DS, AS) -- the
  //   Schur-only ratio class (no ConstEE assumption, unlike Grid's
  //   TwoFlavourEvenOddRatio.h, which asserts ConstEE() and so aborts for clover).  The EE
  //   determinant is supplied separately by LightLogDet above (telescoping).
  // By default every rung solves with plain fp64 CG (CG_deriv / CG_action); HASEN_GRID_MG_RUNGS
  // and HASEN_GRID_MIXED_CG_RUNGS (below) route chosen rungs to other solvers.
  int n_pf = n_ops - 1;
  // Grid multigrid (HASEN_GRID_MG_RUNGS, parsed and built below): one hierarchy at the
  // donor rung's mass and one GridMGSchurSolver per listed rung.  Declared HERE, at main()'s
  // scope and before RatioPF, so they outlive the ratio actions that reference them and the
  // integrator.  Both stay empty (nothing constructed) when HASEN_GRID_MG_RUNGS is unset.
  std::unique_ptr<GridMGHierarchy> GridMGH;
  std::vector<std::unique_ptr<GridMGSchurSolver>> GridMGRungSolver(n_pf);
  // Parsed and built after the Grid-MG block: the MG heatbath solvers (at NumOp's mass,
  // sharing GridMGH, so declared after it) and the mixed-precision CG rung solvers, deriv/S and
  // heatbath.  Same scope rule: before RatioPF; empty when unset.
  std::vector<std::unique_ptr<GridMGSchurSolver>> GridMGHeatbathSolver(n_pf);
  std::vector<std::unique_ptr<MixedPrecCGRungSolver>> GridMixedRungSolver(n_pf);
  std::vector<std::unique_ptr<MixedPrecCGRungSolver>> GridMixedHeatbathSolver(n_pf);
  // HASEN_GRID_REUSE_SOLUTION=1: around each deriv/S rung solver, returns the last solution
  // when the same solve is asked for again; empty when off.
  std::vector<std::unique_ptr<LastSolutionRungSolver>> LastSolution(n_pf);
  std::vector<std::unique_ptr<Action<LatticeGaugeField>>> RatioPF;
  // Strict parse of every rung list (the HASEN_GRID_* solver routes, HASEN_STRANGE_RUNGS,
  // FORCES_SKIP_RUNGS): comma-separated ratio-rung indices 0 <= k < n_pf, the tail is not a
  // rung; a token that is not an index, or is out of range, stops the run (a typo must not
  // silently become rung 0, as atoi would make it). Unset or empty = the empty set.
  auto parse_grid_rung_list = [n_pf](const char *name) {
    std::set<int> out;
    const char *v = std::getenv(name);
    if (!v || !*v) return out;
    std::stringstream ss(v);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
      if (tok.empty()) continue;
      char *end = nullptr;
      const long k = std::strtol(tok.c_str(), &end, 10);
      if (end == tok.c_str() || *end != '\0') {
        std::cerr << name << "=" << v << ": '" << tok << "' is not a rung index.\n";
        exit(1);
      }
      if (k < 0 || k >= n_pf) {  // only ratio rungs; the tail is not routable
        std::cerr << name << "=" << v << ": rung " << k << " is not a ratio rung (need 0 <= k < "
                  << n_pf << ", the ladder's " << n_pf << " ratio rungs).\n";
        exit(1);
      }
      out.insert((int)k);
    }
    if (out.empty()) {
      std::cerr << name << "=" << v << " lists no rung.\n";
      exit(1);
    }
    return out;
  };
  // -- Grid-MG coarsest level per solve: HASEN_GRID_MG_DENSE_RUNGS, _DENSE_HEATBATH_RUNGS --
  // The Grid-MG solve chains (src/grid_mg/grid_mg_levels.h) end on the exact dense
  // coarsest-level solve (DenseCoarseMatrix) or on one GCR pass (GRID_MG_COARSE2_*). Default:
  // dense for the deriv/action solves of rungs 0,1 and the heatbath of rung 0 (the two lightest
  // masses), on those of them that use the multigrid at all; GCR
  // for every other Grid-MG solve. The dense level gives fewer iterations at the donor's mass
  // and next to it, more further away; tolerances are the same either way.
  // HASEN_GRID_MG_DENSE_RUNGS=<csv> / HASEN_GRID_MG_DENSE_HEATBATH_RUNGS=
  // <csv> replace the default (each a subset of HASEN_GRID_MG_RUNGS / HASEN_GRID_MG_HEATBATH_RUNGS;
  // rung k's heatbath solves at ladder[k+1]); set EMPTY = GCR for all of those solves.
  const std::set<int> grid_mg_listed_rungs = parse_grid_rung_list("HASEN_GRID_MG_RUNGS");
  const std::set<int> grid_mg_listed_hb_rungs =
      parse_grid_rung_list("HASEN_GRID_MG_HEATBATH_RUNGS");
  auto dense_rung_list = [&](const char *name, const std::set<int> &dflt,
                             const std::set<int> &listed, const char *listed_name) {
    std::set<int> out;
    if (!std::getenv(name)) {  // unset: the default, on the rungs that use the multigrid
      for (int k : dflt)
        if (listed.count(k)) out.insert(k);
      return out;
    }
    out = parse_grid_rung_list(name);  // set empty = the empty set
    for (int k : out)
      if (!listed.count(k)) {
        std::cerr << name << ": rung " << k << " is not in " << listed_name << ".\n";
        exit(1);
      }
    return out;
  };
  std::set<int> grid_mg_dense_rungs = dense_rung_list(
      "HASEN_GRID_MG_DENSE_RUNGS", {0, 1}, grid_mg_listed_rungs, "HASEN_GRID_MG_RUNGS");
  const std::set<int> grid_mg_dense_hb_rungs =
      dense_rung_list("HASEN_GRID_MG_DENSE_HEATBATH_RUNGS", {0}, grid_mg_listed_hb_rungs,
                      "HASEN_GRID_MG_HEATBATH_RUNGS");
  // HASEN_GRID_MG_STRONG_RUNGS=<csv>, a subset of HASEN_GRID_MG_RUNGS (unset or empty = none):
  // the deriv/action solves of these rungs end on a second, stronger GCR coarsest level
  // (GRID_MG_COARSE2_STRONG_*). For the lightest rung where the dense level does not fit: it
  // saves outer iterations at the hierarchy's own mass and costs them away from it. A listed
  // rung leaves the dense default; in an explicit HASEN_GRID_MG_DENSE_RUNGS it is an error.
  const std::set<int> grid_mg_strong_rungs = dense_rung_list(
      "HASEN_GRID_MG_STRONG_RUNGS", {}, grid_mg_listed_rungs, "HASEN_GRID_MG_RUNGS");
  for (int k : grid_mg_strong_rungs)
    if (grid_mg_dense_rungs.erase(k) && std::getenv("HASEN_GRID_MG_DENSE_RUNGS")) {
      std::cerr << "HASEN_GRID_MG_STRONG_RUNGS: rung " << k
                << " is also in HASEN_GRID_MG_DENSE_RUNGS; a rung has one coarsest level.\n";
      exit(1);
    }
  // HASEN_GRID_MG_COARSE2_EO_RUNGS=<csv>, a subset of HASEN_GRID_MG_RUNGS (unset or empty =
  // none): the deriv/action solves of these rungs run the GCR coarsest level on its even-odd
  // Schur complement. For the rungs at and next to the hierarchy's own mass, like the stronger
  // level: a more accurate coarsest solve costs iterations at heavier masses. A listed rung
  // leaves the dense default; in another explicit list it is an error.
  const std::set<int> grid_mg_eo_rungs = dense_rung_list(
      "HASEN_GRID_MG_COARSE2_EO_RUNGS", {}, grid_mg_listed_rungs, "HASEN_GRID_MG_RUNGS");
  for (int k : grid_mg_eo_rungs)
    if ((grid_mg_dense_rungs.erase(k) && std::getenv("HASEN_GRID_MG_DENSE_RUNGS")) ||
        grid_mg_strong_rungs.count(k)) {
      std::cerr << "HASEN_GRID_MG_COARSE2_EO_RUNGS: rung " << k
                << " is also in HASEN_GRID_MG_DENSE_RUNGS or HASEN_GRID_MG_STRONG_RUNGS; a rung "
                   "has one coarsest level.\n";
      exit(1);
    }
  auto grid_mg_bottom = [&](int k) {  // of rung k's deriv/action solves
    return grid_mg_eo_rungs.count(k)       ? GridMGHierarchy::Bottom::GCREvenOdd
           : grid_mg_dense_rungs.count(k)  ? GridMGHierarchy::Bottom::Dense
           : grid_mg_strong_rungs.count(k) ? GridMGHierarchy::Bottom::GCRStrong
                                           : GridMGHierarchy::Bottom::GCR;
  };
  auto grid_mg_hb_bottom = [&](int k) {  // of its heatbath solve
    return grid_mg_dense_hb_rungs.count(k) ? GridMGHierarchy::Bottom::Dense
                                           : GridMGHierarchy::Bottom::GCR;
  };
  // HASEN_GRID_MG_SMOOTHER_FULL_RUNGS=<csv>, a subset of HASEN_GRID_MG_RUNGS (unset or empty =
  // none): in the deriv/action solves of these rungs every fine smoother step is orthogonal to
  // all the ones before it (GridMGSchurSolver::FullSmootherWindow). For the rungs between the
  // hierarchy's own mass and masses far from it. Their heatbaths, at the next mass, keep the
  // hierarchy's setting.
  const std::set<int> grid_mg_full_smoother_rungs = dense_rung_list(
      "HASEN_GRID_MG_SMOOTHER_FULL_RUNGS", {}, grid_mg_listed_rungs, "HASEN_GRID_MG_RUNGS");
  // HASEN_GRID_MG_SMOOTHER_FULL_GROWTH: as the gauge field moves away from the setup, these rungs'
  // iterations rise faster than with the short window. Each rung goes back to the short one after
  // a solve above this times its first iteration count since the last setup action, until the
  // next action. 0 = never. Read only when rungs are listed.
  RealD grid_mg_full_smoother_growth = 1.1;
  if (const char *g = std::getenv("HASEN_GRID_MG_SMOOTHER_FULL_GROWTH");
      g && *g && !grid_mg_full_smoother_rungs.empty()) {
    char *end = nullptr;
    grid_mg_full_smoother_growth = std::strtod(g, &end);
    if (end == g || *end != '\0' ||
        !(grid_mg_full_smoother_growth == 0.0 ||
          (grid_mg_full_smoother_growth >= 1.0 && grid_mg_full_smoother_growth <= 1.0e6))) {
      std::cerr << "HASEN_GRID_MG_SMOOTHER_FULL_GROWTH=" << g
                << ": must be 0 (never) or a number >= 1.\n";
      exit(1);
    }
  }
  // -- HASEN_GRID_MG_RUNGS: Grid multigrid rung solver ---------------------------
  // HASEN_GRID_MG_RUNGS=<csv> -- these rungs' DerivativeSolver AND ActionSolver (both solve
  //   Mpc(DenOp) at ladder[k]; one GridMGSchurSolver per rung fills both slots, at cg_tol_drv)
  //   run a fresh fp64 flexible GCR on the action's own operator,
  //   preconditioned by ONE fp32 three-level multigrid on Grid's multigrid classes (a
  //   4-step fine post-smoother by default, src/grid_mg/, tunables GRID_MG_*
  //   in grid_mg_params.h; GRID_MG_SMOOTHER_NSTEP=8 gives an 8-step one), on the dense or
  //   GCR coarsest level per solve (block above).  The hierarchy sits on LightOpsF[k0], k0 = the
  //   LOWEST listed rung (the donor), and is built lazily at the donor's first solve; every
  //   other listed rung shares it unchanged (GCR at its own mass, donor's hierarchy).  Only the
  //   donor imports the gauge into it (GridMGSchurSolver::SetGauge), which is exact because the
  //   donor's monomial is pushed -- hence refreshed, evaluated and differentiated -- before
  //   every higher-index rung's, on the same gauge field.  The heatbath stays CG_action unless
  //   HASEN_GRID_MG_HEATBATH_RUNGS routes it here too (block below).
  //   Unset or empty = nothing here runs: no hierarchy, no solver, no output.
  const char *grid_mg_env = std::getenv("HASEN_GRID_MG_RUNGS");
  const bool grid_mg_on = grid_mg_env && *grid_mg_env;
  std::set<int> grid_mg_rungs;       // routed to Grid-MG (after FORCES_ONLY de-routing)
  std::set<int> grid_mg_fo_skipped;  // listed, but dropped by a FORCES_ONLY skip
  int grid_mg_donor = -1;
  if (grid_mg_on) {
    grid_mg_rungs = grid_mg_listed_rungs;  // strict parse above (parse_grid_rung_list)
    // FORCES_ONLY: a skipped rung never solves, so it must not be the donor (the hierarchy
    // imports its gauge only through the donor): drop skipped rungs, and the lowest SURVIVING
    // listed rung becomes the donor.
    if (forces_only) {
      std::set<int> fo_skip = parse_grid_rung_list("FORCES_SKIP_RUNGS");
      if (HasenHMC::detail::env_switch("FORCES_SKIP_LIGHT"))
        for (int k = 0; k < n_pf; ++k) fo_skip.insert(k);
      for (int k : fo_skip)
        if (grid_mg_rungs.erase(k)) grid_mg_fo_skipped.insert(k);
      if (!grid_mg_fo_skipped.empty()) {
        std::cout << GridLogMessage << "[FORCES_ONLY] Grid-MG: de-routed skipped rungs:";
        for (int k : grid_mg_fo_skipped) std::cout << " " << k;
        std::cout << " (donor = lowest surviving listed rung)" << std::endl;
      }
    }
    if (!grid_mg_rungs.empty()) {
      const int k0 = *grid_mg_rungs.begin();
      grid_mg_donor = k0;
      // The solve chains: one per coarsest level that some Grid-MG solve asks for (heatbaths
      // counted on the rungs that survive FORCES_ONLY).
      GridMGHierarchy::ChainOptions grid_mg_chains;
      {
        std::set<GridMGHierarchy::Bottom> used;
        for (int k : grid_mg_rungs) used.insert(grid_mg_bottom(k));
        for (int k : grid_mg_listed_hb_rungs)
          if (grid_mg_rungs.count(k)) used.insert(grid_mg_hb_bottom(k));
        grid_mg_chains.dense = used.count(GridMGHierarchy::Bottom::Dense) > 0;
        grid_mg_chains.gcr = used.count(GridMGHierarchy::Bottom::GCR) > 0;
        grid_mg_chains.gcr_strong = used.count(GridMGHierarchy::Bottom::GCRStrong) > 0;
        grid_mg_chains.gcr_eo = used.count(GridMGHierarchy::Bottom::GCREvenOdd) > 0;
        grid_mg_chains.rbGridD = &RBGrid_;  // the fp64 grid of LightOps, the action operators
      }
      GridMGH = std::make_unique<GridMGHierarchy>(*LightOpsF[k0], &GridF, &RBGridF, Odd,
                                                  GridMGParams::from_env(),
                                                  "PF" + std::to_string(k0) + " hierarchy",
                                                  grid_mg_chains);
      for (int k : grid_mg_rungs) {
        GridMGRungSolver[k] = std::make_unique<GridMGSchurSolver>(
            *GridMGH, cg_tol_drv, Odd, "PF" + std::to_string(k), k == k0, grid_mg_bottom(k));
        if (grid_mg_full_smoother_rungs.count(k))
          GridMGRungSolver[k]->FullSmootherWindow(grid_mg_full_smoother_growth);
        // GRID_MG_OUTER_FP32: the fp32 operator at the mass this rung's deriv and S solve at.
        if (GridMGH->Params().outer_fp32) GridMGRungSolver[k]->OuterCyclesInFP32(*LightOpsF[k]);
      }
      std::cout << GridLogMessage << "[Ladder] Grid-MG hierarchy: donor rung " << k0
                << " mass=" << ladder[k0] << " cb=Odd fp32, outer fp64 FGCR tol=" << cg_tol_drv
                << " | " << GridMGH->Params().Summary() << std::endl;
      std::cout << GridLogMessage << "[Ladder] Grid-MG backend: Grid multigrid classes"
                << ", outer fp64 MrhsPGCR; dense coarsest level on rungs {";
      for (int k : grid_mg_dense_rungs) std::cout << " " << k;
      std::cout << " }" << (std::getenv("HASEN_GRID_MG_DENSE_RUNGS") ? "" : " (default)")
                << " heatbaths {";
      for (int k : grid_mg_dense_hb_rungs) std::cout << " " << k;
      std::cout << " }" << (std::getenv("HASEN_GRID_MG_DENSE_HEATBATH_RUNGS") ? "" : " (default)")
                << ", GCR coarsest level elsewhere" << std::endl;
      if (!grid_mg_full_smoother_rungs.empty()) {
        std::cout << GridLogMessage << "[Ladder] Grid-MG fine smoother: "
                  << GridMGH->Params().smoother_nstep
                  << " steps, each orthogonal to all before it, on rungs {";
        for (int k : grid_mg_full_smoother_rungs) std::cout << " " << k;
        std::cout << " }";
        if (grid_mg_full_smoother_growth > 0.0)
          std::cout << " until a solve takes more than " << grid_mg_full_smoother_growth
                    << " x the iterations of the first one after a setup action";
        std::cout << std::endl;
      }
      if (!grid_mg_strong_rungs.empty()) {
        std::cout << GridLogMessage << "[Ladder] Grid-MG stronger GCR coarsest level ("
                  << GridMGH->Params().StrongBottomString() << ") on rungs {";
        for (int k : grid_mg_strong_rungs) std::cout << " " << k;
        std::cout << " }" << std::endl;
      }
      if (GridMGH->Params().outer_fp32)
        std::cout << GridLogMessage << "[Ladder] Grid-MG outer solves (GRID_MG_OUTER_FP32=1): GCR "
                     "cycles in fp32 on each solve's own fp32 operator, rewritten from the fp64 one "
                     "per call; fp64 residual at every restart" << std::endl;
      if (GridMGH->Params().coarse_eo || !grid_mg_eo_rungs.empty()) {
        std::cout << GridLogMessage << "[Ladder] Grid-MG even-odd coarse solves: level 1 "
                  << (GridMGH->Params().coarse_eo ? "on every solve" : "off")
                  << ", coarsest level on rungs {";
        for (int k : grid_mg_eo_rungs) std::cout << " " << k;
        std::cout << " }" << std::endl;
      }
    } else {
      std::cout << GridLogMessage << "[Ladder] Grid-MG: every listed rung is skipped by "
                                     "FORCES_ONLY; no hierarchy built" << std::endl;
    }
  }
  // -- Grid-MG heatbath + mixed-precision CG rung solvers ----------------------
  // HASEN_GRID_MG_HEATBATH_RUNGS=<csv> -- these rungs' HeatbathSolver (refresh() solves
  //   (Vpc^dag Vpc)^-1 with Vpc = Schur(NumOp), mass ladder[k+1], on *LightOps[k+1]) is a
  //   GridMGSchurSolver on the SAME hierarchy (GCR at ladder[k+1], donor's preconditioner),
  //   tol cg_tol_act (CG_action's), non-donor.  Every listed rung must be in
  //   HASEN_GRID_MG_RUNGS.
  //   Refresh order (ratio_action_rung_solver.h): the wrapper's refresh() calls
  //   solver_.SetGauge(U) (the rung's deriv/S solver), then the heatbath solver's SetGauge(U)
  //   (via its dynamic_cast), then Base::refresh, whose ImportGauge(NumOp/DenOp) precedes its
  //   single solve, the heatbath's.  So on the DONOR rung the donor's import of U always comes
  //   first.  On a SHARING rung it comes first only if the donor's monomial was refreshed
  //   earlier in the same sweep: true when both sit on one integrator level (the rungs are
  //   pushed in index order and Integrator::refresh walks levels, then actions, in order) and
  //   in FORCES_ONLY (PF0, PF1, ... in order); FALSE when HASEN_STRANGE_RUNGS puts the donor on
  //   the strange level and the sharer on light (light refreshes first: stale preconditioner,
  //   and at the first trajectory no gauge at all, Build() asserts).  So the heatbath solvers
  //   do not rely on order: ImportIfHierarchyStale() makes their SetGauge import U into the
  //   hierarchy unless its current generation already carries U (GridMGHierarchy::
  //   SetGaugeIfNew: a fingerprint of U and of the fp32 links, tagged by generation).  In the
  //   same-level case that is two reductions and no import.
  // HASEN_GRID_MIXED_CG_RUNGS=<csv> -- these rungs' DerivativeSolver AND ActionSolver are one
  //   MixedPrecCGRungSolver (fp32 inner CG on *LightOpsF[k], fp64 defect correction on
  //   *LightOps[k], max_inner cg_max, max_outer 50 = the tail's CG_light_md).  ONE object fills
  //   both slots (TwoFlavourSchurCloverRatioActionRungSolver), so S is solved at cg_tol_drv,
  //   not cg_tol_act: the Grid-MG route's convention.  No rung may also be in
  //   HASEN_GRID_MG_RUNGS.
  // HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=<csv> -- these rungs' HeatbathSolver is a
  //   MixedPrecCGRungSolver on (*LightOps[k+1], *LightOpsF[k+1]) at cg_tol_act.  No rung may
  //   also be in HASEN_GRID_MG_HEATBATH_RUNGS.  Any deriv route may pair with it: Grid-MG,
  //   mixed CG, or plain CG (then TwoFlavourSchurCloverRatioActionHeatbathRung keeps CG_deriv /
  //   CG_action for deriv / S and only syncs the heatbath's fp32 gauge in refresh).
  //   The fp32 operators are shared (LightOpsF[k+1] also serves rung k+1's deriv solver, the
  //   tail's MP deriv for the last rung, the hierarchy for the donor); MixedPrecCGRungSolver
  //   keys its skip-redundant-import test to the operator, see mixed_cg_rung_solver.h.
  // All three: strict parse (as HASEN_GRID_MG_RUNGS), ratio rungs only; unset or empty =
  // nothing here runs and nothing is printed.
  // (parse_grid_rung_list is defined above the Grid-MG block.)
  std::set<int> grid_mg_hb_rungs = parse_grid_rung_list("HASEN_GRID_MG_HEATBATH_RUNGS");
  const std::set<int> grid_mixed_rungs = parse_grid_rung_list("HASEN_GRID_MIXED_CG_RUNGS");
  const std::set<int> grid_mixed_hb_rungs =
      parse_grid_rung_list("HASEN_GRID_MIXED_CG_HEATBATH_RUNGS");
  const bool grid_rung_solvers_on =
      !grid_mg_hb_rungs.empty() || !grid_mixed_rungs.empty() || !grid_mixed_hb_rungs.empty();
  if (grid_rung_solvers_on) {
    // Validation against the LISTED Grid-MG rungs (before any FORCES_ONLY de-routing).
    std::set<int> grid_mg_listed = grid_mg_rungs;
    grid_mg_listed.insert(grid_mg_fo_skipped.begin(), grid_mg_fo_skipped.end());
    for (int k : grid_mg_hb_rungs)
      if (!grid_mg_listed.count(k)) {
        std::cerr << "HASEN_GRID_MG_HEATBATH_RUNGS=" << std::getenv("HASEN_GRID_MG_HEATBATH_RUNGS")
                  << ": rung " << k << " is not in HASEN_GRID_MG_RUNGS="
                  << (grid_mg_on ? grid_mg_env : "(unset)")
                  << ". The Grid-MG heatbath runs on the hierarchy of the Grid-MG rungs; list "
                     "the rung there too, or use HASEN_GRID_MIXED_CG_HEATBATH_RUNGS.\n";
        exit(1);
      }
    for (int k : grid_mixed_rungs)
      if (grid_mg_listed.count(k)) {
        std::cerr << "HASEN_GRID_MIXED_CG_RUNGS=" << std::getenv("HASEN_GRID_MIXED_CG_RUNGS")
                  << ": rung " << k << " is also in HASEN_GRID_MG_RUNGS=" << grid_mg_env
                  << ": its deriv/action solves have ONE route. Unset one of them.\n";
        exit(1);
      }
    for (int k : grid_mixed_hb_rungs)
      if (grid_mg_hb_rungs.count(k)) {
        std::cerr << "HASEN_GRID_MIXED_CG_HEATBATH_RUNGS="
                  << std::getenv("HASEN_GRID_MIXED_CG_HEATBATH_RUNGS") << ": rung " << k
                  << " is also in HASEN_GRID_MG_HEATBATH_RUNGS="
                  << std::getenv("HASEN_GRID_MG_HEATBATH_RUNGS")
                  << ": its heatbath has ONE route. Unset one of them.\n";
        exit(1);
      }
    // FORCES_ONLY: a Grid-MG heatbath needs its rung's Grid-MG route (and the hierarchy); a
    // rung the skip de-routed above never refreshes, so drop it here as well.
    std::set<int> grid_mg_hb_fo_skipped;
    for (int k : grid_mg_fo_skipped)
      if (grid_mg_hb_rungs.erase(k)) grid_mg_hb_fo_skipped.insert(k);
    if (!grid_mg_hb_fo_skipped.empty()) {
      std::cout << GridLogMessage << "[FORCES_ONLY] Grid-MG heatbath: de-routed skipped rungs:";
      for (int k : grid_mg_hb_fo_skipped) std::cout << " " << k;
      std::cout << std::endl;
    }
    for (int k : grid_mg_hb_rungs) {
      GRID_ASSERT(GridMGH && grid_mg_rungs.count(k));
      GridMGHeatbathSolver[k] = std::make_unique<GridMGSchurSolver>(
          *GridMGH, cg_tol_act, Odd, "PF" + std::to_string(k) + " heatbath", /*donor=*/false,
          grid_mg_hb_bottom(k));
      GridMGHeatbathSolver[k]->ImportIfHierarchyStale();
      // The heatbath solves on NumOp, at the next mass.
      if (GridMGH->Params().outer_fp32)
        GridMGHeatbathSolver[k]->OuterCyclesInFP32(*LightOpsF[k + 1]);
    }
    // grid_reliable_cg_delta: 0 = MPCG, > 0 = reliable-update CG (HASEN_GRID_RELIABLE_CG).
    for (int k : grid_mixed_rungs)
      GridMixedRungSolver[k] = std::make_unique<MixedPrecCGRungSolver>(
          *LightOps[k], *LightOpsF[k], &RBGridF, cg_tol_drv, cg_max, 50,
          "PF" + std::to_string(k) + " deriv/S", grid_reliable_cg_delta);
    for (int k : grid_mixed_hb_rungs)
      GridMixedHeatbathSolver[k] = std::make_unique<MixedPrecCGRungSolver>(
          *LightOps[k + 1], *LightOpsF[k + 1], &RBGridF, cg_tol_act, cg_max, 50,
          "PF" + std::to_string(k) + " heatbath", grid_reliable_cg_delta);
  }
  // HASEN_GRID_REUSE_SOLUTION=1: a rung with one solver for deriv and S does not repeat a solve
  // it has just done (last_solution_rung_solver.h). Unset, empty or 0 = off.
  const bool reuse_solution = HasenHMC::detail::env_switch("HASEN_GRID_REUSE_SOLUTION");
  if (reuse_solution)
    std::cout << GridLogMessage << "[Ladder] HASEN_GRID_REUSE_SOLUTION=1: rungs with one solver "
                 "for deriv and S keep their last solution and reuse it for a repeated solve"
              << std::endl;
  for (int k = 0; k < n_pf; ++k) {
    // Rung solver routes (HASEN_GRID_MG_*, HASEN_GRID_MIXED_CG_*): all null when unset.
    RungSolverBase *ds_rung =
        GridMGRungSolver[k] ? static_cast<RungSolverBase *>(GridMGRungSolver[k].get())
                            : static_cast<RungSolverBase *>(GridMixedRungSolver[k].get());
    RungSolverBase *hb_rung =
        GridMGHeatbathSolver[k]
            ? static_cast<RungSolverBase *>(GridMGHeatbathSolver[k].get())
            : static_cast<RungSolverBase *>(GridMixedHeatbathSolver[k].get());
    OperatorFunction<LatticeFermion> &hb_solver =
        hb_rung ? static_cast<OperatorFunction<LatticeFermion> &>(*hb_rung)
                : static_cast<OperatorFunction<LatticeFermion> &>(CG_action);
    if (ds_rung && reuse_solution) {
      LastSolution[k] =
          std::make_unique<LastSolutionRungSolver>(*ds_rung, "PF" + std::to_string(k));
      ds_rung = LastSolution[k].get();
    }
    if (ds_rung) {
      // HASEN_GRID_MG_RUNGS / HASEN_GRID_MIXED_CG_RUNGS: one rung solver for deriv + S
      // (Mpc(DenOp)); heatbath = the Grid heatbath rung solver if listed, else plain CG_action.
      RatioPF.emplace_back(
          std::make_unique<TwoFlavourSchurCloverRatioActionRungSolver<WilsonImplR, WCF>>(
              *LightOps[k+1],  // NumOp = heavier mass
              *LightOps[k],    // DenOp = lighter mass
              *ds_rung, hb_solver));
    } else if (hb_rung) {
      // Plain CG deriv / S (CG_deriv / CG_action, as the default), Grid heatbath rung solver.
      RatioPF.emplace_back(
          std::make_unique<TwoFlavourSchurCloverRatioActionHeatbathRung<WilsonImplR, WCF>>(
              *LightOps[k+1],  // NumOp = heavier mass
              *LightOps[k],    // DenOp = lighter mass
              CG_deriv, CG_action, *hb_rung));
    } else {
      RatioPF.emplace_back(
          std::make_unique<TwoFlavourSchurCloverRatioAction<WilsonImplR, WCF>>(
              *LightOps[k+1],  // NumOp = heavier mass
              *LightOps[k],    // DenOp = lighter mass
              CG_deriv, CG_action));
    }
    if (grid_mg_on || grid_rung_solvers_on) {
      std::ostringstream ds, hb;
      ds.precision(std::cout.precision());
      hb.precision(std::cout.precision());
      if (GridMixedRungSolver[k] && grid_reliable_cg_delta > 0.0)
        ds << "Grid reliable-update CG (one fp32 CG, fp64 reliable updates Delta="
           << grid_reliable_cg_delta << ", fp64 clean-up; ONE solver for deriv AND S at "
              "cg_tol_drv=" << cg_tol_drv << ", as the Grid-MG route)";
      else if (GridMixedRungSolver[k])
        ds << "Grid mixed-precision CG (fp32 inner CG, fp64 defect correction; ONE solver "
              "for deriv AND S at cg_tol_drv=" << cg_tol_drv << ", as the Grid-MG route)";
      else if (!GridMGRungSolver[k])
        ds << (grid_mg_fo_skipped.count(k) ? "Grid-CG (Grid-MG de-routed: FORCES_ONLY skip)"
                                           : "Grid-CG");
      else if (k == grid_mg_donor)
        ds << "Grid-MG donor (builds the fp32 hierarchy at this mass)";
      else
        ds << "Grid-MG shared (GCR at own mass, rung " << grid_mg_donor << "'s hierarchy)";
      if (GridMGRungSolver[k])
        ds << " ["
           << (grid_mg_dense_rungs.count(k)    ? "dense"
               : grid_mg_strong_rungs.count(k) ? "stronger GCR"
               : grid_mg_eo_rungs.count(k)     ? "even-odd GCR"
                                               : "GCR")
           << " coarsest level]";
      if (GridMGHeatbathSolver[k])
        hb << "Grid-MG shared (GCR at mass " << ladder[k+1] << ", rung " << grid_mg_donor
           << "'s hierarchy, tol " << cg_tol_act
           << ", imports the gauge if the hierarchy lacks it) ["
           << (grid_mg_dense_hb_rungs.count(k) ? "dense" : "GCR") << " coarsest level]";
      else if (GridMixedHeatbathSolver[k] && grid_reliable_cg_delta > 0.0)
        hb << "Grid reliable-update CG (one fp32 CG, Delta=" << grid_reliable_cg_delta
           << ", mass " << ladder[k+1] << ", tol " << cg_tol_act << ")";
      else if (GridMixedHeatbathSolver[k])
        hb << "Grid mixed-precision CG (fp32 inner CG, mass " << ladder[k+1] << ", tol "
           << cg_tol_act << ")";
      else
        hb << "Grid CG";
      std::cout << GridLogMessage << "[Ladder] rung " << k
                << " DerivativeSolver/ActionSolver = " << ds.str()
                << ", HeatbathSolver = " << hb.str() << ", mass=" << ladder[k] << std::endl;
    }
    RatioPF.back()->is_smeared = true;
  }
  std::cout << GridLogMessage << "Built " << n_pf << " Schur ratio PF levels." << std::endl;

  // Schur tail: det(Schur(ladder.back()))^2 as a single EO-Schur monomial, capping the chain.
  // Its deriv solve is CG_light_md: by default Grid's restarted mixed-precision CG
  // (MixedPrecisionConjugateGradient: fp32 inner CG, fp64 outer correction); with
  // HASEN_GRID_RELIABLE_CG=1 (grid_reliable_cg_delta > 0) one reliable-update CG.
  // S uses CG_action; the heatbath has no solve.
  int itail = n_ops - 1;
  SchurDifferentiableOperator<WilsonImplR> LightTailSchurD(*LightOps[itail]);
  SchurDifferentiableOperator<WilsonImplF> LightTailSchurF(*LightOpsF[itail]);
  MixedPrecCGWrapper<LatticeFermion, LatticeFermionF,
                     SchurDifferentiableOperator<WilsonImplR>,
                     SchurDifferentiableOperator<WilsonImplF>>
      CG_light_md(cg_tol_drv, cg_max, 50, &RBGridF, LightTailSchurD, LightTailSchurF,
                  grid_reliable_cg_delta, "tail deriv");
  auto TailGrid = std::make_unique<
      TwoFlavourSchurCloverActionMP<WilsonImplR, WilsonImplF, WCF, WCF_f>>(
      *LightOps[itail], *LightOpsF[itail], CG_light_md, CG_action);
  TailGrid->is_smeared = true;
  Action<LatticeGaugeField> *LightTailSchur = TailGrid.get();

  // Strange EO log-det, the partner of the strange pseudofermion's Schur complement: with the
  // pseudofermion on the ODD checkerboard (the default MP action, det S_oo = det M / det M_ee) it
  // is -ln|det(M_ee)|; with the pseudofermion on the EVEN checkerboard (STRANGE_EVEN,
  // det S_ee = det M / det M_oo) it is -ln|det(M_oo)|. With clover
  // det M_ee != det M_oo, so this pairing is physics, not convention: an even pseudofermion
  // paired with the even log-det samples |det M| det M_ee / det M_oo instead of |det M|.
  // The block follows the pseudofermion automatically. HASEN_GRID_STRANGE_LOGDET_ODD=1|0 forces
  // it (0 with an even pseudofermion gives that mis-paired action, for comparison runs
  // only, and says so loudly). Both are strict switches (params.h env_switch): STRANGE_EVEN
  // unset, empty or 0 = the odd pseudofermion; HASEN_GRID_STRANGE_LOGDET_ODD unset or empty =
  // follow the pseudofermion; any value other than 0 or 1 stops the run.
  const bool strange_even_pf = HasenHMC::detail::env_switch("STRANGE_EVEN");
  const bool strange_logdet_odd = [strange_even_pf] {
    const char *e = std::getenv("HASEN_GRID_STRANGE_LOGDET_ODD");
    if (!e || !*e) return strange_even_pf;
    return HasenHMC::detail::env_switch("HASEN_GRID_STRANGE_LOGDET_ODD");
  }();
  QCDLogDetCompactCloverEOAction<WilsonImplR> StrangeLogDet(StrangeOp, 1,
                                                            strange_logdet_odd ? Odd : Even);
  std::cout << GridLogMessage << "[StrangeLogDet] block = " << (strange_logdet_odd ? "M_oo" : "M_ee")
            << " (strange pseudofermion on " << (strange_even_pf ? "EVEN" : "ODD")
            << " sites" << (strange_logdet_odd == strange_even_pf ? ", correctly paired)" : ")")
            << std::endl;
  if (strange_logdet_odd != strange_even_pf)
    std::cout << GridLogMessage
              << "[StrangeLogDet] WARNING: HASEN_GRID_STRANGE_LOGDET_ODD overrides the pairing:"
              << " this run samples |det M| times det M_ee / det M_oo (or its inverse) at the"
              << " strange mass, NOT the target ensemble. Comparison runs only." << std::endl;
  StrangeLogDet.is_smeared = true;
  Action<LatticeGaugeField> *StrangeLogDetPtr = &StrangeLogDet;

  // Strange RHMC: rational approximations on [RAT_LO, RAT_HI] (default [1e-4, 100]) of degree
  // RAT_DEGREE (default 20).  The interval must cover the spectrum of the smeared-link
  // operator the action uses: a lower bound above its lambda_min leaves the action and force
  // approximations wrong on the lowest modes.  RAT_BOUNDS_CHECK_FREQ checks the bounds at run
  // time; the launchers set them for their ensemble.
  const RealD rat_lo = HasenHMC::detail::env_real("RAT_LO", 1e-4);
  const RealD rat_hi = HasenHMC::detail::env_real("RAT_HI", 100.0);
  int rat_degree = 20;
  if (const char *rd = std::getenv("RAT_DEGREE"); rd && *rd) rat_degree = std::atoi(rd);
  std::cout << GridLogMessage << "Strange rational: lo=" << rat_lo << " hi=" << rat_hi
            << " degree=" << rat_degree << std::endl;
  // Force (MD) approximation and run-time bounds check
  // (OneFlavourSchurCloverRationalAction.h, OneFlavourSchurRationalExtras). All unset: the force
  // uses x^(-1/2) at RAT_DEGREE and TUNE_CG_TOL_STRANGE, and nothing is checked.
  //   RAT_DEGREE_MD           degree of the force x^(-1/2) (default RAT_DEGREE); x^(+-1/4) for
  //                           S and the heatbath keep RAT_DEGREE
  //   TUNE_CG_TOL_STRANGE_MD  force multishift tolerance (default TUNE_CG_TOL_STRANGE); S and
  //                           the heatbath keep TUNE_CG_TOL_STRANGE
  //   RAT_BOUNDS_CHECK_FREQ   0 = off (default); n = check at refreshes 1, 1+n, 1+2n, ...
  //   RAT_BOUNDS_CHECK_TOL    margin on |1 - Q r(Q)^p| on the refresh noise above p x the
  //                           approximation's own Remez error (default 1e-6)
  //   RAT_BOUNDS_CHECK_ABORT  0 = WARNING line and continue (default), 1 = abort
  //   HASEN_GRID_STRANGE_SINGLE_SHIFTS  force multishift of the mixed-precision action: 0
  //                           (default) ConjugateGradientMultiShiftMixedPrec, 1
  //                           ConjugateGradientMultiShiftSingleShifts (shift fields in single
  //                           precision too). Both return every shift at a double-precision true
  //                           residual at or below the force tolerance.
  // Three switches of that solver, default 1 (unset or empty); 0 = the Lattice calls or the
  // extra operator application each one replaces, for comparison. Same solutions either way.
  //   HASEN_GRID_MSHIFT_FUSE_INNER    the two inner products of an iteration and the shift of
  //                           the matrix result in one pass
  //   HASEN_GRID_MSHIFT_FUSE_UPDATES  the updates of all shifts and of the residual in one kernel
  //   HASEN_GRID_MSHIFT_REFINE_LEAN   the refinement CGs do not end with a single-precision
  //                           true residual (the double-precision one is computed next)
  // The OneFlavourRationalParams slots mdtolerance (1e-6), BoundsCheckFreq (100) and
  // BoundsCheckTol (1e-4) below are not read by these actions.
  const int rat_degree_md = HasenHMC::detail::env_int("RAT_DEGREE_MD", rat_degree);
  const RealD cg_tol_strange_md =
      HasenHMC::detail::env_real("TUNE_CG_TOL_STRANGE_MD", cg_tol_strange);
  const int rat_bc_freq = HasenHMC::detail::env_int("RAT_BOUNDS_CHECK_FREQ", 0);
  const RealD rat_bc_tol = HasenHMC::detail::env_real("RAT_BOUNDS_CHECK_TOL", 1e-6);
  const bool rat_bc_abort = HasenHMC::detail::env_switch("RAT_BOUNDS_CHECK_ABORT");
  const bool rat_md_single_shifts = HasenHMC::detail::env_switch("HASEN_GRID_STRANGE_SINGLE_SHIFTS");
  const bool rat_md_fuse_inner = HasenDefaultOnSwitch("HASEN_GRID_MSHIFT_FUSE_INNER");
  const bool rat_md_fuse_updates = HasenDefaultOnSwitch("HASEN_GRID_MSHIFT_FUSE_UPDATES");
  const bool rat_md_refine_lean = HasenDefaultOnSwitch("HASEN_GRID_MSHIFT_REFINE_LEAN");
  if (rat_degree_md < 1 || rat_bc_freq < 0 || !(cg_tol_strange_md > 0.0) || !(rat_bc_tol > 0.0)) {
    std::cerr << "RAT_DEGREE_MD=" << rat_degree_md << " RAT_BOUNDS_CHECK_FREQ=" << rat_bc_freq
              << " TUNE_CG_TOL_STRANGE_MD=" << cg_tol_strange_md << " RAT_BOUNDS_CHECK_TOL="
              << rat_bc_tol << ": need degree >= 1, freq >= 0, tolerances > 0.\n";
    exit(1);
  }
  std::cout << GridLogMessage << "Strange rational: degree_action=" << rat_degree
            << " degree_md=" << rat_degree_md << " tol_action=" << cg_tol_strange
            << " tol_md=" << cg_tol_strange_md << " bounds_check_freq=" << rat_bc_freq
            << " bounds_check_tol=" << rat_bc_tol << " bounds_check_abort=" << rat_bc_abort
            << " md_single_shifts=" << rat_md_single_shifts << " fuse_inner=" << rat_md_fuse_inner
            << " fuse_updates=" << rat_md_fuse_updates << " refine_lean=" << rat_md_refine_lean
            << std::endl;
  OneFlavourSchurRationalExtras strange_x;
  strange_x.md_degree = rat_degree_md;
  strange_x.md_tolerance = cg_tol_strange_md;
  strange_x.bounds_check_freq = rat_bc_freq;
  strange_x.bounds_check_tol = rat_bc_tol;
  strange_x.bounds_check_abort = rat_bc_abort;
  strange_x.md_single_shifts = rat_md_single_shifts;
  strange_x.md_fuse_inner_products = rat_md_fuse_inner;
  strange_x.md_fuse_shift_updates = rat_md_fuse_updates;
  strange_x.md_refine_cg_true_residual = !rat_md_refine_lean;
  OneFlavourRationalParams strange_rat(rat_lo, rat_hi, cg_max, cg_tol_strange, rat_degree, 64, 100, 1e-6, 1e-4);
  // FermOp template args must be the compact operator types (defaults are the
  // non-compact WilsonCloverFermion).  The action body is operator-generic.
  std::unique_ptr<OneFlavourSchurCloverRationalActionMP<WilsonImplR, WilsonImplF, WCF, WCF_f>>
      StrangeBase;
  // Same-parity validation holder: Grid-native EVEN-parity Schur monomial,
  // opt-in via STRANGE_EVEN=1 (default off -> stock ODD-parity behavior).
  std::unique_ptr<OneFlavourSchurCloverRationalActionEven<WilsonImplR, WCF>>
      StrangeEven;
  Action<LatticeGaugeField> *StrangePtr = nullptr;
  if (strange_even_pf) {
    // EVEN-parity Schur (same parity as the QUDA force path) so a pure-grid vs
    // grid-quda comparison is same-pseudofermion; default unset -> stock ODD.
    StrangeEven = std::make_unique<
        OneFlavourSchurCloverRationalActionEven<WilsonImplR, WCF>>(
        StrangeOp, strange_rat, strange_x);
    StrangeEven->is_smeared = true;
    StrangePtr = StrangeEven.get();
    std::cout << GridLogMessage
              << "[Strange] STRANGE_EVEN active -- Grid native EVEN-parity Schur"
              << std::endl;
  } else {
    StrangeBase = std::make_unique<
        OneFlavourSchurCloverRationalActionMP<WilsonImplR, WilsonImplF, WCF, WCF_f>>(
        StrangeOp, StrangeOpF, &RBGridF, strange_rat, 50, strange_x);
    StrangeBase->is_smeared = true;
    StrangePtr = StrangeBase.get();
  }
  Action<LatticeGaugeField> &StrangeSchurPF = *StrangePtr;

  // LW gauge action matching Chroma's LW_TREE_GAUGEACT: rect coeff
  // -beta/(20 u0^2) with u0 = the tadpole factor the ENSEMBLE was generated
  // with (embedded in each config's .lime XML), e.g. 0.84570646270714 for a 48^3x96
  // ensemble at beta 6.3 and 0.832605301399891 for a 16^3x48 one at beta 6.1.  U0 must be set
  // per ensemble: a mismatch leaves the imported config off-shell and the gauge
  // relaxation drift drives the near-critical light sector singular.  The default, 1.0, is the
  // tree-level value; the launchers set U0 explicitly.
  const RealD u0_ens = HasenHMC::detail::env_real("U0", 1.0);
  PlaqPlusRectangleAction<PeriodicGimplR> GaugeAction(beta, -beta / (20.0 * u0_ens * u0_ens));
  GaugeAction.is_smeared = false;
  std::cout << GridLogMessage << std::setprecision(15)
            << "[Action] BETA=" << beta << " U0=" << u0_ens
            << " rect_coeff=" << -beta / (20.0 * u0_ens * u0_ens)
            << " CSW=" << csw
            << " MASS_LIGHT=" << mass_light
            << " MASS_STRANGE=" << mass_strange
            << std::setprecision(6) << std::endl;

  // -- Integrator levels: general assignment of the four monomial groups ----
  // Four groups -- light (ratio rungs + both log-dets), strange (RHMC), tail
  // (bare det D(m_tail)), gauge -- each on one of up to four nested levels.
  // In Grid's nested scheme a child level always runs 2 x multiplier x its
  // parent's steps (each parent step recurses into the child once per drift
  // slot -- same convention as Chroma's lcm_sts_*_recursive), so with level 0
  // at MDSTEPS, level l runs n_l = 2 x mult_l x n_{l-1} steps per trajectory.
  // Level 0's multiplier is pinned to 1: Grid divides the step size by EVERY
  // level's multiplier, level 0 included, so a root multiplier of 1 keeps MDSTEPS
  // in the log equal to the root's steps per trajectory.
  //
  // Two knob families, exactly one per run.  Both present = exit(1), even when
  // the legacy one only carries its default value: a knob silently ignored at
  // its default is how a log stops being the ground truth of what ran.
  //   general: HASEN_LEVEL_LIGHT / _STRANGE / _TAIL / _GAUGE in 0..3
  //           (0 = root, fewest steps; all four required once any is set),
  //           HASEN_LEVEL_MULT_1/2/3 >= 1 (default 1; one given for an unused
  //           level is an error, never ignored); used levels contiguous from 0.
  //   legacy: GAUGE_INNER_MULT (default 2), HASEN_STRANGE_LEVEL (middle = the
  //           3-level light / strange / gauge layout; unset = 2-level),
  //           HASEN_STRANGE_INNER_MULT (default 1), HASEN_TAIL_LEVEL
  //           (outer|inner|middle, default outer).  They map onto the general
  //           family as two fixed layouts:
  //             2-level: light 0, strange 0, tail 0 (outer) / 1 (inner),
  //                      gauge 1, mult_1 = GAUGE_INNER_MULT
  //             3-level: light 0, strange 1, tail 0 / 1 / 2 (outer / middle /
  //                      inner), gauge 2, mult_1 = HASEN_STRANGE_INNER_MULT,
  //                      mult_2 = GAUGE_INNER_MULT
  //           A run with no knobs at all is the 2-level layout with GAUGE_INNER_MULT 2.
  //   HASEN_STRANGE_RUNGS=<csv> (0-based k of "PF<k>") routes the listed ratio
  //           rungs to the strange's level, whatever it is -- for a rung whose
  //           force needs the strange's finer dt but whose solve is cheap enough
  //           that the extra evaluations are worth paying.  Orthogonal to SOLVER
  //           routing (HASEN_GRID_MG_RUNGS etc.): it only picks which INTEGRATOR
  //           level a rung's already-built solver gets evaluated at.  Error when
  //           strange shares the light's level: the routing would be a no-op
  //           silently accepted (the routed term would not be dropped -- it is
  //           pushed either way -- but the knob would not do what it says).
  //
  // TRAP -- push order within a level is physics-visible: Integrator::refresh
  // draws the pseudofermion noise from ONE shared pRNG stream in level/action
  // order, and update_P sums the forces in that order.  The two legacy layouts
  // use DIFFERENT orders (2-level: strange first; 3-level: strange last), and
  // the general family keeps both, so the rule
  // below is: a level holding BOTH light and strange uses the 2-level order
  // (strange, strange log-det, light log-det, all rungs, tail); any other level
  // is light block (light log-det, strange log-det, un-routed rungs), routed
  // rungs, tail, strange; the gauge action always last.
  // Changing this order changes the noise draws, not just the roundoff.
  //
  // Correctness: each action term is in exactly one level; the Metropolis test
  // keeps the sampled distribution exact for any layout and multipliers -- only
  // the integrator (discretization) error, hence acceptance/efficiency, changes.
  // Cost: the batched smearing pullback (HASEN_GRID_BATCH_SMEAR) runs once per
  // force call on every level that holds a smeared monomial, and the gauge-
  // import skip / field-strength sharing fire only between operators imported
  // at the same field, i.e. within one level's force call -- a monomial on a
  // level of its own pays its own pullback and imports.  The [Levels] banner
  // prints the force-call and smeared-monomial counts per level for that.
  // The light sector is the expensive one and belongs on the root (a deeper
  // level runs 2 x mult times its parent's steps).  Nothing here forbids another order,
  // the banner shows what was asked for.
  constexpr int kMaxLevels = 4;
  auto env_present = [](const char *n) { const char *v = std::getenv(n); return v && *v; };
  const char *level_knobs[]  = {"HASEN_LEVEL_LIGHT", "HASEN_LEVEL_STRANGE", "HASEN_LEVEL_TAIL",
                                "HASEN_LEVEL_GAUGE", "HASEN_LEVEL_MULT_1", "HASEN_LEVEL_MULT_2",
                                "HASEN_LEVEL_MULT_3"};
  const char *legacy_knobs[] = {"GAUGE_INNER_MULT", "HASEN_STRANGE_LEVEL",
                                "HASEN_STRANGE_INNER_MULT", "HASEN_TAIL_LEVEL"};
  std::string level_knobs_seen, legacy_knobs_seen;
  for (const char *n : level_knobs)  if (env_present(n)) level_knobs_seen  += std::string(" ") + n;
  for (const char *n : legacy_knobs) if (env_present(n)) legacy_knobs_seen += std::string(" ") + n;
  const bool general_knobs = !level_knobs_seen.empty();
  if (general_knobs && !legacy_knobs_seen.empty()) {
    std::cerr << "Integrator level knobs: both families are set -- HASEN_LEVEL_*:"
              << level_knobs_seen << "  and legacy:" << legacy_knobs_seen
              << ".  Use exactly one family (unset the legacy knobs, even at their defaults).\n";
    exit(1);
  }
  std::set<int> strange_rungs = parse_grid_rung_list("HASEN_STRANGE_RUNGS");

  int lvl_light = 0, lvl_strange = 0, lvl_tail = 0, lvl_gauge = 1;
  int lvl_mult[kMaxLevels] = {1, 1, 1, 1};
  // Legacy-family state, used by the legacy log lines below (log parsers read them).
  bool three_level = false;
  int gauge_mult = 2, strange_mult = 1;
  std::string tail_level = "outer";
  if (general_knobs) {
    auto env_level = [&](const char *n) {
      if (!env_present(n)) {
        std::cerr << "HASEN_LEVEL_* family in use but " << n << " is not set (all four of "
                     "HASEN_LEVEL_LIGHT / _STRANGE / _TAIL / _GAUGE are required)\n";
        exit(1);
      }
      const int v = std::atoi(std::getenv(n));
      if (v < 0 || v >= kMaxLevels) {
        std::cerr << n << " must be in 0.." << (kMaxLevels - 1) << " (0 = outermost), got '"
                  << std::getenv(n) << "'\n";
        exit(1);
      }
      return v;
    };
    lvl_light   = env_level("HASEN_LEVEL_LIGHT");
    lvl_strange = env_level("HASEN_LEVEL_STRANGE");
    lvl_tail    = env_level("HASEN_LEVEL_TAIL");
    lvl_gauge   = env_level("HASEN_LEVEL_GAUGE");
    for (int l = 1; l < kMaxLevels; ++l) {
      const std::string n = "HASEN_LEVEL_MULT_" + std::to_string(l);
      if (!env_present(n.c_str())) continue;
      lvl_mult[l] = std::atoi(std::getenv(n.c_str()));
    }
  } else {
    // Legacy family.
    if (const char *gm = std::getenv("GAUGE_INNER_MULT"); gm && *gm) gauge_mult = std::atoi(gm);
    const char *strange_level_env = std::getenv("HASEN_STRANGE_LEVEL");
    three_level = (strange_level_env && std::string(strange_level_env) == "middle");
    if (const char *sm = std::getenv("HASEN_STRANGE_INNER_MULT"); sm && *sm) strange_mult = std::atoi(sm);
    const char *tail_level_env = std::getenv("HASEN_TAIL_LEVEL");
    tail_level = (tail_level_env && *tail_level_env) ? tail_level_env : "outer";
    if (tail_level != "outer" && tail_level != "inner" && tail_level != "middle") {
      std::cerr << "HASEN_TAIL_LEVEL must be 'outer', 'inner', or 'middle', got '"
                << tail_level << "'\n";
      exit(1);
    }
    // In 2-level mode strange is not a distinct level: 'middle' and the rung
    // routing would both be silent no-ops.  Fail loudly instead.
    if ((tail_level == "middle" || !strange_rungs.empty()) && !three_level) {
      std::cerr << "HASEN_TAIL_LEVEL=middle / HASEN_STRANGE_RUNGS require the "
                   "3-level integrator (HASEN_STRANGE_LEVEL=middle) -- strange "
                   "is not a distinct level in 2-level mode.\n";
      exit(1);
    }
    if (!three_level) {
      lvl_light = 0; lvl_strange = 0; lvl_gauge = 1;
      lvl_tail  = (tail_level == "inner") ? 1 : 0;
      lvl_mult[1] = gauge_mult;
    } else {
      lvl_light = 0; lvl_strange = 1; lvl_gauge = 2;
      lvl_tail  = (tail_level == "outer") ? 0 : (tail_level == "middle") ? 1 : 2;
      lvl_mult[1] = strange_mult;
      lvl_mult[2] = gauge_mult;
    }
  }
  // Layout validation, both families.
  const int lvl_of_group[4] = {lvl_light, lvl_strange, lvl_tail, lvl_gauge};
  int n_levels = 0;
  bool level_used[kMaxLevels] = {false, false, false, false};
  for (int g = 0; g < 4; ++g) {
    level_used[lvl_of_group[g]] = true;
    n_levels = std::max(n_levels, lvl_of_group[g] + 1);
  }
  for (int l = 0; l < n_levels; ++l) {
    if (!level_used[l]) {
      std::cerr << "Integrator levels: level " << l << " holds no group but a deeper level "
                   "is used -- level numbers must be contiguous from 0 (light=" << lvl_light
                << " strange=" << lvl_strange << " tail=" << lvl_tail << " gauge=" << lvl_gauge
                << ")\n";
      exit(1);
    }
    if (lvl_mult[l] < 1) {
      std::cerr << "Integrator levels: multiplier of level " << l << " must be >= 1, got "
                << lvl_mult[l] << "\n";
      exit(1);
    }
  }
  for (int l = n_levels; l < kMaxLevels; ++l) {
    const std::string n = "HASEN_LEVEL_MULT_" + std::to_string(l);
    if (env_present(n.c_str())) {
      std::cerr << n << " is set but only " << n_levels << " level(s) are used (0.."
                << n_levels - 1 << "); a multiplier for an unused level is not ignored\n";
      exit(1);
    }
  }
  if (!strange_rungs.empty() && lvl_strange == lvl_light) {
    std::cerr << "HASEN_STRANGE_RUNGS routes rungs to the strange's level, but strange and "
                 "light share level " << lvl_strange << " -- the routing would be a no-op. "
                 "Give the strange its own level (HASEN_LEVEL_STRANGE) or unset the list.\n";
    exit(1);
  }
  auto level_of_rung = [&](int k) { return strange_rungs.count(k) ? lvl_strange : lvl_light; };
  // Grid-MG sharers rely on the donor's gauge import (HASEN_GRID_MG_RUNGS above).  If
  // HASEN_STRANGE_RUNGS puts a sharer and its donor on different integrator levels, the sharer
  // can solve at a gauge field the donor has not imported yet.  Still exact to tol (the outer
  // GCR runs on the sharer's own, current fp64 operator); only the preconditioner's fp32 fine
  // operator lags, which can cost outer iterations.  Report it.  (The Grid-MG HEATBATH
  // solvers, HASEN_GRID_MG_HEATBATH_RUNGS, import the gauge themselves when the hierarchy does
  // not carry it, so their refresh never lags and never meets an un-gauged hierarchy.)
  if (GridMGH) {
    for (int k : grid_mg_rungs)
      if (level_of_rung(k) != level_of_rung(grid_mg_donor))
        std::cout << GridLogMessage << "[Ladder] NOTE: Grid-MG rung " << k
                  << " and its donor rung " << grid_mg_donor
                  << " are on different integrator levels (HASEN_STRANGE_RUNGS): its MG "
                     "preconditioner may see the previous gauge field (the solve itself "
                     "stays on the current fp64 operator)" << std::endl;
  }
  if (!general_knobs) {
    std::cout << GridLogMessage << "[Ladder] tail level = " << tail_level
              << (tail_level == "inner"    ? " (with gauge -- Chroma has_cancel placement)"
                  : tail_level == "middle" ? " (with strange)"
                                           : " (with the ladder rungs)")
              << std::endl;
  } else {
    std::cout << GridLogMessage << "[Ladder] tail level = L" << lvl_tail
              << (lvl_tail == lvl_light   ? " (with the ladder rungs)"
                  : lvl_tail == lvl_strange ? " (with strange)"
                  : lvl_tail == lvl_gauge   ? " (with gauge)"
                                            : " (alone)")
              << std::endl;
  }

  typedef Representations<EmptyRep<LatticeGaugeField>> Reps;
  ActionSet<LatticeGaugeField, Reps> Aset;
  // Grid's ActionLevel holds `actions` as a REFERENCE into its own actions_hirep;
  // the copy that Aset.push_back() stores keeps that reference bound to THIS
  // object.  So every ActionLevel pushed into Aset must outlive the Integrator
  // ctor (built further down, "-- HMC --") -- declare them here at function
  // scope, NOT inside a branch (in-branch scoping dangles the reference and
  // segfaults at the ctor's action-summary print).  Only the first n_levels are
  // populated and pushed into Aset; the rest stay empty and unused.  The
  // multipliers were validated above (the ctor asserts mul >= 1).
  ActionLevel<LatticeGaugeField, Reps> L0(1);            // root: always multiplier 1
  ActionLevel<LatticeGaugeField, Reps> L1(lvl_mult[1]);
  ActionLevel<LatticeGaugeField, Reps> L2(lvl_mult[2]);
  ActionLevel<LatticeGaugeField, Reps> L3(lvl_mult[3]);
  ActionLevel<LatticeGaugeField, Reps> *Lv[kMaxLevels] = {&L0, &L1, &L2, &L3};

  if (!general_knobs) {
    if (!three_level) {
      std::cout << GridLogMessage
                << "Integrator: 2-level (strange+light)/gauge  GAUGE_INNER_MULT="
                << gauge_mult << std::endl;
    } else {
      const int n_light   = mdsteps;
      const int n_strange = 2 * strange_mult * n_light;
      const int n_gauge   = 2 * gauge_mult   * n_strange;
      std::cout << GridLogMessage
                << "Integrator: 3-level light/strange/gauge+tail  MDSTEPS(light)="
                << mdsteps << "  STRANGE_INNER_MULT=" << strange_mult
                << "  GAUGE_INNER_MULT=" << gauge_mult << std::endl;
      std::cout << GridLogMessage << "[3-level] steps/traj: light=" << n_light
                << "  strange=" << n_strange << "  gauge=" << n_gauge << std::endl;
    }
  } else {
    std::cout << GridLogMessage << "Integrator: general level assignment (HASEN_LEVEL_*), "
              << n_levels << " level(s)  MDSTEPS(level 0)=" << mdsteps << std::endl;
  }

  // Assembly: the push order per level is the TRAP rule in the header comment.
  for (int l = 0; l < n_levels; ++l) {
    ActionLevel<LatticeGaugeField, Reps> &L = *Lv[l];
    const bool has_light = (lvl_light == l), has_strange = (lvl_strange == l);
    const bool has_tail  = (lvl_tail  == l), has_gauge   = (lvl_gauge   == l);
    if (has_light && has_strange) {
      // The 2-level order (strange_rungs is empty here, checked above).
      L.push_back(&StrangeSchurPF);
      L.push_back(StrangeLogDetPtr);
      L.push_back(LightLogDetPtr);
      for (auto &pf : RatioPF) L.push_back(pf.get());
      if (has_tail) L.push_back(LightTailSchur);
    } else {
      if (has_light) {
        L.push_back(LightLogDetPtr);
        L.push_back(StrangeLogDetPtr);   // negligible force -> cheapest (coarsest) slot
        for (int k = 0; k < n_pf; ++k)
          if (!strange_rungs.count(k)) L.push_back(RatioPF[k].get());
      }
      if (has_strange)
        for (int k = 0; k < n_pf; ++k)
          if (strange_rungs.count(k)) L.push_back(RatioPF[k].get());
      if (has_tail)    L.push_back(LightTailSchur);
      if (has_strange) L.push_back(&StrangeSchurPF);
    }
    if (has_gauge) L.push_back(&GaugeAction);
    Aset.push_back(L);   // coarsest pushed first
  }

  // [Levels] banner: the resolved layout, steps per level per trajectory, the
  // force-gradient force-call count 3n+1 per level, and how many members are
  // smeared (= batched smearing pullbacks per force call on that level).
  {
    std::ostringstream mults;
    for (int l = 1; l < n_levels; ++l) mults << (l > 1 ? "," : "") << lvl_mult[l];
    std::cout << GridLogMessage << "[Levels] light=L" << lvl_light << " strange=L" << lvl_strange
              << " tail=L" << lvl_tail << " gauge=L" << lvl_gauge << " mults="
              << (n_levels > 1 ? mults.str() : std::string("none")) << " levels=" << n_levels
              << (general_knobs ? " (HASEN_LEVEL_*)" : " (legacy knobs)") << std::endl;
    int n_steps = mdsteps;
    for (int l = 0; l < n_levels; ++l) {
      if (l > 0) n_steps *= 2 * lvl_mult[l];
      int n_smeared = 0;
      std::ostringstream members;
      for (auto *a : Lv[l]->actions) {
        if (a->is_smeared) ++n_smeared;
        members << " " << a->action_name();
      }
      std::cout << GridLogMessage << "[Levels] L" << l << ": mult " << lvl_mult[l]
                << ", steps/traj " << n_steps << ", FG force calls " << 3 * n_steps + 1
                << ", smeared monomials " << n_smeared << "/" << Lv[l]->actions.size()
                << ", members:" << members.str() << std::endl;
    }
  }

  // -- Stout smearing --------------------------------------------------------
  // HASEN_GRID_PADDED_SMEAR on (the default): the same smearing and pullback without Cshift
  // (hasen/padded_stout.h); =0 = the stock SmearedConfiguration.
  Smear_Stout<PeriodicGimplR> Stout(stout_rho_inv);
  std::unique_ptr<SmearedConfiguration<PeriodicGimplR>> SmearOwn(
      PaddedSmearEnabled()
          ? new PaddedSmearedConfiguration<PeriodicGimplR>(&Grid_, stout_nsmear_inv, Stout)
          : new SmearedConfiguration<PeriodicGimplR>(&Grid_, stout_nsmear_inv, Stout));
  SmearedConfiguration<PeriodicGimplR> &Smear = *SmearOwn;
  Smear.set_Field(Umu);

  // -- Force norm observer ---------------------------------------------------
  ForceNormObserver ForceObs;
  ForceObs.refs.push_back({"LightLogDet", LightLogDetPtr});
  for (int k = 0; k < n_pf; ++k)
    ForceObs.refs.push_back({"PF" + std::to_string(k), RatioPF[k].get()});
  ForceObs.refs.push_back({"LightSchurPF", LightTailSchur});
  ForceObs.refs.push_back({"Strange",       &StrangeSchurPF});
  ForceObs.refs.push_back({"StrangeLogDet", StrangeLogDetPtr});
  ForceObs.refs.push_back({"Gauge",         &GaugeAction});

  // -- Forces-only mode (fast Hasenbusch mass tuning) ------------------------
  // FORCES_ONLY=1: skip the integrator entirely.  Heatbath each action and
  // evaluate its MD force once on the (smeared) imported config -- exactly as the
  // integrator's first P-update does -- then print the per-level avg/max force
  // norm (the Hasenbusch tuning signal), averaged over FORCES_SAMPLES draws.
  // FORCES_SKIP_STRANGE=1 omits the expensive strange RHMC force.  Combine with
  // TUNE_CG_TOL_* for fast tuning iterations (no full trajectory needed).
  // FORCES_SKIP_RUNGS=i,j,...  omits specific PF ratio rungs by 0-based index.
  // FORCES_SKIP_TAIL=1         omits the bare-det tail (LightSchurPF).
  // Use when only a subset of rungs changed vs the previous scan: the forces on
  // unchanged rungs are identical (same gauge config, same seeds), so recomputing
  // them wastes time.  E.g. scanning only mid-ladder rungs 2,3:
  //   FORCES_SKIP_RUNGS=0,1,4 FORCES_SKIP_TAIL=1  (skip unchanged light+heavy end)
  //   FORCES_SKIP_RUNGS=0,1   (skip near-critical end, keep tail in the output)
  // LightLogDet is NOT covered (use FORCES_SKIP_LIGHT); each PF rung index
  // matches the k in "PF<k>" printed in the log.
  // FORCES_STIFFNESS=1: the stiffness screen (finite differences of
  // every force at displaced links, contracted with the forces and a momentum
  // draw) instead of this loop; its own comment block below, same FORCES_SAMPLES.
  // CAVEAT (pRNG coupling): refresh() draws from ONE shared pRNG stream, in ref
  // order, ACROSS samples.  A level skipped without pRNG compensation (FORCES_SKIP_LIGHT,
  // _STRANGE, or FORCES_SKIP_NO_RNG_COMPENSATE=1; see the compensation block below) does not
  // consume its draw, so every
  // level after it -- including the next SAMPLE's early levels -- sees different
  // noise than in a full run: sample 0 reproduces the full run, later samples
  // do not.  Consequence: only compare such scans when they share the SAME skip set.  To
  // compare against another ladder, re-run that ladder as a control INSIDE the
  // skipped scan rather than quoting its numbers from a full scan.
  // A skipped Grid-MG donor rung is handled where the hierarchy is built: the lowest
  // surviving listed rung becomes the donor.
  // Parsing: FORCES_ONLY, FORCES_SKIP_STRANGE/_GAUGE/_LIGHT/_TAIL, FORCES_SKIP_NO_RNG_COMPENSATE,
  // FORCES_STIFFNESS and FORCES_STIFF_ONESIDED are strict switches (params.h env_switch: unset,
  // empty or 0 = off, 1 = on, anything else stops the run); FORCES_SKIP_RUNGS is a strict rung
  // list (parse_grid_rung_list: 0 <= k < n_pf).
  if (forces_only) {
    int nsamp = 1;
    if (const char *ns = std::getenv("FORCES_SAMPLES"); ns && *ns) nsamp = std::atoi(ns);

    // -- Stiffness screen: FORCES_ONLY=1 FORCES_STIFFNESS=1 -----------------------
    // What: at the imported configuration, the stiffness of every monomial (the
    // derivative of its force along a direction) from finite differences of the
    // force at displaced thin links, U' = exp(eps vhat) U, with the pseudofermions
    // held fixed, contracted with every stored force and with a momentum draw.
    // Why: at long trajectories the near-critical ratio rungs' integration error is set by
    // their stiffness, not by their force, so the force norms above cannot rank
    // ladders; the h^4 terms of dH are built from exactly these contractions.
    // The trajectory's force-gradient
    // kick already evaluates each force at links displaced along the level force
    // (Integrator_algorithm.h FG_update_P); this does the same along chosen
    // directions, once, without a trajectory.
    // Sequence per sample (deliberately NOT the plain FORCES_ONLY loop below):
    //   1. momenta, then the heatbaths in the INTEGRATOR's order (generate_momenta,
    //      then refresh level by level over Aset, as Integrator::refresh does), so the
    //      same seed gives the trajectory's draws and the undisplaced forces equal the
    //      trajectory's first update_P forces, raw and pulled back.
    //   2. F_a at U for every monomial: deriv on the smeared links, the stout pullback,
    //      Ta (the stock ActionBase::deriv(ConfigurationBase&) sequence, done here in
    //      two steps so the raw pre-pullback norm can be logged next to the batched
    //      trajectory lines); the gauge action directly on the thin links, as below.
    //   3. per direction v (FORCES_STIFF_DIRS) and eps (FORCES_STIFF_EPS):
    //      vhat = v / sqrt(maxLocalNorm2(v)), so eps is the largest link rotation;
    //      F_a at U+ = exp(+eps vhat) U and, central (default), U- = exp(-eps vhat) U;
    //      M_a vhat = (F_a(U+) - F_a(U-)) / (2 eps)   [one-sided: (F_a(U+) - F_a(U)) / eps]
    //      D2_a     = (F_a(U+) - 2 F_a(U) + F_a(U-)) / eps^2   (nonlinearity along vhat)
    //      logged: |M_a vhat|^2, <vhat, M_a vhat>, <P, M_a vhat>, <F_b, M_a vhat> for
    //      every b, |D2_a|^2, <vhat, D2_a>, <P, D2_a>, and the Gram matrix
    //      <M_a vhat, M_b vhat> (FORCES_STIFF_GRAM: P = the momentum direction only, the
    //      default, the one direction whose h^4 term is quadratic in M; all; 0 = none; the
    //      stored M_a vhat exist only while a Gram direction runs).
    //      <a, b> = Re sum_x tr(a^dag b) (Grid innerProduct), so <F, F> = |F|^2.
    //      The gauge action is evaluated at U, U+, U-: its first and second differences
    //      along vhat check the gauge force and stiffness (dS/deps = 2 Re<vhat, F>, the
    //      update_field / update_P conventions; the "gaugecheck" line prints both sides).
    // Directions: gauge = F_Gauge, tail = F_LightSchurPF, strange = F_Strange +
    // F_StrangeLogDet, light = F_LightLogDet + sum_k F_PFk, P = the momentum draw of
    // step 1 (production normalisation), a level name (LightLogDet, PF<k>, LightSchurPF,
    // Strange, StrangeLogDet, Gauge) = that monomial's force alone, each = one direction
    // per monomial (every level name, in order).  Contractions are logged for vhat;
    // |v|_max and |v|^2 are logged per direction, so the unnormalised contraction is vmax
    // times the logged one.  M_a is linear, so a level's force direction is the sum over
    // its monomials (or groups) of the logged, rescaled contractions, for any level
    // layout when the directions are per monomial; the Gram entries are not additive.
    // Trap: every object that caches the gauge field decides by CONTENT (the import
    // guard compares fields exactly, the MG hierarchy and the mixed-CG wrapper by trace
    // fingerprint), so a displaced field is always re-imported; the MG null space is
    // kept (a preconditioner only, the solve converges to its tolerance).  Linearity
    // and solver-floor: D2 and a second eps value show it; the FG kick's own
    // displacement, (h^2/24)|F_level|_max, is the scale to compare eps with.
    // Knobs (all optional): FORCES_STIFF_DIRS csv of gauge,tail,strange,light,P, level
    //   names, each (default gauge,tail,strange,P; "none" = step 1-2 only); FORCES_STIFF_EPS csv
    //   (default 1e-3); FORCES_STIFF_ONESIDED=1; FORCES_STIFF_ACTIONS csv of the level
    //   names above whose displaced forces are computed (default all; the others are
    //   still evaluated at U and used as F_b); FORCES_STIFF_GRAM=P|all|0 (default P).
    //   FORCES_SAMPLES applies (new momenta and noise per sample); FORCES_SKIP_* are refused.
    // Output: "FORCES_STIFF <kind> key=value ..." lines, kinds meta, refresh, force, P,
    //   gram0, dir, stiff, gram, gaugecheck; 10 significant digits.
    // Memory: nref stored forces + nref stored M_a vhat (while a Gram direction runs) + 8
    // work fields (P, v, vhat, U+, U-, F+, F-, D2), each a full gauge field.
    if (HasenHMC::detail::env_switch("FORCES_STIFFNESS")) {
      typedef LatticeGaugeField GF;
      // A skip asked for: a FORCES_SKIP_* switch at 1, or a non-empty FORCES_SKIP_RUNGS.
      auto skip_requested = [&](const std::string &k) {
        if (k == "FORCES_SKIP_RUNGS") return !parse_grid_rung_list(k.c_str()).empty();
        return HasenHMC::detail::env_switch(k.c_str());
      };
      for (const char *k : {"FORCES_SKIP_STRANGE", "FORCES_SKIP_GAUGE", "FORCES_SKIP_LIGHT",
                            "FORCES_SKIP_TAIL", "FORCES_SKIP_RUNGS"})
        if (skip_requested(k)) {
          std::cout << GridLogError << "[FORCES_STIFF] FATAL: " << k
                    << " is not supported with FORCES_STIFFNESS=1 (heatbaths run in the "
                       "integrator's order, nothing is skipped)" << std::endl;
          GRID_ASSERT(0 && "FORCES_SKIP_* with FORCES_STIFFNESS");
        }
      auto csv = [](const char *name, const std::string &dflt) {
        std::vector<std::string> out;
        std::string s = dflt;
        if (const char *e = std::getenv(name); e && *e) s = e;
        std::stringstream ss(s); std::string tok;
        while (std::getline(ss, tok, ',')) if (!tok.empty()) out.push_back(tok);
        return out;
      };
      auto join = [](const std::vector<std::string> &v) {
        std::string s;
        for (size_t i = 0; i < v.size(); ++i) s += (i ? "," : "") + v[i];
        return s.empty() ? std::string("none") : s;
      };
      const std::vector<std::string> dirs_in = csv("FORCES_STIFF_DIRS", "gauge,tail,strange,P");
      const std::vector<std::string> eps_str = csv("FORCES_STIFF_EPS", "1e-3");
      std::vector<double> eps_list;
      for (auto &t : eps_str) eps_list.push_back(std::atof(t.c_str()));
      const bool central = !HasenHMC::detail::env_switch("FORCES_STIFF_ONESIDED");
      const char *gram_env = std::getenv("FORCES_STIFF_GRAM");
      const std::string gram_mode = (gram_env && *gram_env) ? std::string(gram_env) : std::string("P");
      if (gram_mode != "P" && gram_mode != "all" && gram_mode != "0") {
        std::cout << GridLogError << "[FORCES_STIFF] FATAL: FORCES_STIFF_GRAM must be P, all or 0, got '"
                  << gram_mode << "'" << std::endl;
        GRID_ASSERT(0 && "bad FORCES_STIFF_GRAM");
      }
      const std::vector<std::string> diff_list = csv("FORCES_STIFF_ACTIONS", "");
      const std::set<std::string> diff_acts(diff_list.begin(), diff_list.end());
      const int nref = (int)ForceObs.refs.size();
      auto ref_index = [&](const std::string &nm) {
        for (int i = 0; i < nref; ++i) if (ForceObs.refs[i].name == nm) return i;
        return -1;
      };
      auto name_of = [&](Action<GF> *a) -> std::string {
        for (auto &r : ForceObs.refs) if (r.act == a) return r.name;
        return a->action_name();
      };
      auto group_of = [](const std::string &nm) -> std::string {
        if (nm == "Gauge") return "gauge";
        if (nm == "LightSchurPF") return "tail";
        if (nm == "Strange" || nm == "StrangeLogDet") return "strange";
        return "light";   // LightLogDet, PF<k>
      };
      // "each" expands to one direction per monomial (the level names, in ForceObs order).
      std::vector<std::string> dirs;
      for (auto &d : dirs_in) {
        if (d == "each") { for (auto &r : ForceObs.refs) dirs.push_back(r.name); continue; }
        if (d != "gauge" && d != "tail" && d != "strange" && d != "light" && d != "P" && d != "none"
            && ref_index(d) < 0) {
          std::cout << GridLogError << "[FORCES_STIFF] FATAL: FORCES_STIFF_DIRS entry '" << d
                    << "' is not one of gauge,tail,strange,light,P,none,each or a level name" << std::endl;
          GRID_ASSERT(0 && "bad FORCES_STIFF_DIRS");
        }
        dirs.push_back(d);
      }
      for (double e : eps_list)
        if (!(e > 0.0)) {
          std::cout << GridLogError << "[FORCES_STIFF] FATAL: FORCES_STIFF_EPS entries must be > 0" << std::endl;
          GRID_ASSERT(0 && "bad FORCES_STIFF_EPS");
        }
      for (auto &nm : diff_acts)
        if (ref_index(nm) < 0) {
          std::cout << GridLogError << "[FORCES_STIFF] FATAL: FORCES_STIFF_ACTIONS entry '" << nm
                    << "' is not a FORCES_ONLY level name" << std::endl;
          GRID_ASSERT(0 && "bad FORCES_STIFF_ACTIONS");
        }
      const int ig = ref_index("Gauge");
      const double gsites = (double)Grid_.gSites();
      const std::streamsize oldprec = std::cout.precision();
      std::cout.precision(10);
      auto out = [&]() -> std::ostream & { return std::cout << GridLogMessage << "FORCES_STIFF "; };
      auto secs = [](const std::chrono::steady_clock::time_point &t0) {
        return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      };
      out() << "meta samples=" << nsamp << " nref=" << nref << " gsites=" << gsites
            << " central=" << (central ? 1 : 0) << " gram=" << gram_mode
            << " dirs=" << join(dirs) << " eps=" << join(eps_str)
            << " diff_actions=" << (diff_acts.empty() ? std::string("all") : join(diff_list))
            << std::endl;
      // Pulled-back, Ta-projected force of one monomial at the thin links Smear holds
      // (Uthin must be the field given to the last Smear.set_Field).  Optional raw
      // (pre-pullback, Ta-projected) norms for the comparison with the batched
      // trajectory lines.
      auto eval_force = [&](Action<GF> *act, GF &Uthin, GF &force, double *raw_avg, double *raw_max) {
        if (act->is_smeared) {
          act->deriv(Smear.get_U(true), force);   // dS/dU_smeared, unprojected
          if (raw_avg) {
            GF raw = PeriodicGimplR::projectForce(force);
            *raw_avg = std::sqrt(norm2(raw) / gsites);
            *raw_max = std::sqrt(maxLocalNorm2(raw));
          }
          Smear.smeared_force(force);              // stout chain rule to the thin links, then Ta
        } else {
          act->deriv(Uthin, force);                // gauge action: thin links, no wrapper (see below)
        }
        force = PeriodicGimplR::projectForce(force);
        if (raw_avg && !act->is_smeared) {
          *raw_avg = std::sqrt(norm2(force) / gsites);
          *raw_max = std::sqrt(maxLocalNorm2(force));
        }
      };
      for (int s = 0; s < nsamp; ++s) {
        // 1. momenta, then every heatbath in the integrator's level/action order.
        GF P(&Grid_);
        PeriodicGimplR::generate_momenta(P, sRNG, pRNG);
        Smear.set_Field(Umu);
        for (int l = 0; l < (int)Aset.size(); ++l)
          for (int a = 0; a < (int)Aset[l].actions.size(); ++a) {
            Action<GF> *act = Aset[l].actions.at(a);
            auto t0 = std::chrono::steady_clock::now();
            act->refresh(Smear, sRNG, pRNG);
            out() << "refresh sample=" << s << " level=" << l << " idx=" << a
                  << " act=" << name_of(act) << " time=" << secs(t0) << std::endl;
          }
        // 2. forces at U, plus the Gram matrix of the forces and P.
        std::vector<std::unique_ptr<GF>> F(nref);
        for (int i = 0; i < nref; ++i) {
          F[i].reset(new GF(&Grid_));
          double ravg = 0.0, rmax = 0.0;
          auto t0 = std::chrono::steady_clock::now();
          eval_force(ForceObs.refs[i].act, Umu, *F[i], &ravg, &rmax);
          const double t = secs(t0);
          const double n2 = norm2(*F[i]);
          out() << "force sample=" << s << " act=" << ForceObs.refs[i].name
                << " avg=" << std::sqrt(n2 / gsites) << " max=" << std::sqrt(maxLocalNorm2(*F[i]))
                << " raw_avg=" << ravg << " raw_max=" << rmax << " norm2=" << n2
                << " time=" << t << std::endl;
        }
        const double P2 = norm2(P);
        out() << "P sample=" << s << " norm2=" << P2 << " avg=" << std::sqrt(P2 / gsites)
              << " max=" << std::sqrt(maxLocalNorm2(P)) << std::endl;
        for (int i = 0; i < nref; ++i) {
          for (int j = i; j < nref; ++j)
            out() << "gram0 sample=" << s << " a=" << ForceObs.refs[i].name << " b=" << ForceObs.refs[j].name
                  << " dot=" << real(innerProduct(*F[i], *F[j])) << std::endl;
          out() << "gram0 sample=" << s << " a=" << ForceObs.refs[i].name << " b=P"
                << " dot=" << real(innerProduct(*F[i], P)) << std::endl;
        }
        const double S0 = GaugeAction.S(Umu);
        // 3. displaced evaluations per direction and eps.
        for (auto &dname : dirs) {
          if (dname == "none") continue;
          GF v(&Grid_); v = Zero();
          if (dname == "P") v = P;
          else if (ref_index(dname) >= 0) v = *F[ref_index(dname)];
          else for (int i = 0; i < nref; ++i)
            if (group_of(ForceObs.refs[i].name) == dname) v = v + *F[i];
          const double vmax = std::sqrt(maxLocalNorm2(v)), v2 = norm2(v);
          if (!(vmax > 0.0)) {
            out() << "dir sample=" << s << " dir=" << dname << " vmax=0 skipped" << std::endl;
            continue;
          }
          GF vhat(&Grid_); vhat = v * (1.0 / vmax);
          out() << "dir sample=" << s << " dir=" << dname << " vmax=" << vmax << " norm2=" << v2
                << " dot_P=" << real(innerProduct(vhat, P)) << std::endl;
          const bool want_gram = (gram_mode == "all") || (gram_mode == "P" && dname == "P");
          for (double eps : eps_list) {
            GF Up(&Grid_); Up = Umu; PeriodicGimplR::update_field(vhat, Up, eps);
            GF Um(&Grid_); Um = Umu;
            if (central) PeriodicGimplR::update_field(vhat, Um, -eps);
            const double Sp = GaugeAction.S(Up);
            const double Sm = central ? GaugeAction.S(Um) : S0;
            std::vector<std::unique_ptr<GF>> Mv(nref);
            GF Fp(&Grid_), Fm(&Grid_), D2(&Grid_);
            double gauge_dot_v = 0.0;
            bool gauge_done = false;
            for (int i = 0; i < nref; ++i) {
              const std::string &nm = ForceObs.refs[i].name;
              if (!diff_acts.empty() && !diff_acts.count(nm)) continue;
              Action<GF> *act = ForceObs.refs[i].act;
              auto t0 = std::chrono::steady_clock::now();
              Smear.set_Field(Up);
              eval_force(act, Up, Fp, nullptr, nullptr);
              const double tp = secs(t0);
              double tm = 0.0;
              if (central) {
                t0 = std::chrono::steady_clock::now();
                Smear.set_Field(Um);
                eval_force(act, Um, Fm, nullptr, nullptr);
                tm = secs(t0);
              }
              Mv[i].reset(new GF(&Grid_));
              if (central) {
                *Mv[i] = Fp - Fm;
                *Mv[i] = (*Mv[i]) * (0.5 / eps);
                D2 = Fp + Fm;
                D2 = D2 - (*F[i]) * 2.0;
                D2 = D2 * (1.0 / (eps * eps));
              } else {
                *Mv[i] = Fp - (*F[i]);
                *Mv[i] = (*Mv[i]) * (1.0 / eps);
              }
              const double dot_v = real(innerProduct(vhat, *Mv[i]));
              if (i == ig) { gauge_dot_v = dot_v; gauge_done = true; }
              std::ostream &o = out() << "stiff sample=" << s << " dir=" << dname << " eps=" << eps
                                      << " act=" << nm << " norm2_Mv=" << norm2(*Mv[i])
                                      << " dot_v=" << dot_v << " dot_P=" << real(innerProduct(P, *Mv[i]));
              for (int b = 0; b < nref; ++b)
                o << " dot_" << ForceObs.refs[b].name << "=" << real(innerProduct(*F[b], *Mv[i]));
              if (central)
                o << " norm2_D2=" << norm2(D2) << " dot_v_D2=" << real(innerProduct(vhat, D2))
                  << " dot_P_D2=" << real(innerProduct(P, D2));
              o << " plus_avg=" << std::sqrt(norm2(Fp) / gsites);
              if (central) o << " minus_avg=" << std::sqrt(norm2(Fm) / gsites);
              o << " time_plus=" << tp << " time_minus=" << tm << std::endl;
              if (!want_gram) Mv[i].reset();
            }
            if (want_gram)
              for (int i = 0; i < nref; ++i)
                for (int j = i; j < nref; ++j)
                  if (Mv[i] && Mv[j])
                    out() << "gram sample=" << s << " dir=" << dname << " eps=" << eps
                          << " a=" << ForceObs.refs[i].name << " b=" << ForceObs.refs[j].name
                          << " dot=" << real(innerProduct(*Mv[i], *Mv[j])) << std::endl;
            if (ig >= 0) {
              const double dS1 = central ? (Sp - Sm) / (2.0 * eps) : (Sp - S0) / eps;
              std::ostream &o = out() << "gaugecheck sample=" << s << " dir=" << dname << " eps=" << eps
                                      << " S0=" << S0 << " Sp=" << Sp << " Sm=" << Sm
                                      << " dS1=" << dS1 << " fd1=" << 2.0 * real(innerProduct(vhat, *F[ig]));
              if (central) o << " dS2=" << (Sp - 2.0 * S0 + Sm) / (eps * eps);
              if (gauge_done) o << " fd2=" << 2.0 * gauge_dot_v;
              o << std::endl;
            }
            Smear.set_Field(Umu);   // the smearer holds U again before the next eps/direction/sample
          }
        }
      }
      std::cout.precision(oldprec);
      std::cout << GridLogMessage << "FORCES_STIFF done samples=" << nsamp << std::endl;
      Grid_finalize();
      return 0;
    }

    const bool skip_strange = HasenHMC::detail::env_switch("FORCES_SKIP_STRANGE");
    const bool skip_gauge   = HasenHMC::detail::env_switch("FORCES_SKIP_GAUGE");
    const bool skip_light   = HasenHMC::detail::env_switch("FORCES_SKIP_LIGHT");  // LogDet + PF ladder + Schur PF
    const bool skip_tail    = HasenHMC::detail::env_switch("FORCES_SKIP_TAIL");   // bare-det tail (LightSchurPF) only
    const std::set<int> skip_rungs = parse_grid_rung_list("FORCES_SKIP_RUNGS");
    auto skip = [&](const std::string &nm) {
      if (skip_strange && (nm == "Strange" || nm == "StrangeLogDet")) return true;
      if (skip_gauge   && nm == "Gauge") return true;
      if (skip_light   && (nm == "LightLogDet" || nm == "LightSchurPF" || nm.rfind("PF", 0) == 0)) return true;
      if (skip_tail    && nm == "LightSchurPF") return true;
      if (!skip_rungs.empty() && nm.rfind("PF", 0) == 0) {
        int k = std::atoi(nm.c_str() + 2);
        if (skip_rungs.count(k)) return true;
      }
      return false;
    };
    // -- pRNG compensation for skipped rungs ----------------------------------
    // Each ratio rung's refresh() draws EXACTLY one gaussian on the full fermion
    // grid (TwoFlavourSchurCloverRatioAction.h), the bare-det tail draws exactly
    // one too (TwoFlavourSchurCloverAction.h), and LightLogDet draws none (empty
    // refresh).  Grid's GridParallelRNG is per-site, so replaying that single
    // draw and discarding it advances the RNG state exactly as the real refresh
    // would have.  A skipped run is then bit-identical to a full run on every
    // rung it DOES compute, for EVERY sample -- not just sample 0 -- so skipped
    // and full scans stay paired draw-for-draw.  Cost is one gaussian fill
    // in place of a heatbath solve.
    // Scope is limited to the rungs/tail skipped via FORCES_SKIP_RUNGS / FORCES_SKIP_TAIL,
    // and it is off whenever FORCES_SKIP_LIGHT=1: FORCES_SKIP_LIGHT / _STRANGE / _GAUGE
    // skip without replaying the draws.  FORCES_SKIP_NO_RNG_COMPENSATE=1 turns it off (the
    // skipped draws then shift the stream).
    const bool rng_compensate = (!skip_rungs.empty() || skip_tail) && !skip_light
                             && !HasenHMC::detail::env_switch("FORCES_SKIP_NO_RNG_COMPENSATE");
    auto skipped_with_compensation = [&](const std::string &nm) {
      if (skip_tail && nm == "LightSchurPF") return true;
      if (!skip_rungs.empty() && nm.rfind("PF", 0) == 0)
        return skip_rungs.count(std::atoi(nm.c_str() + 2)) != 0;
      return false;
    };
    std::unique_ptr<WCF::FermionField> rng_eta;
    if (rng_compensate) {
      rng_eta = std::make_unique<WCF::FermionField>(LightOps[0]->FermionGrid());
      std::cout << GridLogMessage
                << "[FORCES_ONLY] pRNG compensation ON: skipped rungs/tail still "
                   "consume their heatbath draw -- computed rungs match a full run"
                << std::endl;
    }
    LatticeGaugeField force(&Grid_);
    const int nref = (int)ForceObs.refs.size();
    std::vector<double> acc_avg(nref, 0.0), acc_max(nref, 0.0), acc_time(nref, 0.0), acc_refresh(nref, 0.0);
    Smear.set_Field(Umu);   // smear the fixed config once (deterministic)
    for (int s = 0; s < nsamp; ++s)
      for (int i = 0; i < nref; ++i) {
        if (skip(ForceObs.refs[i].name)) {
          // Consume the heatbath draw this level would have taken, so the rungs
          // we DO evaluate see the same noise they would in a full run.
          if (rng_compensate && skipped_with_compensation(ForceObs.refs[i].name))
            gaussian(pRNG, *rng_eta);
          continue;
        }
        Action<LatticeGaugeField> *act = ForceObs.refs[i].act;
        double ftime, rtime = 0.0;
        if (act->is_smeared) {
          // Smeared pseudofermion / log-det levels: heatbath, then evaluate the
          // force through the smearing chain rule -- exactly as the integrator's
          // first P-update does.  refresh() is the heatbath solve -- for a
          // ratio rung this is the expensive step on a near-critical mass (it
          // runs on the multigrid only for rungs in HASEN_GRID_MG_HEATBATH_RUNGS),
          // so time it separately from deriv() rather than lump both into one number.
          auto tr0 = std::chrono::steady_clock::now();
          act->refresh(Smear, sRNG, pRNG);               // heatbath pseudofermions
          rtime = std::chrono::duration<double>(std::chrono::steady_clock::now() - tr0).count();
          auto t0 = std::chrono::steady_clock::now();
          act->deriv(Smear, force);                      // force incl. smearing chain rule
          ftime = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        } else {
          // Unsmeared gauge action: its force depends only on the raw (thin)
          // links, so evaluate it directly on Umu -- bypassing the heatbath (a
          // no-op for a gauge action) and the SmearedConfiguration wrapper. This is
          // the number the integrator computes: it also passes get_U(false) == Umu
          // to deriv.
          auto t0 = std::chrono::steady_clock::now();
          act->deriv(Umu, force);
          ftime = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        }
        force = PeriodicGimplR::projectForce(force);     // same projection the integrator uses
        double favg = std::sqrt(norm2(force) / force.Grid()->gSites());
        double fmax = std::sqrt(maxLocalNorm2(force));
        acc_avg[i] += favg;
        acc_max[i] += fmax;
        acc_time[i] += ftime;
        acc_refresh[i] += rtime;
        // Each level is printed as soon as it is computed, so the numbers of the
        // levels done survive a run that stops before the end-of-loop summary.
        std::cout << GridLogMessage << "FORCES_ONLY level " << ForceObs.refs[i].name
                  << " sample " << s << " avg=" << favg << " max=" << fmax
                  << " refresh=" << rtime << " time=" << ftime << std::endl;
      }
    auto emit = [&](const char *tag, std::vector<double> &acc) {
      std::cout << GridLogMessage << "FORCES_ONLY samples=" << nsamp << " " << tag << ":";
      for (int i = 0; i < nref; ++i)
        if (!skip(ForceObs.refs[i].name))
          std::cout << " " << ForceObs.refs[i].name << "=" << acc[i] / nsamp;
      std::cout << std::endl;
    };
    emit("avg", acc_avg);
    emit("max", acc_max);
    emit("refresh", acc_refresh);
    emit("time", acc_time);
    Grid_finalize();
    return 0;
  }

  // -- HMC ------------------------------------------------------------------
  // INTEGRATOR env var: "MinimumNorm2" (default, 2nd order) or "ForceGradient"
  // (4th order -- the equivalent of Chroma's LCM_STS_FORCE_GRAD, tolerating
  // larger steps at the same acceptance).
  std::string integrator_name = "MinimumNorm2";
  if (const char *env = std::getenv("INTEGRATOR"); env && *env)
    integrator_name = env;
  std::cout << GridLogMessage << "INTEGRATOR=" << integrator_name << std::endl;
  IntegratorParameters MD;
  MD.name = integrator_name; MD.MDsteps = mdsteps;
  // TRAJL has no default and is validated at startup (see the mandatory check
  // above), so it is guaranteed present here.
  MD.trajL = std::atof(std::getenv("TRAJL"));

  // NoMetropolisUntil: default 0 (chroma-style Metropolis-from-trajectory-0);
  // override via NO_METROP env var to skip accept/reject for the first N
  // trajectories -- useful for inspecting raw dH/force behaviour without the
  // gauge reverting on a reject.
  int no_metrop = 0;
  if (const char *nm = std::getenv("NO_METROP"); nm && *nm) no_metrop = std::atoi(nm);
  std::cout << GridLogMessage << "NoMetropolisUntil=" << no_metrop << std::endl;

  HMCparameters HMCp;
  // StartTrajectory sets the numbering the checkpointer saves under (evolve
  // saves traj+1): 0 unless CKPT_START_TRAJ (fresh numbered stream) or
  // CKPT_RESUME_TRAJ (continue at n+1) was given.
  HMCp.StartTrajectory    = ckpt_start;
  HMCp.Trajectories       = n_traj;
  HMCp.NoMetropolisUntil  = no_metrop;
  HMCp.MetropolisTest     = true;
  HMCp.PerformRandomShift = false;
  HMCp.StartingType       = "ColdStart";
  HMCp.MD                 = MD;

  // Per-trajectory gauge observables (plaquette + Polyakov loop) -- Grid's stock
  // loggers. Read-only gauge reductions: draw no RNG, mutate nothing, ~ms cost.
  PlaquetteLogger<PeriodicGimplR> plaqLog;
  PolyakovLogger<PeriodicGimplR>  polyLog;
  std::vector<HmcObservable<LatticeGaugeField> *> Obs = {&ForceObs, &plaqLog, &polyLog};
  // GRID_MG_TRAJ_RESET: the hierarchy's per-trajectory cold rebuild (observer above).
  GridMGTrajResetObserver gridMGTrajReset;
  if (GridMGH && GridMGH->Params().traj_reset) {
    gridMGTrajReset.H = GridMGH.get();
    Obs.push_back(&gridMGTrajReset);
  }
  // Checkpointer runs last so the per-trajectory measurement lines land in the
  // log before the "Written ILDG Configuration" lines.
  if (Ckpt) Obs.push_back(Ckpt.get());

  // Branch on integrator.  Both types compiled, chosen at runtime.
  //
  // HASEN_GRID_REVERSIBILITY=1 (src/hmc_reversibility.h; validation runs only): the trajectory
  // loop runs forward, flips the momenta, runs back with the same pseudofermions, prints a
  // [Reversibility] line per trajectory, and continues the chain from the forward leg after the
  // stock accept/reject.  The backward leg is a new trajectory for the Grid-MG setup: at the
  // turning point the hierarchy is told that a trajectory ended (NoteTrajectoryEnd, as the
  // GRID_MG_TRAJ_RESET observer does between trajectories), so with GRID_MG_TRAJ_RESET=1 (the
  // default) the backward leg starts with a cold rebuild and with GRID_MG_TRAJ_RESET=0 the setup
  // carries over.  HASEN_GRID_REVERSIBILITY_MG_REBUILD=1 also marks the hierarchy for a soft-tier
  // action at the turning point (a deliberately history-dependent force); with
  // GRID_MG_TRAJ_RESET=1 that cold rebuild consumes it, so it acts only with
  // GRID_MG_TRAJ_RESET=0.  Unset, empty or 0 = HMC.evolve(), unchanged.
  const HmcReversibilitySwitches rev = HmcReversibilitySwitches::FromEnv();
  HmcReversibilityHooks rev_hooks;
  if (rev.mg_rebuild && !GridMGH) {
    std::cerr << "HASEN_GRID_REVERSIBILITY_MG_REBUILD=1 needs the Grid-MG hierarchy "
                 "(HASEN_GRID_MG_RUNGS): there is nothing to rebuild.\n";
    exit(1);
  }
  if (rev.on && GridMGH) {
    GridMGHierarchy *H = GridMGH.get();
    const bool mg_rebuild = rev.mg_rebuild;
    rev_hooks.turning_point = [H, mg_rebuild]() {
      H->NoteTrajectoryEnd();  // a no-op with GRID_MG_TRAJ_RESET=0
      if (mg_rebuild) H->NotePendingRebuild();
    };
    rev_hooks.turning_desc =
        std::string("end of a trajectory for the multigrid setup: ") +
        (H->Params().traj_reset
             ? "GRID_MG_TRAJ_RESET=1, the backward leg's first solve builds cold"
             : "GRID_MG_TRAJ_RESET=0, the setup carries over (a pending soft trigger runs at the "
               "backward leg's first gauge import)") +
        (mg_rebuild ? (H->Params().traj_reset
                           ? "; HASEN_GRID_REVERSIBILITY_MG_REBUILD=1: a soft-tier action requested, "
                             "consumed by that cold build"
                           : "; HASEN_GRID_REVERSIBILITY_MG_REBUILD=1: a soft-tier action requested")
                    : "");
    rev_hooks.mg_state = [H]() {
      std::ostringstream os;
      os << "multigrid builds " << H->Builds() << " recoarsens " << H->Recoarsens()
         << " refreshes " << H->Refreshes() << " gen " << H->Generation()
         << (H->RebuildPending() ? " (soft trigger pending)" : "");
      return os.str();
    };
  }
  if (integrator_name == "ForceGradient") {
    typedef ForceGradient<PeriodicGimplR,
                          SmearedConfiguration<PeriodicGimplR>, Reps> IntT;
    IntT MDyn(&Grid_, MD, Aset, Smear);
    HybridMonteCarlo<IntT> HMC(HMCp, MDyn, sRNG, pRNG, Obs, Umu);
    if (rev.on) EvolveWithReversibilityTest(HMCp, MDyn, sRNG, pRNG, Obs, Umu, rev_hooks);
    else        HMC.evolve();
  } else {
    typedef MinimumNorm2<PeriodicGimplR,
                         SmearedConfiguration<PeriodicGimplR>, Reps> IntT;
    IntT MDyn(&Grid_, MD, Aset, Smear);
    HybridMonteCarlo<IntT> HMC(HMCp, MDyn, sRNG, pRNG, Obs, Umu);
    if (rev.on) EvolveWithReversibilityTest(HMCp, MDyn, sRNG, pRNG, Obs, Umu, rev_hooks);
    else        HMC.evolve();
  }

  std::cout << GridLogMessage << "Hasenbusch tuning run complete." << std::endl;
  Grid_finalize();
  return 0;
}
