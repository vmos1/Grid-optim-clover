// grid_mg_params.h  (parameters of the multigrid rung solver)
//
// Every tunable of the Grid multigrid rung solver (GridMGHierarchy and the coarse levels it
// builds from Grid's library classes, grid_mg_levels.h). The hierarchy coarsens
// SchurDiagMooeeOperator, the operator the HMC action solves.
//
// The fine post-smoother defaults to 4 GCR steps; GRID_MG_SMOOTHER_NSTEP=8 is the variant with
// fewer outer iterations, each dearer. Recipe() names both (the banner's "recipe" field).
//
// GridMGParams::from_env() is the ONLY place in the grid_mg/ code that reads the environment.
// Unset variable = the default below. A malformed value, or a GRID_MG_* variable this file
// does not know (a typo would otherwise be silently ignored), aborts with a message.

#pragma once

#include <Grid/Grid.h>

#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

extern char **environ;

namespace Grid {

// Level-1 null vectors, COMPILE-TIME: a template argument of the Aggregation and of the coarse
// matrix, so changing it needs a rebuild (-DGRID_MG_NBASIS=<n>).
// Gamma5-doubled to 2*kNbasis = 48 coarse dof per block (QUDA: n_vec 24 x spin_block_size 2).
#ifndef GRID_MG_NBASIS
#define GRID_MG_NBASIS 24
#endif
constexpr int kNbasis = GRID_MG_NBASIS;
// Level-2 null vectors, compile-time for the same reason; no gamma5 doubling below level 1.
constexpr int kNbasis2 = 32;

struct GridMGParams {
  // ---- compile-time (documented here, not settable) ----
  static constexpr int nbasis = kNbasis;    // level-1 null vectors (2*nbasis coarse dof)
  static constexpr int nbasis2 = kNbasis2;  // level-2 null vectors
  // ---- coarse stencils (Grid's NonLocalStencilGeometry4D: shifts in {-1,0,1}^4 with at
  // most `hops` nonzero entries) ----
  // GRID_MG_STENCIL (level 1) / GRID_MG_STENCIL2 (level 2) = nearest | exact.
  //   nearest (default, hops 1 = NearestStencilGeometry4D, 9 points):
  //     the level-1 operator drops the diagonal block couplings of the 2-hop Schur operator
  //     (M_oe M_ee^-1 M_eo reaches +-mu+-nu), so it is not the exact Galerkin projection; a
  //     9-point level 2 of a 9-point level 1 is exact.
  //   exact (hops 2 = NextToNearestStencilGeometry4D, 33 points; fewer in a dimension of extent
  //     2): the level-1 operator holds every block coupling of the Schur operator, for blocks of
  //     at least 2 sites per dimension, so it is its exact Galerkin projection; level 2 of a
  //     33-point level 1 needs 33 points too to stay exact (GRID_MG_STENCIL2=exact).
  int stencil1_hops = 1;
  int stencil2_hops = 1;

  // ---- global reductions per step of the chain's GCR solvers (fine smoother, level-1
  //      smoother and solve, GCR bottom): GRID_MG_GCR_REDUCE = standard (four), recurrence
  //      (three; the iterates are standard's) or fused (one; rounding differs). The values are
  //      PrecGeneralisedConjugateResidualNonHermitian's ReductionMode. The null-vector
  //      generators and the fp64 outer solve are not affected.
  int gcr_reduce = 0;
  // The level-1 basis in 16-bit storage after each coarsening (MultiRHSBlockProject::SetHalfBasis):
  // half the memory and memory traffic of the fine-to-coarse transfers. The preconditioner's
  // arithmetic changes, so solves converge to the same tolerance along different iterates.
  bool half_basis = false;  // GRID_MG_HALF_BASIS  0 (default) | 1
  // The level-1 solve, its smoother and its cycle on the even-odd Schur complement of the level-1
  // operator (EvenOddCoarseOperator), for every solve; same tolerances and step counts. Needs the
  // nearest-neighbour level-1 stencil and even global level-1 extents. The coarsest level's
  // counterpart is chosen per solve (GridMGLevels::Bottom::GCREvenOdd).
  bool coarse_eo = false;  // GRID_MG_COARSE_EO  0 (default) | 1
  static const char *ReduceName(int m)
  {
    return m == 0 ? "standard" : m == 1 ? "recurrence" : "fused";
  }

  // ---- aggregation blocks (physical sites; block[0] must be even on the red-black grid) ----
  Coordinate block;   // GRID_MG_BLOCK   default 4.4.4.4
  Coordinate block2;  // GRID_MG_BLOCK2  default 2.3.3.3, in level-1 sites

  // ---- level-1 null vectors: GCR inverse iteration on the fp32 Schur operator ----
  RealD subspace_tol = 1.0e-3;  // GRID_MG_SUBSPACE_TOL
  int subspace_rounds = 3;      // GRID_MG_SUBSPACE_ROUNDS
  int subspace_mmax = 10;       // GRID_MG_SUBSPACE_MMAX
  int subspace_nstep = 10;      // GRID_MG_SUBSPACE_NSTEP
  int subspace_maxiter = 30;    // GRID_MG_SUBSPACE_MAXITER
  // ---- level-2 null vectors: same generator on the shifted level-1 stencil operator ----
  RealD l2_subspace_tol = 1.0e-3;  // GRID_MG_L2_SUBSPACE_TOL
  int l2_subspace_rounds = 3;      // GRID_MG_L2_SUBSPACE_ROUNDS
  int l2_subspace_mmax = 10;       // GRID_MG_L2_SUBSPACE_MMAX
  int l2_subspace_nstep = 10;      // GRID_MG_L2_SUBSPACE_NSTEP
  int l2_subspace_maxiter = 10;    // GRID_MG_L2_SUBSPACE_MAXITER

  // ---- fine post-smoother: PGCR on Mpc + smoother_shift ----
  RealD smoother_shift = 0.01;  // GRID_MG_SMOOTHER_SHIFT
  RealD smoother_tol = 0.1;     // GRID_MG_SMOOTHER_TOL
  int smoother_maxiter = 1;     // GRID_MG_SMOOTHER_MAXITER
  int smoother_mmax = 1;        // GRID_MG_SMOOTHER_MMAX
  // 4 fine post-smoother steps (8 = the variant of the file header).
  int smoother_nstep = 4;       // GRID_MG_SMOOTHER_NSTEP

  // ---- level 1: PGCR solve on the coarse Mpc + coarse_shift ----
  RealD coarse_shift = 0.001;  // GRID_MG_COARSE_SHIFT
  RealD coarse_tol = 0.2;      // GRID_MG_COARSE_TOL
  int coarse_maxiter = 1;      // GRID_MG_COARSE_MAXITER
  int coarse_mmax = 12;        // GRID_MG_COARSE_MMAX
  int coarse_nstep = 12;       // GRID_MG_COARSE_NSTEP

  // ---- level 2 (preconditions the level-1 solve with a V-cycle); coarse2_tol..nstep are the
  //      GCR coarsest level's (the dense coarsest level is an exact solve) ----
  RealD coarse2_shift = 0.001;   // GRID_MG_COARSE2_SHIFT
  RealD l1_smoother_tol = 0.1;   // GRID_MG_L1_SMOOTHER_TOL
  int l1_smoother_maxiter = 1;   // GRID_MG_L1_SMOOTHER_MAXITER
  int l1_smoother_mmax = 1;      // GRID_MG_L1_SMOOTHER_MMAX
  int l1_smoother_nstep = 2;     // GRID_MG_L1_SMOOTHER_NSTEP
  RealD coarse2_tol = 0.2;       // GRID_MG_COARSE2_TOL
  int coarse2_maxiter = 1;       // GRID_MG_COARSE2_MAXITER
  int coarse2_mmax = 4;          // GRID_MG_COARSE2_MMAX
  int coarse2_nstep = 4;         // GRID_MG_COARSE2_NSTEP
  // The GCR coarsest-level solve as s-step minimal residual (CommunicationAvoidingGCR):
  // coarse2_nstep operator applications and ONE global sum per cycle, coarse2_maxiter cycles;
  // of the k <= coarse2_nstep step iterates it keeps the first below coarse2_tol (coarse2_mmax
  // unused). The same iterate as full GCR in exact arithmetic when coarse2_mmax >=
  // coarse2_nstep; rounding differs.
  bool coarse2_ca = false;       // GRID_MG_COARSE2_CA  0 (default) | 1
  // The second, stronger GCR coarsest level (GridMGLevels::Bottom::GCRStrong), for the solves the
  // caller puts on it; coarse2_shift and coarse2_maxiter are shared with the first. It pays at
  // and next to the hierarchy's own mass only: further away the accurate solve of the wrong
  // mass's coarse operator over-corrects the low modes and the outer iterations grow.
  RealD coarse2_strong_tol = 0.05;  // GRID_MG_COARSE2_STRONG_TOL
  int coarse2_strong_mmax = 16;     // GRID_MG_COARSE2_STRONG_MMAX
  int coarse2_strong_nstep = 16;    // GRID_MG_COARSE2_STRONG_NSTEP

  // ---- outer: fp64 MrhsPGCRNonHermitian on the action's own linop; tol from the action ----
  int outer_maxiter = 1000;  // GRID_MG_OUTER_MAXITER  restart cycles
  int outer_mmax = 6;        // GRID_MG_OUTER_MMAX
  int outer_nstep = 6;       // GRID_MG_OUTER_NSTEP
  // GRID_MG_OUTER_FP32 (0/1): 1 = the outer GCR cycles run in fp32, on the fp32 copy of the
  // action's operator (outer_operator_fp32.h), with the residual recomputed in fp64 at every
  // restart: the same tolerance on the fp64 residual, rounding differs.
  bool outer_fp32 = false;

  // ---- rebuild cadence (two tiers) ----
  // Soft: an Mpc solve needing >= threshold_count outer iterations marks the soft action
  // (GRID_MG_SOFT_ACTION below, a warm refresh by default) pending, executed at the
  // hierarchy's next SetGauge.
  int threshold_count = 64;    // GRID_MG_THRESHOLD_COUNT
  // Hard: a true relative residual > rsd_tol_factor * tol rebuilds at once and re-solves once;
  // still bad => GRID_ASSERT.
  RealD rsd_tol_factor = 8.0;  // GRID_MG_RSD_TOL_FACTOR

  // ---- refresh modes ----
  // Three ways to renew the setup on a new gauge field, by strength: recoarsen (vectors kept,
  // coarse operators rebuilt), refresh (the level-1 vectors improved from the old ones by warm
  // inverse iteration, then everything coarsened again), rebuild (the cold build from noise).
  // The hard tier always rebuilds.
  // Default: a refresh on the soft trigger (soft_action) and a cold rebuild at the start of
  // every trajectory (traj_reset). GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0 gives the
  // behaviour without the modes (a rebuild on the soft trigger, the setup carried from one
  // trajectory to the next). The other defaults below are the behaviour without the modes.
  enum Action { kRecoarsen = 1, kRefresh = 2, kRebuild = 3 };  // ordered by strength
  static const char *ActionName(int a)
  {
    return a == kRecoarsen ? "recoarsen" : a == kRefresh ? "refresh" : "rebuild";
  }
  static const char *StencilName(int hops) { return hops == 1 ? "nearest" : "exact"; }
  int soft_action = kRefresh;  // GRID_MG_SOFT_ACTION  refresh (default) | rebuild | recoarsen
  // A soft trigger within K gauge updates of the last recoarsen escalates to refresh, within K
  // of the last refresh to rebuild (0 = never escalate).
  int escalate_within = 0;     // GRID_MG_ESCALATE_WITHIN
  int refresh_rounds = 1;      // GRID_MG_REFRESH_ROUNDS  inverse-iteration rounds of a refresh
  int recoarsen_every = 0;     // GRID_MG_RECOARSEN_EVERY recoarsen every N gauge updates (0 = off)
  // On a recoarsen: regenerate the level-2 vectors (0) or keep them and re-coarsen level 2 with
  // them (1, QUDA-like).
  bool keep_level2 = false;    // GRID_MG_KEEP_LEVEL2
  // Cold rebuild at the start of every trajectory. It acts only where the program reports the
  // end of a trajectory (GridMGHierarchy::NoteTrajectoryEnd: the HMC driver's observer and its
  // reversibility turning point); elsewhere (test_grid_mg_odd, FORCES_ONLY) it does nothing.
  bool traj_reset = true;      // GRID_MG_TRAJ_RESET  1 (default) | 0
  // The level-1 operator's matrix in 16-bit storage after each coarsening
  // (MultiGeneralCoarsenedOperator::SetHalfLinks): half its memory and matrix traffic; the
  // preconditioner's arithmetic changes, so solves converge to the same tolerance along
  // different iterates.
  bool coarse_half = false;    // GRID_MG_COARSE_HALF  0 (default) | 1

  // ---- setup RNG and logging ----
  int seed = 4711;  // GRID_MG_SEED  the setup RNGs are reseeded from it at EVERY build
  // GRID_MG_VERBOSE: 0 = the banners, one line per setup action (build, recoarsen, refresh) with
  // its timing split, and the hard-tier events; 1 = + one line per Mpc solve, the soft-tier
  // "pending" notice and the heatbath's import notice (GridMGSchurSolver); >= 3 = + the per-step
  // log of the level-1 null-vector GCR (very long). 2 prints what 1 does. The per-step logs of
  // Grid's PGCR solvers (the outer solve, smoothers, coarse solves, level-2 vector generation)
  // are muted at every level.
  int verbose = 1;
  // GRID_MG_MEM_LOG: device memory lines (GridMGMemLog, grid_mg_levels.h), logging only.
  // 0 = none; 1 = one line at the end of every setup action (rebuild, recoarsen, refresh); 2 = +
  // the action's sub-steps. Not part of the recipe (Values, Recipe): it changes what is
  // printed, never what is computed.
  int mem_log = 0;
  // GRID_MG_DIAG_HMC (0/1, test-only): MGDIAG lines at every import into the hierarchy's fp32
  // operator, every setup action and every rung solve (gauge fingerprints, whether the operator
  // still holds its last import, Galerkin defects; grid_mg_hierarchy.h, grid_mg_schur_solver.h).
  // Logging only, not part of the recipe, like mem_log; 0 = nothing computed, nothing printed.
  bool diag_hmc = false;

  GridMGParams()
      : block(std::vector<int>({4, 4, 4, 4})), block2(std::vector<int>({2, 3, 3, 3}))
  {
  }

  static std::string CoordinateString(const Coordinate &c)
  {
    std::string s;
    for (int d = 0; d < (int)c.size(); ++d) s += (d ? "." : "") + std::to_string(c[d]);
    return s;
  }

  // Which recipe the effective values are: the defaults, the defaults with the 8-step fine
  // post-smoother, or anything else ("custom"). GRID_MG_VERBOSE is logging, not recipe, and is
  // ignored. The refresh-mode switches are part of the values, so a run with
  // GRID_MG_SOFT_ACTION=rebuild GRID_MG_TRAJ_RESET=0 is "custom".
  std::string Recipe() const
  {
    GridMGParams d;
    d.verbose = verbose;
    const std::string mine = Values();
    if (mine == d.Values()) return "default (4-step fine post-smoother)";
    d.smoother_nstep = 8;
    if (mine == d.Values()) return "default with GRID_MG_SMOOTHER_NSTEP=8";
    return "custom (defaults + GRID_MG_* overrides)";
  }

  // One line with the recipe name and every effective value, for the driver's [Ladder] banner
  // and the test.
  std::string Summary() const { return "recipe " + Recipe() + " | " + Values(); }

  // Every effective value, one line.
  std::string Values() const
  {
    std::ostringstream os;
    os << "nbasis " << nbasis << " (x2 = " << 2 * nbasis << ") nbasis2 " << nbasis2
       << " block " << CoordinateString(block) << " block2 "
       << CoordinateString(block2) << " | subspace tol/rounds/mmax/nstep/maxiter " << subspace_tol
       << "/" << subspace_rounds << "/" << subspace_mmax << "/" << subspace_nstep << "/"
       << subspace_maxiter << " l2 " << l2_subspace_tol << "/" << l2_subspace_rounds << "/"
       << l2_subspace_mmax << "/" << l2_subspace_nstep << "/" << l2_subspace_maxiter
       << " | smoother shift/tol/maxiter/mmax/nstep " << smoother_shift << "/" << smoother_tol
       << "/" << smoother_maxiter << "/" << smoother_mmax << "/" << smoother_nstep
       << " | coarse shift/tol/maxiter/mmax/nstep " << coarse_shift << "/" << coarse_tol << "/"
       << coarse_maxiter << "/" << coarse_mmax << "/" << coarse_nstep
       << " | l1-smoother tol/maxiter/mmax/nstep " << l1_smoother_tol << "/" << l1_smoother_maxiter
       << "/" << l1_smoother_mmax << "/" << l1_smoother_nstep
       << " | coarse2 shift/tol/maxiter/mmax/nstep " << coarse2_shift << "/" << coarse2_tol << "/"
       << coarse2_maxiter << "/" << coarse2_mmax << "/" << coarse2_nstep
       << " | outer maxiter/mmax/nstep " << outer_maxiter << "/" << outer_mmax << "/"
       << outer_nstep << " | threshold_count " << threshold_count << " rsd_tol_factor "
       << rsd_tol_factor << " seed " << seed << " verbose " << verbose << " | soft_action "
       << ActionName(soft_action) << " escalate_within " << escalate_within << " refresh_rounds "
       << refresh_rounds << " recoarsen_every " << recoarsen_every << " keep_level2 "
       << keep_level2 << " traj_reset " << traj_reset;
    // Printed only when not the default, so a default run's banner is unchanged.
    if (stencil1_hops != 1 || stencil2_hops != 1)
      os << " | stencil L1 " << StencilName(stencil1_hops) << " L2 " << StencilName(stencil2_hops);
    if (gcr_reduce != 0) os << " | gcr_reduce " << ReduceName(gcr_reduce);
    if (coarse_half) os << " | coarse_half 1";
    if (coarse2_ca) os << " | coarse2_ca 1";
    if (outer_fp32) os << " | outer_fp32 1";
    if (coarse_eo) os << " | coarse_eo 1";
    if (half_basis) os << " | half_basis 1";
    const GridMGParams d;
    if (coarse2_strong_tol != d.coarse2_strong_tol || coarse2_strong_mmax != d.coarse2_strong_mmax ||
        coarse2_strong_nstep != d.coarse2_strong_nstep)
      os << " | coarse2_strong " << StrongBottomString();
    return os.str();
  }

  // The stronger coarsest level's settings, for the banner of a run that uses it.
  std::string StrongBottomString() const
  {
    std::ostringstream os;
    os << "tol/mmax/nstep " << coarse2_strong_tol << "/" << coarse2_strong_mmax << "/"
       << coarse2_strong_nstep;
    return os.str();
  }

  // The refresh-mode switches set to a non-default value, as "NAME=value ..." (empty = none),
  // for the hierarchy's banner: nothing for the defaults, "GRID_MG_SOFT_ACTION=rebuild
  // GRID_MG_TRAJ_RESET=0" for the behaviour without the modes.
  std::string RefreshModesSet() const
  {
    const GridMGParams d;
    std::ostringstream os;
    if (soft_action != d.soft_action) os << " GRID_MG_SOFT_ACTION=" << ActionName(soft_action);
    if (escalate_within != d.escalate_within) os << " GRID_MG_ESCALATE_WITHIN=" << escalate_within;
    if (refresh_rounds != d.refresh_rounds) os << " GRID_MG_REFRESH_ROUNDS=" << refresh_rounds;
    if (recoarsen_every != d.recoarsen_every) os << " GRID_MG_RECOARSEN_EVERY=" << recoarsen_every;
    if (keep_level2 != d.keep_level2) os << " GRID_MG_KEEP_LEVEL2=" << keep_level2;
    if (traj_reset != d.traj_reset) os << " GRID_MG_TRAJ_RESET=" << traj_reset;
    const std::string s = os.str();
    return s.empty() ? s : s.substr(1);
  }
  // A refresh can happen: the soft action is refresh, or recoarsen escalating (to refresh).
  bool RefreshReachable() const
  {
    return soft_action == kRefresh || (soft_action == kRecoarsen && escalate_within > 0);
  }

  // The single environment reader of the grid_mg/ code.
  static GridMGParams from_env()
  {
    GridMGParams p;

    auto fail = [](const std::string &name, const char *value, const std::string &why) {
      std::cout << GridLogError << "GridMGParams: " << name << "='" << value << "' " << why
                << std::endl;
      std::cerr << "GridMGParams: " << name << "='" << value << "' " << why << std::endl;
      exit(1);
    };
    auto get_real = [&](const char *name, RealD &dst) {
      const char *v = std::getenv(name);
      if (!v || !*v) return;
      errno = 0;
      char *end = nullptr;
      const double x = std::strtod(v, &end);
      if (errno != 0 || end == v || *end != '\0') fail(name, v, "is not a real number");
      dst = x;
    };
    auto get_int = [&](const char *name, int &dst) {
      const char *v = std::getenv(name);
      if (!v || !*v) return;
      errno = 0;
      char *end = nullptr;
      const long x = std::strtol(v, &end, 10);
      if (errno != 0 || end == v || *end != '\0') fail(name, v, "is not an integer");
      dst = (int)x;
    };
    // The 0/1 knobs (GRID_MG_KEEP_LEVEL2, GRID_MG_TRAJ_RESET, GRID_MG_DIAG_HMC,
    // GRID_MG_OUTER_FP32).
    auto get_bool = [&](const char *name, bool &dst) {
      int x = dst ? 1 : 0;
      get_int(name, x);
      if (x != 0 && x != 1) fail(name, std::getenv(name), "must be 0 or 1");
      dst = (x != 0);
    };
    auto get_block = [&](const char *name, Coordinate &dst) {
      const char *v = std::getenv(name);
      if (!v || !*v) return;
      std::vector<int> parts;
      std::string item;
      std::stringstream ss(v);
      while (std::getline(ss, item, '.')) {
        errno = 0;
        char *end = nullptr;
        const long x = std::strtol(item.c_str(), &end, 10);
        if (item.empty() || errno != 0 || *end != '\0' || x < 1)
          fail(name, v, "must be four dot-separated positive integers, e.g. 4.4.4.4");
        parts.push_back((int)x);
      }
      if (parts.size() != 4) fail(name, v, "must be four dot-separated positive integers");
      dst = Coordinate(parts);
    };

    // Every variable this function understands. Keep in step with the reads below.
    static const char *known[] = {
        "GRID_MG_BLOCK", "GRID_MG_BLOCK2",
        "GRID_MG_SUBSPACE_TOL", "GRID_MG_SUBSPACE_ROUNDS", "GRID_MG_SUBSPACE_MMAX",
        "GRID_MG_SUBSPACE_NSTEP", "GRID_MG_SUBSPACE_MAXITER",
        "GRID_MG_L2_SUBSPACE_TOL", "GRID_MG_L2_SUBSPACE_ROUNDS", "GRID_MG_L2_SUBSPACE_MMAX",
        "GRID_MG_L2_SUBSPACE_NSTEP", "GRID_MG_L2_SUBSPACE_MAXITER",
        "GRID_MG_SMOOTHER_SHIFT", "GRID_MG_SMOOTHER_TOL", "GRID_MG_SMOOTHER_MAXITER",
        "GRID_MG_SMOOTHER_MMAX", "GRID_MG_SMOOTHER_NSTEP",
        "GRID_MG_COARSE_SHIFT", "GRID_MG_COARSE_TOL", "GRID_MG_COARSE_MAXITER",
        "GRID_MG_COARSE_MMAX", "GRID_MG_COARSE_NSTEP",
        "GRID_MG_COARSE2_SHIFT", "GRID_MG_L1_SMOOTHER_TOL", "GRID_MG_L1_SMOOTHER_MAXITER",
        "GRID_MG_L1_SMOOTHER_MMAX", "GRID_MG_L1_SMOOTHER_NSTEP",
        "GRID_MG_COARSE2_TOL", "GRID_MG_COARSE2_MAXITER", "GRID_MG_COARSE2_MMAX",
        "GRID_MG_COARSE2_NSTEP", "GRID_MG_COARSE2_STRONG_TOL", "GRID_MG_COARSE2_STRONG_MMAX",
        "GRID_MG_COARSE2_STRONG_NSTEP",
        "GRID_MG_OUTER_MAXITER", "GRID_MG_OUTER_MMAX", "GRID_MG_OUTER_NSTEP",
        "GRID_MG_OUTER_FP32",
        "GRID_MG_THRESHOLD_COUNT", "GRID_MG_RSD_TOL_FACTOR", "GRID_MG_SEED", "GRID_MG_VERBOSE",
        "GRID_MG_MEM_LOG", "GRID_MG_DIAG_HMC", "GRID_MG_STENCIL", "GRID_MG_STENCIL2",
        "GRID_MG_GCR_REDUCE", "GRID_MG_SOFT_ACTION", "GRID_MG_ESCALATE_WITHIN",
        "GRID_MG_REFRESH_ROUNDS", "GRID_MG_RECOARSEN_EVERY", "GRID_MG_KEEP_LEVEL2",
        "GRID_MG_TRAJ_RESET", "GRID_MG_HALF_BASIS", "GRID_MG_COARSE_HALF", "GRID_MG_COARSE2_CA",
        "GRID_MG_COARSE_EO"};
    for (char **e = environ; e && *e; ++e) {
      if (std::strncmp(*e, "GRID_MG_", 8) != 0) continue;
      const char *eq = std::strchr(*e, '=');
      const std::string name = eq ? std::string(*e, eq - *e) : std::string(*e);
      bool ok = false;
      for (const char *k : known) ok = ok || (name == k);
      if (!ok) fail(name, eq ? eq + 1 : "", "is not a GridMGParams variable (typo?)");
    }

    get_block("GRID_MG_BLOCK", p.block);
    get_block("GRID_MG_BLOCK2", p.block2);
    get_real("GRID_MG_SUBSPACE_TOL", p.subspace_tol);
    get_int("GRID_MG_SUBSPACE_ROUNDS", p.subspace_rounds);
    get_int("GRID_MG_SUBSPACE_MMAX", p.subspace_mmax);
    get_int("GRID_MG_SUBSPACE_NSTEP", p.subspace_nstep);
    get_int("GRID_MG_SUBSPACE_MAXITER", p.subspace_maxiter);
    get_real("GRID_MG_L2_SUBSPACE_TOL", p.l2_subspace_tol);
    get_int("GRID_MG_L2_SUBSPACE_ROUNDS", p.l2_subspace_rounds);
    get_int("GRID_MG_L2_SUBSPACE_MMAX", p.l2_subspace_mmax);
    get_int("GRID_MG_L2_SUBSPACE_NSTEP", p.l2_subspace_nstep);
    get_int("GRID_MG_L2_SUBSPACE_MAXITER", p.l2_subspace_maxiter);
    get_real("GRID_MG_SMOOTHER_SHIFT", p.smoother_shift);
    get_real("GRID_MG_SMOOTHER_TOL", p.smoother_tol);
    get_int("GRID_MG_SMOOTHER_MAXITER", p.smoother_maxiter);
    get_int("GRID_MG_SMOOTHER_MMAX", p.smoother_mmax);
    get_int("GRID_MG_SMOOTHER_NSTEP", p.smoother_nstep);
    get_real("GRID_MG_COARSE_SHIFT", p.coarse_shift);
    get_real("GRID_MG_COARSE_TOL", p.coarse_tol);
    get_int("GRID_MG_COARSE_MAXITER", p.coarse_maxiter);
    get_int("GRID_MG_COARSE_MMAX", p.coarse_mmax);
    get_int("GRID_MG_COARSE_NSTEP", p.coarse_nstep);
    get_real("GRID_MG_COARSE2_SHIFT", p.coarse2_shift);
    get_real("GRID_MG_L1_SMOOTHER_TOL", p.l1_smoother_tol);
    get_int("GRID_MG_L1_SMOOTHER_MAXITER", p.l1_smoother_maxiter);
    get_int("GRID_MG_L1_SMOOTHER_MMAX", p.l1_smoother_mmax);
    get_int("GRID_MG_L1_SMOOTHER_NSTEP", p.l1_smoother_nstep);
    get_real("GRID_MG_COARSE2_TOL", p.coarse2_tol);
    get_int("GRID_MG_COARSE2_MAXITER", p.coarse2_maxiter);
    get_int("GRID_MG_COARSE2_MMAX", p.coarse2_mmax);
    get_int("GRID_MG_COARSE2_NSTEP", p.coarse2_nstep);
    get_bool("GRID_MG_COARSE2_CA", p.coarse2_ca);
    get_real("GRID_MG_COARSE2_STRONG_TOL", p.coarse2_strong_tol);
    get_int("GRID_MG_COARSE2_STRONG_MMAX", p.coarse2_strong_mmax);
    get_int("GRID_MG_COARSE2_STRONG_NSTEP", p.coarse2_strong_nstep);
    get_int("GRID_MG_OUTER_MAXITER", p.outer_maxiter);
    get_int("GRID_MG_OUTER_MMAX", p.outer_mmax);
    get_int("GRID_MG_OUTER_NSTEP", p.outer_nstep);
    get_bool("GRID_MG_OUTER_FP32", p.outer_fp32);
    get_int("GRID_MG_THRESHOLD_COUNT", p.threshold_count);
    get_real("GRID_MG_RSD_TOL_FACTOR", p.rsd_tol_factor);
    get_int("GRID_MG_SEED", p.seed);
    get_int("GRID_MG_VERBOSE", p.verbose);
    get_int("GRID_MG_MEM_LOG", p.mem_log);
    get_bool("GRID_MG_DIAG_HMC", p.diag_hmc);
    auto get_stencil = [&](const char *name, int &hops) {
      const char *v = std::getenv(name);
      if (!v || !*v) return;
      const std::string s(v);
      if (s == "nearest") hops = 1;
      else if (s == "exact") hops = 2;
      else fail(name, v, "must be nearest or exact");
    };
    get_stencil("GRID_MG_STENCIL", p.stencil1_hops);
    get_stencil("GRID_MG_STENCIL2", p.stencil2_hops);
    if (const char *v = std::getenv("GRID_MG_GCR_REDUCE"); v && *v) {
      const std::string s(v);
      if (s == "standard") p.gcr_reduce = 0;
      else if (s == "recurrence") p.gcr_reduce = 1;
      else if (s == "fused") p.gcr_reduce = 2;
      else fail("GRID_MG_GCR_REDUCE", v, "must be standard, recurrence or fused");
    }
    if (const char *v = std::getenv("GRID_MG_SOFT_ACTION"); v && *v) {
      const std::string s(v);
      if (s == "rebuild") p.soft_action = kRebuild;
      else if (s == "recoarsen") p.soft_action = kRecoarsen;
      else if (s == "refresh") p.soft_action = kRefresh;
      else fail("GRID_MG_SOFT_ACTION", v, "must be rebuild, recoarsen or refresh");
    }
    get_int("GRID_MG_ESCALATE_WITHIN", p.escalate_within);
    get_int("GRID_MG_REFRESH_ROUNDS", p.refresh_rounds);
    get_int("GRID_MG_RECOARSEN_EVERY", p.recoarsen_every);
    get_bool("GRID_MG_KEEP_LEVEL2", p.keep_level2);
    get_bool("GRID_MG_TRAJ_RESET", p.traj_reset);
    get_bool("GRID_MG_COARSE_HALF", p.coarse_half);
    get_bool("GRID_MG_COARSE_EO", p.coarse_eo);
    get_bool("GRID_MG_HALF_BASIS", p.half_basis);

    // Sanity: values that would hang or silently misbehave.
    auto positive = [&](const char *name, long x) {
      if (x < 1) fail(name, std::to_string(x).c_str(), "must be >= 1");
    };
    positive("GRID_MG_SUBSPACE_ROUNDS", p.subspace_rounds);
    positive("GRID_MG_SUBSPACE_MMAX", p.subspace_mmax);
    positive("GRID_MG_SUBSPACE_NSTEP", p.subspace_nstep);
    positive("GRID_MG_SUBSPACE_MAXITER", p.subspace_maxiter);
    positive("GRID_MG_L2_SUBSPACE_ROUNDS", p.l2_subspace_rounds);
    positive("GRID_MG_L2_SUBSPACE_MMAX", p.l2_subspace_mmax);
    positive("GRID_MG_L2_SUBSPACE_NSTEP", p.l2_subspace_nstep);
    positive("GRID_MG_L2_SUBSPACE_MAXITER", p.l2_subspace_maxiter);
    positive("GRID_MG_SMOOTHER_MAXITER", p.smoother_maxiter);
    positive("GRID_MG_SMOOTHER_MMAX", p.smoother_mmax);
    positive("GRID_MG_SMOOTHER_NSTEP", p.smoother_nstep);
    positive("GRID_MG_COARSE_MAXITER", p.coarse_maxiter);
    positive("GRID_MG_COARSE_MMAX", p.coarse_mmax);
    positive("GRID_MG_COARSE_NSTEP", p.coarse_nstep);
    positive("GRID_MG_L1_SMOOTHER_MAXITER", p.l1_smoother_maxiter);
    positive("GRID_MG_L1_SMOOTHER_MMAX", p.l1_smoother_mmax);
    positive("GRID_MG_L1_SMOOTHER_NSTEP", p.l1_smoother_nstep);
    positive("GRID_MG_COARSE2_MAXITER", p.coarse2_maxiter);
    positive("GRID_MG_COARSE2_MMAX", p.coarse2_mmax);
    positive("GRID_MG_COARSE2_NSTEP", p.coarse2_nstep);
    positive("GRID_MG_COARSE2_STRONG_MMAX", p.coarse2_strong_mmax);
    positive("GRID_MG_COARSE2_STRONG_NSTEP", p.coarse2_strong_nstep);
    positive("GRID_MG_OUTER_MAXITER", p.outer_maxiter);
    positive("GRID_MG_OUTER_MMAX", p.outer_mmax);
    positive("GRID_MG_OUTER_NSTEP", p.outer_nstep);
    positive("GRID_MG_THRESHOLD_COUNT", p.threshold_count);
    positive("GRID_MG_REFRESH_ROUNDS", p.refresh_rounds);
    auto non_negative = [&](const char *name, long x) {
      if (x < 0) fail(name, std::to_string(x).c_str(), "must be >= 0 (0 = off)");
    };
    non_negative("GRID_MG_ESCALATE_WITHIN", p.escalate_within);
    non_negative("GRID_MG_RECOARSEN_EVERY", p.recoarsen_every);
    if (p.mem_log < 0 || p.mem_log > 2)
      fail("GRID_MG_MEM_LOG", std::to_string(p.mem_log).c_str(), "must be 0, 1 or 2");
    if (p.coarse_eo && p.stencil1_hops != 1)
      fail("GRID_MG_COARSE_EO", "1", "needs GRID_MG_STENCIL=nearest");
    if (!(p.rsd_tol_factor >= 1.0))
      fail("GRID_MG_RSD_TOL_FACTOR", std::to_string(p.rsd_tol_factor).c_str(), "must be >= 1");
    if (p.block[0] % 2 != 0)
      fail("GRID_MG_BLOCK", CoordinateString(p.block).c_str(),
           "needs an even x block (the red-black grid halves x)");
    return p;
  }
};

}  // namespace Grid
