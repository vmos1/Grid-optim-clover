// grid_mg_schur_solver.h  (the rung solver on the fp32 three-level multigrid)
//
// GridMGSchurSolver: one per MG rung. Fills both the DerivativeSolver and the ActionSolver slot
// of a TwoFlavourSchurCloverRatioAction (through TwoFlavourSchurCloverRatioActionRungSolver),
// i.e. it is called as Solver(linop, src, sol) with linop = SchurDifferentiableOperator(DenOp)
// (Mpc = M_oo - M_oe M_ee^-1 M_eo), src/sol on the Odd checkerboard, and must return
//
//     sol = (Mpc^dag Mpc)^-1 src
//
// carrying the Odd checkerboard. Realised by two Mpc solves through gamma5-hermiticity
// (Mpc^dag = g5 Mpc g5 on a half lattice, so no zero-padding):
//
//     y = g5 Mpc^-1 (g5 src),   sol = Mpc^-1 y.
//
// Each Mpc solve is a FRESH fp64 MrhsPGCRNonHermitian (Grid's class) on the action's own linop
// from a zero guess, preconditioned by the shared GridMGHierarchy's fp32 chain on the dense or
// GCR coarsest level, as this solver was built (GridMGLevels::OuterSolve). Correctness
// therefore never depends on the hierarchy's age: the multigrid only preconditions. After each
// solve one extra linop.Op gives the true relative residual |Mpc x - b| / |b|, which is logged
// and drives the two rebuild tiers:
//   soft  outer iterations >= threshold_count  => H.NotePendingRebuild() (next SetGauge; the
//         action is GRID_MG_SOFT_ACTION, a warm refresh by default, see grid_mg_hierarchy.h)
//   hard  true residual > rsd_tol_factor * tol  => H.ForceRebuildNow(), re-solve once,
//         GRID_ASSERT if still above the factor (always a cold rebuild).
//
// The same class also fills a rung's HeatbathSolver slot (HASEN_GRID_MG_HEATBATH_RUNGS):
// refresh() calls it with linop = Vpc = SchurDifferentiableOperator(NumOp), the rung's HEAVIER
// mass ladder[k+1], and the contract is the same (Vpc^dag Vpc)^-1 on Odd; the outer GCR runs on
// that linop, so only the preconditioner is at the donor mass. Built non-donor at cg_tol_act
// with ImportIfHierarchyStale() (below).
//
// Chronological predictor (EnableChrono, GRID_MG_CHRONO=N; the derivative/action solvers only):
// before the two solves, from the last N solutions of (Mpc^dag Mpc) sol = src on this
// trajectory (ChronoForecastHistory, Grid's Forecast.h; history in single precision): sol0,
// the minimal-residual extrapolation (least |Mpc (sol - sol0)|, the second solve's starting
// residual), and sol1, the least-squares one (least |src - Mpc^dag Mpc sol1|, the first
// solve's). The first solve starts from y0 = g5 Mpc sol1 (y = g5 Mpc sol exactly), the second
// from sol0, and sol joins the history. The history is forgotten whenever the
// hierarchy has been told of a trajectory end since the last call. The tolerance and the
// true-residual check are those of a zero guess; a hard-tier re-solve starts from zero.

#pragma once

#include <Grid/Grid.h>

#include "grid_mg_hierarchy.h"
#include "mg_solvers.h"
#include "rung_solver_base.h"

#include <cmath>
#include <string>

namespace Grid {

class GridMGSchurSolver : public RungSolverBase {
 public:
  using OperatorFunction<LatticeFermion>::operator();

  struct SolveStats {
    int iterations = 0;       // outer PGCR steps (all restart cycles)
    RealD true_residual = 0;  // |linop.Op(x) - b| / |b|, fp64
    double seconds = 0.0;     // solve + residual check (+ a hard-tier rebuild and re-solve)
    bool rebuilt = false;     // the hard tier fired on this solve
  };

  // donor: this rung's SetGauge forwards to the hierarchy. Sharing rungs pass false: within a
  // force evaluation the gauge is the same object, so the donor's import is exact for them too.
  // dense: precondition with the chain on the exact dense coarsest-level solve, else with the
  // one on the GCR coarsest level; the hierarchy must carry that chain.
  GridMGSchurSolver(GridMGHierarchy &H, RealD tol, int cb, std::string name, bool donor,
                    bool dense = false)
      : H_(H), tol_(tol), cb_(cb), name_(std::move(name)), donor_(donor), dense_(dense)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
    if (H_.Checkerboard() != cb_) {
      std::cout << GridLogError << Tag() << "checkerboard " << cb_
                << " differs from the hierarchy's " << H_.Checkerboard() << std::endl;
      GRID_ASSERT(0);
    }
    GRID_ASSERT(tol_ > 0.0);
    if (!H_.HasBottom(CoarsestLevel())) {
      std::cout << GridLogError << Tag() << (dense_ ? "dense" : "GCR")
                << " coarsest level asked for, but the hierarchy was built without it"
                << std::endl;
      GRID_ASSERT(0);
    }
  }

  // The MG heatbath (HASEN_GRID_MG_HEATBATH_RUNGS): a NON-donor solver whose solve can run
  // before the donor's SetGauge of the same gauge field. The heatbath of a sharing rung is one:
  // with HASEN_STRANGE_RUNGS putting the donor on the strange level and the sharer on light,
  // Integrator::refresh (levels in order) refreshes the sharer first, and at the first
  // trajectory the hierarchy would have no gauge at all (Build() asserts). With this on,
  // SetGauge(U) imports U into the hierarchy unless its CURRENT generation already carries U
  // (GridMGHierarchy::SetGaugeIfNew, a fingerprint check tagged by generation), so the solve
  // never depends on the refresh order. A donor always imports and ignores this switch.
  void ImportIfHierarchyStale()
  {
    import_if_stale_ = true;
    H_.TrackGauge();
  }

  // Start every call from the extrapolation of the last `depth` solutions (0 = off).
  void EnableChrono(int depth)
  {
    if (depth <= 0) {
      chrono_.reset();
      return;
    }
    chrono_.reset(new ChronoForecastHistory<LatticeFermionD, LatticeFermionF>(depth, H_.RBGridF()));
    chrono_ends_ = H_.TrajectoryEnds();
  }

  void SetGauge(const LatticeGaugeField &U) override
  {
    if (H_.Params().diag_hmc) {
      // Every rung solver's SetGauge, donor or not: the field its action will solve on.
      diag_fpU_ = GaugeTraceFingerprint(U);
      const RealD plaq = WilsonLoops<PeriodicGimplR>::avgPlaquette(U);
      if (U.Grid()->IsBoss())
        std::cout << GridLogMessage << Tag() << "MGDIAG setgauge donor " << donor_
                  << " import_if_stale " << import_if_stale_ << " gen before " << H_.Generation()
                  << " plaqU " << plaq << " fpU " << GridMGDiagFp(diag_fpU_) << std::endl;
    }
    if (donor_) {
      H_.SetGauge(U);
    } else if (import_if_stale_) {
      if (H_.SetGaugeIfNew(U)) {
        ++stale_imports_;
        if (H_.Params().verbose >= 1)
          std::cout << GridLogMessage << Tag() << "hierarchy did not carry this gauge field "
                    << "(the donor has not imported it yet): imported it here, gen "
                    << H_.Generation() << std::endl;
      }
    }
  }

  void operator()(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &src,
                  LatticeFermion &sol) override
  {
    if (src.Checkerboard() != cb_) {
      std::cout << GridLogError << Tag() << "source checkerboard " << src.Checkerboard()
                << ", solver built for " << cb_ << std::endl;
      GRID_ASSERT(0);
    }
    const int actions0 = H_.Actions();
    H_.Prepare();  // the setup action due, if any (a build when none exists yet)
    ++calls_;
    if (H_.Params().diag_hmc) DiagSolve(linop, H_.Actions() != actions0);

    Gamma G5(Gamma::Algebra::Gamma5);
    GridBase *grid = src.Grid();
    LatticeFermion y(grid);
    y.Checkerboard() = cb_;
    sol.Checkerboard() = cb_;

    // Chronological predictor: sol0 into sol, y0 = g5 Mpc sol0 into y.
    bool guess = false;
    chrono_used_ = 0;
    chrono_seconds_ = 0.0;
    if (chrono_) {
      const double t0 = usecond();
      if (H_.TrajectoryEnds() != chrono_ends_) {
        chrono_->Reset();
        chrono_ends_ = H_.TrajectoryEnds();
      }
      LatticeFermion lsq(grid);
      chrono_used_ = (*chrono_)(linop, src, sol, lsq);
      if (chrono_used_ > 0) {
        LatticeFermion t(grid);
        t.Checkerboard() = cb_;
        linop.Op(lsq, t);
        y = G5 * t;
        y.Checkerboard() = cb_;
        guess = true;
      }
      chrono_seconds_ = (usecond() - t0) / 1.0e6;
    }

    // y = g5 Mpc^-1 (g5 src)
    LatticeFermion b1(grid);
    b1 = G5 * src;
    b1.Checkerboard() = cb_;
    last_[0] = Solve(linop, b1, y, 1, guess);

    // sol = Mpc^-1 y
    LatticeFermion b2(grid);
    b2 = G5 * y;
    b2.Checkerboard() = cb_;
    last_[1] = Solve(linop, b2, sol, 2, guess);
    sol.Checkerboard() = cb_;

    if (chrono_) chrono_->Add(sol);
  }

  // Diagnostics of the most recent call; which = 1 (the g5 solve) or 2.
  const SolveStats &Last(int which) const
  {
    GRID_ASSERT(which == 1 || which == 2);
    return last_[which - 1];
  }
  long long Calls() const { return calls_; }
  long long StaleImports() const { return stale_imports_; }
  RealD Tolerance() const { return tol_; }
  bool Donor() const { return donor_; }
  bool ImportsIfHierarchyStale() const { return import_if_stale_; }
  const std::string &Name() const { return name_; }

 private:
  std::string Tag() const { return "[GridMG " + name_ + "] "; }
  // GRID_MG_DIAG_HMC: before the solves of this call, whether the hierarchy's fp32 operator holds
  // the field this solver was given (its last SetGauge) and still its own links and shared
  // fields, and the level-1 Galerkin defect against that operator (own) and, for the donor
  // (same mass as the hierarchy), against this solve's fp64 operator, with the fine operators'
  // mismatch. Collective: every rank computes, the boss prints.
  void DiagSolve(LinearOperatorBase<LatticeFermion> &linop, bool acted)
  {
    const bool same = !diag_fpU_.empty() && diag_fpU_ == H_.DiagImportFpU();
    const bool intact = H_.DiagLinksIntact();
    const bool shared = H_.DiagSharedCurrent();
    const RealD g_own = H_.Levels().CertifyLevel1();
    std::vector<RealD> vs = {-1.0, -1.0};
    std::vector<RealD> nn;
    if (donor_) {
      vs = H_.Levels().DiagVsOperatorD(linop);
      nn = H_.DiagNearNull();
    }
    if (nn.size() != 4) nn.assign(4, -1.0);
    if (H_.IsBoss())
      std::cout << GridLogMessage << Tag() << "MGDIAG solve call " << calls_ << " gen "
                << H_.Generation() << " action_this_call " << (acted ? GridMGParams::ActionName(H_.LastAction()) : "none")
                << " | opF holds import of gen " << H_.DiagImportGen() << ", the field of this solver's SetGauge "
                << (diag_fpU_.empty() ? "unknown" : (same ? "yes" : "NO")) << ", links_intact " << intact
                << ", shared_current " << shared << " | galerkin_own " << g_own
                << " galerkin_vs_solver " << vs[0] << " fine_mismatch " << vs[1]
                << " | nearnull fine " << nn[0] << " coarse " << nn[1] << " galerkin " << nn[2]
                << " lowdefect " << nn[3] << std::endl;
  }
  GridMGHierarchy::Bottom CoarsestLevel() const
  {
    return dense_ ? GridMGHierarchy::Bottom::Dense : GridMGHierarchy::Bottom::GCR;
  }

  // One Mpc solve, from a zero guess or (guess) from x as given, with its true-residual check.
  // No tier logic.
  SolveStats SolveOnce(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &b,
                       LatticeFermion &x, RealD bnorm2, bool guess)
  {
    SolveStats st;
    const double t0 = usecond();
    if (!guess) x = Zero();
    x.Checkerboard() = b.Checkerboard();
    // Grid's outer Krylov on the chain of this solver's coarsest level.
    st.iterations = H_.Levels().OuterSolve(linop, b, x, tol_, CoarsestLevel(), name_, guess);

    LatticeFermion r(b.Grid());
    r.Checkerboard() = b.Checkerboard();
    linop.Op(x, r);
    r = r - b;
    st.true_residual = std::sqrt(norm2(r) / bnorm2);
    st.seconds = (usecond() - t0) / 1.0e6;
    return st;
  }

  SolveStats Solve(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &b,
                   LatticeFermion &x, int which, bool guess)
  {
    const GridMGParams &p = H_.Params();
    const RealD bnorm2 = norm2(b);
    if (bnorm2 == 0.0) {  // a relative target on a zero source is never met
      x = Zero();
      x.Checkerboard() = b.Checkerboard();
      return SolveStats();
    }
    // GRID_MG_VERBOSE >= 2: the starting residual |b - Mpc x0| / |b| of a predicted guess.
    guess_res_[which - 1] = -1.0;
    if (guess && p.verbose >= 2) {
      LatticeFermion r(b.Grid());
      r.Checkerboard() = b.Checkerboard();
      linop.Op(x, r);
      r = b - r;
      guess_res_[which - 1] = std::sqrt(norm2(r) / bnorm2);
    }
    const long long fine0 = H_.Counts().fine, coarse0 = H_.Counts().coarse;
    SolveStats st = SolveOnce(linop, b, x, bnorm2, guess);
    Log(which, st, fine0, coarse0, "");

    if (st.iterations >= p.threshold_count) H_.NotePendingRebuild();

    const RealD bound = p.rsd_tol_factor * tol_;
    if (!(st.true_residual <= bound)) {
      std::cout << GridLogMessage << Tag() << "solve " << which << "/2 true residual "
                << st.true_residual << " > " << p.rsd_tol_factor << " x tol " << tol_
                << ": HARD-TIER rebuild and re-solve" << std::endl;
      const double seconds_before = st.seconds;
      H_.ForceRebuildNow();
      const long long fine1 = H_.Counts().fine, coarse1 = H_.Counts().coarse;
      st = SolveOnce(linop, b, x, bnorm2, false);
      st.seconds += seconds_before;
      st.rebuilt = true;
      Log(which, st, fine1, coarse1, " (re-solve after hard-tier rebuild)");
      if (!(st.true_residual <= bound)) {
        std::cout << GridLogError << Tag() << "solve " << which << "/2 still at true residual "
                  << st.true_residual << " > " << bound << " after a fresh hierarchy: ABORT"
                  << std::endl;
        GRID_ASSERT(0);
      }
    }
    return st;
  }

  // One line per Mpc solve (GRID_MG_VERBOSE >= 1). "op_applies fine N coarse M" counts the
  // operator applications of this solve's chain (fine = Mpc, coarse = level-1 operator; OpCounts,
  // mg_solvers.h), not V-cycles.
  void Log(int which, const SolveStats &st, long long fine0, long long coarse0,
           const char *suffix) const
  {
    if (H_.Params().verbose < 1) return;
    std::cout << GridLogMessage << Tag() << "solve " << which << "/2 iters " << st.iterations
              << " true_rel_residual " << st.true_residual << " tol " << tol_ << " seconds "
              << st.seconds << " gen " << H_.Generation() << " build " << H_.Builds()
              << " op_applies fine " << (H_.Counts().fine - fine0) << " coarse "
              << (H_.Counts().coarse - coarse0) << suffix
              << (dense_ ? " bottom dense" : " bottom gcr");
    // The predictor's share, on the call's first solve (the forecast precedes both).
    if (chrono_) {
      std::cout << " chrono " << chrono_used_ << "/" << chrono_->Depth() << " dropped "
                << (chrono_used_ ? chrono_->Dropped() : 0) << " forecast_s "
                << (which == 1 ? chrono_seconds_ : 0.0);
      if (guess_res_[which - 1] >= 0.0) std::cout << " guess_res " << guess_res_[which - 1];
    }
    std::cout << std::endl;
  }

  GridMGHierarchy &H_;
  RealD tol_;
  int cb_;
  std::string name_;
  bool donor_;
  bool dense_;                    // dense coarsest level (else GCR)
  bool import_if_stale_ = false;  // heatbath mode, ImportIfHierarchyStale()
  long long calls_ = 0;
  long long stale_imports_ = 0;
  SolveStats last_[2];
  GaugeFingerprint diag_fpU_;  // GRID_MG_DIAG_HMC: the U of this solver's last SetGauge
  // Chronological predictor (EnableChrono): history, the hierarchy's trajectory-end count it
  // belongs to, and the last call's vectors used and forecast seconds.
  std::unique_ptr<ChronoForecastHistory<LatticeFermionD, LatticeFermionF>> chrono_;
  long long chrono_ends_ = 0;
  int chrono_used_ = 0;
  double chrono_seconds_ = 0.0;
  RealD guess_res_[2] = {-1.0, -1.0};  // GRID_MG_VERBOSE >= 2, per solve of the last call
};

}  // namespace Grid
