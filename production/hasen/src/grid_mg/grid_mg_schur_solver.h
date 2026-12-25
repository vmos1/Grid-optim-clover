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
// from a zero guess, preconditioned by the shared GridMGHierarchy's fp32 chain on the dense, GCR
// or even-odd GCR coarsest level, as this solver was built (GridMGLevels::OuterSolve). Correctness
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
// GRID_MG_OUTER_FP32=1 (OuterCyclesInFP32): the GCR cycles of each solve run in fp32 on an fp32
// operator at linop's own mass, rewritten from linop's operator at the start of every call
// (outer_operator_fp32.h), with the residual recomputed on linop in fp64 at every restart
// (GridMGLevels::OuterSolveF). The true-residual check and both tiers are unchanged.

#pragma once

#include <Grid/Grid.h>

#include "grid_mg_hierarchy.h"
#include "mg_solvers.h"
#include "outer_operator_fp32.h"
#include "rung_solver_base.h"

#include <cmath>
#include <memory>
#include <string>

namespace Grid {

class GridMGSchurSolver : public RungSolverBase {
 public:
  using OperatorFunction<LatticeFermion>::operator();
  typedef GridMGHierarchy::Bottom Bottom;

  struct SolveStats {
    int iterations = 0;       // outer PGCR steps (all restart cycles)
    RealD true_residual = 0;  // |linop.Op(x) - b| / |b|, fp64
    double seconds = 0.0;     // solve + residual check (+ a hard-tier rebuild and re-solve)
    bool rebuilt = false;     // the hard tier fired on this solve
    int smoother_window = 0;  // the fine smoother's orthogonalisation window
    GridMGLevels::OuterStatsF outer;  // OuterCyclesInFP32 only
  };

  // donor: this rung's SetGauge forwards to the hierarchy. Sharing rungs pass false: within a
  // force evaluation the gauge is the same object, so the donor's import is exact for them too.
  // bottom: precondition with the chain on this coarsest-level solve; the hierarchy must carry it.
  GridMGSchurSolver(GridMGHierarchy &H, RealD tol, int cb, std::string name, bool donor,
                    Bottom bottom = Bottom::GCR)
      : H_(H), tol_(tol), cb_(cb), name_(std::move(name)), donor_(donor), bottom_(bottom)
  {
    GRID_ASSERT(cb_ == Even || cb_ == Odd);
    if (H_.Checkerboard() != cb_) {
      std::cout << GridLogError << Tag() << "checkerboard " << cb_
                << " differs from the hierarchy's " << H_.Checkerboard() << std::endl;
      GRID_ASSERT(0);
    }
    GRID_ASSERT(tol_ > 0.0);
    if (!H_.HasBottom(bottom_)) {
      std::cout << GridLogError << Tag() << GridMGLevels::BottomName(bottom_)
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

  // GRID_MG_OUTER_FP32: run the outer GCR cycles in fp32 on opF, an fp32 operator with the mass
  // of the operator this solver is called on. Its odd-odd Schur operator is rewritten from that
  // fp64 operator by every call, so opF needs no gauge import for it; any other user of opF
  // must import before use, as with every shared operator (outer_operator_fp32.h).
  void OuterCyclesInFP32(GridMGHierarchy::WCF_f &opF)
  {
    outerF_.reset(new OuterOperatorFP32(opF, cb_));
  }
  const OuterOperatorFP32 *OuterOperator() const { return outerF_.get(); }

  // This solver's fine smoother keeps every step orthogonal to all the ones before it, where the
  // hierarchy's own setting is a shorter window (GRID_MG_SMOOTHER_MMAX). A stronger smoother per
  // operator application: it pays at masses away from the hierarchy's, and not at all far away.
  // It also needs a setup that fits the gauge field. As the field moves on, its iteration count
  // rises faster than the short window's and overtakes it. So with growth > 0, a solve that takes
  // more than growth times the iterations of the first solve after a setup action (a build,
  // refresh or recoarsen) is the last one with the full window until the next action. growth = 0
  // keeps the full window throughout.
  void FullSmootherWindow(RealD growth)
  {
    GRID_ASSERT(growth == 0.0 || growth >= 1.0);
    smoother_window_ = H_.Params().smoother_nstep;
    smoother_growth_ = growth;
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
    if (outerF_) outerF_->CopyFrom(linop);

    Gamma G5(Gamma::Algebra::Gamma5);
    GridBase *grid = src.Grid();

    // y = g5 Mpc^-1 (g5 src)
    LatticeFermion b1(grid);
    b1 = G5 * src;
    b1.Checkerboard() = cb_;
    LatticeFermion y(grid);
    y.Checkerboard() = cb_;
    last_[0] = Solve(linop, b1, y, 1);

    // sol = Mpc^-1 y
    LatticeFermion b2(grid);
    b2 = G5 * y;
    b2.Checkerboard() = cb_;
    sol.Checkerboard() = cb_;
    last_[1] = Solve(linop, b2, sol, 2);
    sol.Checkerboard() = cb_;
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

  // FullSmootherWindow(growth): the window of the next solve, 0 = the hierarchy's setting. A setup
  // action since the last solve starts afresh.
  int NextSmootherWindow()
  {
    if (smoother_window_ == 0) return 0;
    if (H_.Actions() != smoother_action_) {
      smoother_action_ = H_.Actions();
      fresh_iterations_ = 0;
      smoother_aged_ = false;
    }
    return smoother_aged_ ? 0 : smoother_window_;
  }
  // After a solve with the full window: has the iteration count outgrown the fresh one?
  void NoteSmootherIterations(int iterations)
  {
    if (fresh_iterations_ == 0) fresh_iterations_ = iterations;
    else if (smoother_growth_ > 0.0 && iterations > smoother_growth_ * fresh_iterations_)
      smoother_aged_ = true;
  }

  // One Mpc solve from a zero guess with its true-residual check. No tier logic.
  SolveStats SolveOnce(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &b,
                       LatticeFermion &x, RealD bnorm2)
  {
    SolveStats st;
    const double t0 = usecond();
    x = Zero();
    x.Checkerboard() = b.Checkerboard();
    const int window = NextSmootherWindow();
    st.smoother_window = window > 0 ? window : H_.Params().smoother_mmax;
    H_.Levels().SetSmootherWindow(bottom_, window);
    // Grid's outer Krylov on the chain of this solver's coarsest level.
    if (outerF_) {
      st.outer = H_.Levels().OuterSolveF(linop, outerF_->Linop(), b, x, tol_, bottom_, name_);
      st.iterations = st.outer.iterations;
    } else {
      st.iterations = H_.Levels().OuterSolve(linop, b, x, tol_, bottom_, name_);
    }
    if (window > 0) NoteSmootherIterations(st.iterations);

    LatticeFermion r(b.Grid());
    r.Checkerboard() = b.Checkerboard();
    linop.Op(x, r);
    r = r - b;
    st.true_residual = std::sqrt(norm2(r) / bnorm2);
    st.seconds = (usecond() - t0) / 1.0e6;
    return st;
  }

  SolveStats Solve(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &b,
                   LatticeFermion &x, int which)
  {
    const GridMGParams &p = H_.Params();
    const RealD bnorm2 = norm2(b);
    if (bnorm2 == 0.0) {  // a relative target on a zero source is never met
      x = Zero();
      x.Checkerboard() = b.Checkerboard();
      return SolveStats();
    }
    const long long fine0 = H_.Counts().fine, coarse0 = H_.Counts().coarse;
    SolveStats st = SolveOnce(linop, b, x, bnorm2);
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
      st = SolveOnce(linop, b, x, bnorm2);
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
    // Fused-reduction GCR only (so a default line is unchanged): re-measured steps since build.
    std::string fb;
    if (H_.Params().gcr_reduce == 2)
      fb = " gcr_fallbacks " + std::to_string(H_.ReductionFallbacks());
    if (smoother_window_ > 0) fb += " smoother_window " + std::to_string(st.smoother_window);
    // fp32 outer cycles only: the fp64 residual updates, the largest ratio of such a residual to
    // the one its fp32 cycle ended on (1 = the operators agree), and the seconds this call's
    // copy of the fp64 operator took (once per call, for both solves).
    if (outerF_) {
      std::ostringstream os;
      os << " fp64_updates " << st.outer.fp64_updates << " fp64_over_fp32 " << st.outer.worst_ratio
         << " op_copy_s " << outerF_->LastSeconds() << " link_writes " << outerF_->LinkWrites()
         << (st.outer.fp64_fallback ? " FP64_FALLBACK" : "");
      fb += os.str();
    }
    std::cout << GridLogMessage << Tag() << "solve " << which << "/2 iters " << st.iterations
              << " true_rel_residual " << st.true_residual << " tol " << tol_ << " seconds "
              << st.seconds << " gen " << H_.Generation() << " build " << H_.Builds()
              << " op_applies fine " << (H_.Counts().fine - fine0) << " coarse "
              << (H_.Counts().coarse - coarse0) << suffix
              << " bottom " << GridMGLevels::BottomName(bottom_) << fb << std::endl;
  }

  GridMGHierarchy &H_;
  RealD tol_;
  int cb_;
  std::string name_;
  bool donor_;
  Bottom bottom_;                 // the coarsest level of this solver's chain
  int smoother_window_ = 0;       // FullSmootherWindow(); 0 = the hierarchy's setting
  RealD smoother_growth_ = 0.0;   // its growth
  int smoother_action_ = -1;      // the hierarchy's action count that these two belong to:
  int fresh_iterations_ = 0;      //   iterations of the first full-window solve, 0 = none yet
  bool smoother_aged_ = false;    //   a later one took more than growth times as many
  std::unique_ptr<OuterOperatorFP32> outerF_;  // GRID_MG_OUTER_FP32: null = fp64 outer cycles
  bool import_if_stale_ = false;  // heatbath mode, ImportIfHierarchyStale()
  long long calls_ = 0;
  long long stale_imports_ = 0;
  SolveStats last_[2];
  GaugeFingerprint diag_fpU_;  // GRID_MG_DIAG_HMC: the U of this solver's last SetGauge
};

}  // namespace Grid
