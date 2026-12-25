#pragma once
// last_solution_rung_solver.h
//
// LastSolutionRungSolver: a RungSolverBase around another one that keeps its last solution and
// returns it when the next call asks for the same solve again (HASEN_GRID_REUSE_SOLUTION=1,
// driver gen_qcd_hasenbusch_tune_compact_schur.cc).
//
// WHY: one rung solver serves both the action and the force of a ratio rung, on the same
// operator, at the same tolerance, from a zero guess. In a trajectory the first force is
// evaluated on the gauge field and pseudofermion of the initial action, and the final action on
// those of the last force, so two of its solves repeat the one before them. The solvers are
// deterministic: the repeated solve gives the same bits, and returning the kept solution leaves
// the trajectory unchanged. The one exception is a multigrid setup action (a refresh or rebuild)
// that falls due between the two solves: without the reuse the second solve would run on the new
// setup and differ within the solver tolerance; with it the setup action waits for the next
// solve that is done.
//
// WHEN the solution is reused: all of
//   - no NewPseudofermion() since it was computed (the action wrapper calls it in refresh()),
//   - the gauge field of the last SetGauge() has the fingerprint of the one it was computed on
//     (gauge_fingerprint.h: equal only for the same field),
//   - the source has exactly the same norm. The source depends on the gauge field and the
//     pseudofermion alone, so this only guards against a caller that uses the solver otherwise.
// SetGauge() is always forwarded, so state shared with other rungs (the multigrid's gauge field
// and its setup schedule) is the same with and without the reuse.
//
// Cost: one half-lattice fermion per rung, and per SetGauge() one trace sum of the gauge field.

#include <Grid/Grid.h>

#include "gauge_fingerprint.h"
#include "rung_solver_base.h"

#include <memory>
#include <string>

namespace Grid {

class LastSolutionRungSolver : public RungSolverBase {
 public:
  using OperatorFunction<LatticeFermion>::operator();

  LastSolutionRungSolver(RungSolverBase &solver, std::string name)
      : solver_(solver), name_(std::move(name))
  {
  }

  void SetGauge(const LatticeGaugeField &U) override
  {
    gauge_ = GaugeTraceFingerprint(U);
    solver_.SetGauge(U);
  }

  void NewPseudofermion() override
  {
    kept_ = false;
    solver_.NewPseudofermion();
  }

  // sol = (linop^dag linop)^-1 src; the start guess in sol must be zero, as the actions pass it.
  void operator()(LinearOperatorBase<LatticeFermion> &linop, const LatticeFermion &src,
                  LatticeFermion &sol) override
  {
    const RealD source_norm2 = norm2(src);
    if (kept_ && !gauge_.empty() && gauge_ == kept_gauge_ && source_norm2 == kept_source_norm2_ &&
        src.Grid() == solution_->Grid() && src.Checkerboard() == solution_->Checkerboard()) {
      sol = *solution_;
      ++reused_;
      std::cout << GridLogMessage << "[LastSolution " << name_
                << "] same gauge field and source as the last solve: solution reused (" << reused_
                << " so far, " << solved_ << " solved)" << std::endl;
      return;
    }
    kept_ = false;
    solver_(linop, src, sol);
    ++solved_;
    if (!solution_ || solution_->Grid() != sol.Grid())
      solution_.reset(new LatticeFermion(sol.Grid()));
    *solution_ = sol;
    kept_gauge_ = gauge_;
    kept_source_norm2_ = source_norm2;
    kept_ = true;
  }

  long long Reused() const { return reused_; }
  long long Solved() const { return solved_; }

 private:
  RungSolverBase &solver_;
  std::string name_;
  GaugeFingerprint gauge_;                    // of the last SetGauge
  bool kept_ = false;                         // solution_ is valid for the two keys below
  GaugeFingerprint kept_gauge_;
  RealD kept_source_norm2_ = 0.0;
  std::unique_ptr<LatticeFermion> solution_;  // allocated at the first solve
  long long reused_ = 0, solved_ = 0;
};

}  // namespace Grid
