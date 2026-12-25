#pragma once
// rung_solver_base.h
//
// Common interface for a rung solver that fills a TwoFlavourSchurCloverRatioAction's
// DerivativeSolver/ActionSolver slots, its HeatbathSolver slot, or both (the wrappers in
// ratio_action_rung_solver.h), and keeps state that depends on the gauge field: the Grid
// multigrid's fp32 operator and hierarchy (GridMGSchurSolver, grid_mg_schur_solver.h) or the
// fp32 operator of a mixed-precision CG (MixedPrecCGRungSolver, mixed_cg_rung_solver.h).
// SetGauge() is not part of Grid's OperatorFunction interface, so this adds it as a virtual,
// letting the action wrappers hold any such solver behind one reference without a template
// parameter.

#include <Grid/Grid.h>
#include <Grid/algorithms/LinearOperator.h>

namespace Grid {

class RungSolverBase : public OperatorFunction<LatticeFermion> {
 public:
  virtual void SetGauge(const LatticeGaugeField &U) = 0;
  // The rung drew a new pseudofermion: anything kept from a solve on the old one is void.
  virtual void NewPseudofermion() {}
  virtual ~RungSolverBase() = default;
};

}  // namespace Grid
