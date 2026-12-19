/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/multishift_single_loop.h

    Copyright (C) 2026

    This program is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    This program is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License along
    with this program; if not, write to the Free Software Foundation, Inc.,
    51 Franklin Street, Fifth Floor, Boston, MA 02110-1301 USA.

    See the full license in the file "LICENSE" in the top level distribution directory
*************************************************************************************/
/*  END LEGAL */
#pragma once
// multishift_single_loop.h: multishift conjugate gradient for (A + sigma_s) x_s = b, s = 0..N-1,
// with every field of the iteration in single precision and every solution returned in double
// precision at a true residual |b - (A + sigma_s) x_s| / |b| <= tolerance_s, measured with the
// double-precision operator.
//
// The same recurrences as ConjugateGradientMultiShiftMixedPrec (one Krylov space for all shifts,
// the shifted residuals r_s = zeta_s r), with three differences:
//
//   1. The search directions and solution increments of all shifts are single-precision fields
//      (half the memory traffic of the per-shift updates, and no precision conversion around the
//      operator). Every ReliableUpdateFreq iterations the increments are added to double-precision
//      solutions and zeroed, so the solutions do not accumulate single-precision rounding, and the
//      residual of the lowest shift is replaced by its true residual from the double-precision
//      operator.
//
//   2. Only the lowest shift's residual can be corrected that way: the rounding of the
//      single-precision operator enters each shifted system differently, so the true residuals of
//      the shifted systems stop following their iterated ones at a level set by that rounding,
//      however long the loop runs. With StopAtSinglePrecFloor the loop therefore stops shift
//      s >= 1 at an iterated residual max(tolerance_s, sqrt(tolerance_s * epsilon_single)) and
//      ends once every shift s >= 1 has stopped, leaving the rest to step 3. Without it the loop
//      runs until every shift, the lowest included, has reached tolerance_s on the iterated
//      residual.
//
//   3. Refinement: for each shift the true residual is computed in double precision; while it is
//      above tolerance_s, a single-precision CG on (A + sigma_s) e = r reduces it to below the
//      target and e is added to the solution (defect correction), then the true residual is
//      computed again. The loop ends for a shift only on a double-precision residual at or below
//      tolerance_s.
//
// MultiShiftFunction supplies the shifts (poles) and tolerances; the poles must not be below
// poles[0]. The operator must be Hermitian positive definite (HermOp is used).
#include <Grid/Grid.h>
#include <Grid/algorithms/iterative/ConjugateGradientMultiShiftMixedPrec.h>

#include <array>
#include <cmath>
#include <limits>
#include <vector>

NAMESPACE_BEGIN(Grid);

template <class FieldD, class FieldF,
          typename std::enable_if<getPrecision<FieldD>::value == 2, int>::type = 0,
          typename std::enable_if<getPrecision<FieldF>::value == 1, int>::type = 0>
class MultiShiftSingleLoopCG {
 public:
  Integer MaxIterations;        // of the multishift loop
  Integer MaxRefineIterations;  // of one single-precision CG of the refinement
  int MaxRefinePasses;          // defect-correction passes per shift before giving up
  MultiShiftFunction shifts;
  GridBase *SinglePrecGrid;             // the grid of the single-precision fields
  LinearOperatorBase<FieldF> &Linop_f;  // single-precision operator
  int ReliableUpdateFreq;               // iterations between double-precision updates
  bool StopAtSinglePrecFloor;           // point 2 of the header notes

  // Filled by each call.
  Integer IterationsToComplete;                // multishift loop
  Integer RefineIterations;                    // single-precision CG iterations, all shifts
  int ShiftsRefined;                           // shifts that needed a correction
  std::vector<int> IterationsToCompleteShift;  // multishift iteration at which shift s stopped
  std::vector<RealD> LoopResidualShift;        // true residual of shift s after the loop
  std::vector<RealD> TrueResidualShift;        // true residual of shift s returned

  MultiShiftSingleLoopCG(Integer maxit, const MultiShiftFunction &_shifts, GridBase *_SinglePrecGrid,
                         LinearOperatorBase<FieldF> &_Linop_f, int _ReliableUpdateFreq,
                         bool _StopAtSinglePrecFloor)
      : MaxIterations(maxit),
        MaxRefineIterations(maxit),
        MaxRefinePasses(8),
        shifts(_shifts),
        SinglePrecGrid(_SinglePrecGrid),
        Linop_f(_Linop_f),
        ReliableUpdateFreq(_ReliableUpdateFreq),
        StopAtSinglePrecFloor(_StopAtSinglePrecFloor),
        IterationsToComplete(0),
        RefineIterations(0),
        ShiftsRefined(0),
        IterationsToCompleteShift(_shifts.order, 0),
        LoopResidualShift(_shifts.order, 0.0),
        TrueResidualShift(_shifts.order, 0.0)
  {
    GRID_ASSERT(ReliableUpdateFreq > 0);
  }

  void operator()(LinearOperatorBase<FieldD> &Linop_d, const FieldD &src_d, std::vector<FieldD> &psi_d)
  {
    GRID_TRACE("MultiShiftSingleLoopCG");
    typedef ConjugateGradientMultiShiftMixedPrecSupport::ShiftedLinop<FieldD> ShiftedLinopD;
    typedef ConjugateGradientMultiShiftMixedPrecSupport::ShiftedLinop<FieldF> ShiftedLinopF;

    GridBase *DoublePrecGrid = src_d.Grid();
    const int nshift = shifts.order;
    const std::vector<RealD> &mass(shifts.poles);
    const std::vector<RealD> &mresidual(shifts.tolerances);
    GRID_ASSERT((int)psi_d.size() == nshift);
    GRID_ASSERT((int)mass.size() == nshift);
    GRID_ASSERT((int)mresidual.size() == nshift);
    for (int s = 0; s < nshift; s++) GRID_ASSERT(mass[s] >= mass[0]);

    const int cb = src_d.Checkerboard();
    const RealD ssq = norm2(src_d);
    IterationsToComplete = 0;
    RefineIterations = 0;
    ShiftsRefined = 0;

    // A zero source has the zero solution for every shift.
    if (ssq == 0.) {
      for (int s = 0; s < nshift; s++) {
        psi_d[s] = Zero();
        psi_d[s].Checkerboard() = cb;
        IterationsToCompleteShift[s] = 0;
        LoopResidualShift[s] = 0.;
        TrueResidualShift[s] = 0.;
      }
      return;
    }

    precisionChangeWorkspace pc_wk_s_to_d(DoublePrecGrid, SinglePrecGrid);
    precisionChangeWorkspace pc_wk_d_to_s(SinglePrecGrid, DoublePrecGrid);

    // Stopping thresholds on the squared residual: rsq for the returned solution, rsq_loop for the
    // iterated residual inside the multishift loop.
    const RealD eps_f = std::numeric_limits<RealF>::epsilon();
    std::vector<RealD> rsq(nshift), rsq_loop(nshift);
    for (int s = 0; s < nshift; s++) {
      RealD tol_loop = mresidual[s];
      if (StopAtSinglePrecFloor) tol_loop = std::max(mresidual[s], std::sqrt(mresidual[s] * eps_f));
      rsq[s] = ssq * mresidual[s] * mresidual[s];
      rsq_loop[s] = ssq * tol_loop * tol_loop;
    }

    FieldD r_d(DoublePrecGrid);
    FieldD tmp_d(DoublePrecGrid);
    FieldF r_f(SinglePrecGrid);
    FieldF mmp_f(SinglePrecGrid);
    std::vector<FieldF> ps_f(nshift, SinglePrecGrid);   // search directions
    std::vector<FieldF> psi_f(nshift, SinglePrecGrid);  // solution increments since the last update

    std::vector<RealD> bs(nshift);
    std::vector<std::array<RealD, 2>> z(nshift);
    std::vector<int> converged(nshift, 0);

    GridStopWatch LoopTimer, MatrixTimer, LinalgTimer, UpdateTimer, RefineTimer;
    LoopTimer.Start();

    // Start: zero guess, so the residual and every search direction are the source.
    precisionChange(r_f, src_d, pc_wk_d_to_s);
    for (int s = 0; s < nshift; s++) {
      ps_f[s] = r_f;
      psi_d[s] = Zero();
      psi_d[s].Checkerboard() = cb;
    }

    RealD a, b, bp, c, cp, d;
    cp = ssq;
    MatrixTimer.Start();
    Linop_f.HermOp(ps_f[0], mmp_f);
    MatrixTimer.Stop();
    LinalgTimer.Start();
    d = real(innerProduct(ps_f[0], mmp_f)) + mass[0] * norm2(ps_f[0]);
    axpy(mmp_f, mass[0], ps_f[0], mmp_f);  // mmp = (A + sigma_0) p
    b = -cp / d;

    int iz = 0;
    z[0][1 - iz] = 1.0;
    z[0][iz] = 1.0;
    bs[0] = b;
    for (int s = 1; s < nshift; s++) {
      z[s][1 - iz] = 1.0;
      z[s][iz] = 1.0 / (1.0 - b * (mass[s] - mass[0]));
      bs[s] = b * z[s][iz];
    }
    // The first increments use the source, which r_f still holds.
    for (int s = 0; s < nshift; s++) axpby(psi_f[s], 0., -bs[s], r_f, r_f);
    c = axpy_norm(r_f, b, mmp_f, r_f);
    LinalgTimer.Stop();

    // Add the increments of shift s to its double-precision solution and zero them.
    auto flush = [&](int s) {
      precisionChange(tmp_d, psi_f[s], pc_wk_s_to_d);
      axpy(psi_d[s], 1.0, tmp_d, psi_d[s]);
      psi_f[s] = Zero();
    };

    int k;
    bool done = false;
    for (k = 1; k <= MaxIterations && !done; k++) {
      a = c / cp;
      LinalgTimer.Start();
      axpy(ps_f[0], a, ps_f[0], r_f);
      for (int s = 1; s < nshift; s++) {
        if (!converged[s]) {
          RealD as = a * z[s][iz] * bs[s] / (z[s][1 - iz] * b);
          axpby(ps_f[s], z[s][iz], as, r_f, ps_f[s]);
        }
      }
      LinalgTimer.Stop();

      cp = c;
      MatrixTimer.Start();
      Linop_f.HermOp(ps_f[0], mmp_f);
      MatrixTimer.Stop();

      LinalgTimer.Start();
      d = real(innerProduct(ps_f[0], mmp_f)) + mass[0] * norm2(ps_f[0]);
      axpy(mmp_f, mass[0], ps_f[0], mmp_f);

      bp = b;
      b = -cp / d;

      // Toggle the recurrence history.
      bs[0] = b;
      iz = 1 - iz;
      for (int s = 1; s < nshift; s++) {
        if (!converged[s]) {
          RealD z0 = z[s][1 - iz];
          RealD z1 = z[s][iz];
          z[s][iz] = z0 * z1 * bp / (b * a * (z1 - z0) + z1 * bp * (1 - (mass[s] - mass[0]) * b));
          bs[s] = b * z[s][iz] / z0;
        }
      }

      for (int s = 0; s < nshift; s++) {
        if (!converged[s]) axpy(psi_f[s], -bs[s], ps_f[s], psi_f[s]);
      }
      c = axpy_norm(r_f, b, mmp_f, r_f);
      LinalgTimer.Stop();

      if (k % ReliableUpdateFreq == 0) {
        UpdateTimer.Start();
        for (int s = 0; s < nshift; s++) {
          if (!converged[s]) flush(s);
        }
        // True residual of the lowest shift replaces the iterated one (while that shift is still
        // being updated: afterwards its solution, and so its true residual, no longer changes).
        if (!converged[0]) {
          Linop_d.HermOp(psi_d[0], tmp_d);
          axpy(tmp_d, mass[0], psi_d[0], tmp_d);
          c = axpy_norm(r_d, -1.0, tmp_d, src_d);
          precisionChange(r_f, r_d, pc_wk_d_to_s);
        }
        UpdateTimer.Stop();
      }

      // A shift stops once its iterated residual zeta_s^2 |r|^2 is below its loop threshold.
      int n_open_shifted = 0;
      for (int s = 0; s < nshift; s++) {
        if (converged[s]) continue;
        IterationsToCompleteShift[s] = k;
        RealD css = c * z[s][iz] * z[s][iz];
        if (css < rsq_loop[s]) {
          converged[s] = 1;
          UpdateTimer.Start();
          flush(s);
          UpdateTimer.Stop();
        } else if (s > 0) {
          n_open_shifted++;
        }
      }
      if (StopAtSinglePrecFloor && nshift > 1) {
        done = (n_open_shifted == 0);
      } else {
        done = (n_open_shifted == 0) && converged[0];
      }
    }
    IterationsToComplete = k - 1;
    if (!done) {
      std::cout << GridLogError << "MultiShiftSingleLoopCG: the multishift loop did not converge in "
                << MaxIterations << " iterations" << std::endl;
      const bool multishift_loop_converged = false;
      GRID_ASSERT(multishift_loop_converged);
    }
    for (int s = 0; s < nshift; s++) {
      if (!converged[s]) flush(s);
    }
    LoopTimer.Stop();

    // Refinement: every shift leaves with a double-precision residual at or below its tolerance.
    RefineTimer.Start();
    FieldF x_f(SinglePrecGrid);
    ConjugateGradient<FieldF> CG_f(1.0, MaxRefineIterations, false);
    for (int s = 0; s < nshift; s++) {
      ShiftedLinopD Linop_shift_d(Linop_d, mass[s]);
      ShiftedLinopF Linop_shift_f(Linop_f, mass[s]);
      bool corrected = false;
      for (int pass = 0;; pass++) {
        Linop_shift_d.HermOp(psi_d[s], tmp_d);
        RealD rn = axpy_norm(r_d, -1.0, tmp_d, src_d);
        TrueResidualShift[s] = std::sqrt(rn / ssq);
        if (pass == 0) LoopResidualShift[s] = TrueResidualShift[s];
        if (rn <= rsq[s]) break;
        if (pass == MaxRefinePasses) {
          std::cout << GridLogError << "MultiShiftSingleLoopCG: shift " << s << " true residual "
                    << TrueResidualShift[s] << " above " << mresidual[s] << " after " << pass
                    << " corrections" << std::endl;
          const bool refinement_converged = false;
          GRID_ASSERT(refinement_converged);
        }
        // Solve for the correction to half the squared target, so that one pass normally suffices.
        precisionChange(r_f, r_d, pc_wk_d_to_s);
        x_f = Zero();
        x_f.Checkerboard() = cb;
        CG_f.Tolerance = std::sqrt(0.5 * rsq[s] / rn);
        CG_f(Linop_shift_f, r_f, x_f);
        RefineIterations += CG_f.IterationsToComplete;
        precisionChange(tmp_d, x_f, pc_wk_s_to_d);
        axpy(psi_d[s], 1.0, tmp_d, psi_d[s]);
        corrected = true;
      }
      if (corrected) ShiftsRefined++;
    }
    RefineTimer.Stop();

    for (int s = 0; s < nshift; s++) {
      std::cout << GridLogMessage << "MultiShiftSingleLoopCG: shift " << s << " stopped at iteration "
                << IterationsToCompleteShift[s] << " true residual " << LoopResidualShift[s]
                << " returned " << TrueResidualShift[s] << " target " << mresidual[s] << std::endl;
    }
    std::cout << GridLogMessage << "MultiShiftSingleLoopCG: " << nshift << " shifts, loop "
              << IterationsToComplete << " iterations " << LoopTimer.Elapsed() << " (matrix "
              << MatrixTimer.Elapsed() << " linalg " << LinalgTimer.Elapsed() << " updates "
              << UpdateTimer.Elapsed() << "), refinement of " << ShiftsRefined << " shifts "
              << RefineIterations << " iterations " << RefineTimer.Elapsed() << std::endl;
  }
};

NAMESPACE_END(Grid);
