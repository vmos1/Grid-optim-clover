/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/algorithms/iterative/CommunicationAvoidingGCR.h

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
#ifndef GRID_COMMUNICATION_AVOIDING_GCR_H
#define GRID_COMMUNICATION_AVOIDING_GCR_H

NAMESPACE_BEGIN(Grid);

///////////////////////////////////////////////////////////////////////////////////////////////////
// s-step (communication-avoiding) minimal residual over a Krylov space, for the coarse levels
// of a multigrid, where global sums rather than arithmetic set the cost of a step.
//
// One cycle from the current x (zero, or r = b - A x at the cost of one more application):
//
//   v_0 = r,  v_k = A v_{k-1}  (k = 1..s)        s applications, no global sum
//   min_c | v_0 - sum_k c_k v_k |                normal equations G c = h with
//       G_ik = <v_i, v_k>,  h_i = <v_i, v_0>     ONE global sum of s(s+3)/2 + 1 numbers
//   x += sum_k c_k v_{k-1}
//
// In exact arithmetic this is the iterate of full GCR(s) (window >= s) or GMRES(s) from the same
// start after s steps; GCR makes one to four global sums per step for it. The monomial basis
// is not orthogonalised, so s should stay small: the condition number of G grows with s. G is
// solved through its eigendecomposition, eigenvalues below `cutoff` times the largest dropped.
// With a tolerance (SetTolerance), the same sums give the minimal-residual iterate after every
// k <= s steps (the leading k x k block of G), and the cycle keeps the first k whose projected
// residual is below tolerance * |v_0|: the iterate a GCR stopping on that test would return.
// No preconditioner: every call runs `cycles` cycles (a coarsest-level solve or a smoother).
// LastReduction() and LastSteps() describe the last cycle, from the projected system (no extra
// sum); the s applications are made whatever k is kept.
///////////////////////////////////////////////////////////////////////////////////////////////////
template<class Field>
class CommunicationAvoidingGCR : public LinearFunction<Field> {
public:
  using LinearFunction<Field>::operator();

  CommunicationAvoidingGCR(LinearOperatorBase<Field> &_Linop, int _s, int _cycles = 1,
                           RealD _cutoff = 1.0e-12)
    : Linop(_Linop), s(_s), cycles(_cycles), cutoff(_cutoff)
  {
    GRID_ASSERT(s >= 1);
    GRID_ASSERT(cycles >= 1);
  }

  void Name(std::string _name) { name = _name; trace_cycle = name + " CAGCR_cycle"; }
  void SetZeroGuess(int z) { ZeroGuess = z; }
  void SetTolerance(RealD tol) { Tolerance = tol; }  // 0 (default): always s steps
  RealD LastReduction() const { return last_reduction; }
  int LastSteps() const { return last_steps; }

  void operator()(const Field &src, Field &psi)
  {
    GridBase *grid = src.Grid();
    EnsureWork(grid);
    psi.Checkerboard() = src.Checkerboard();
    last_reduction = 1.0;
    for (int cyc = 0; cyc < cycles; cyc++) {
      GRID_TRACE(trace_cycle.c_str());
      // v_0 = residual of the current psi
      if (ZeroGuess && cyc == 0) {
        psi = Zero();
        psi.Checkerboard() = src.Checkerboard();
        v[0] = src;
      } else {
        Linop.Op(psi, v[1]);
        v[0] = src - v[1];
      }
      v[0].Checkerboard() = src.Checkerboard();

      // the Krylov basis: s applications, no global sum
      for (int k = 1; k <= s; k++) Linop.Op(v[k - 1], v[k]);

      // every inner product of the cycle, local, then one global sum
      std::vector<ComplexD> all;
      all.reserve(s * (s + 3) / 2 + 1);
      std::vector<ComplexD> part;
      std::vector<const Field *> left;
      for (int j = 1; j <= s; j++) {
        left.clear();
        for (int i = 1; i <= j; i++) left.push_back(&v[i]);
        rankInnerProductMulti(part, left, v[j]);  // <v_i, v_j>, i <= j
        all.insert(all.end(), part.begin(), part.end());
      }
      left.clear();
      for (int i = 1; i <= s; i++) left.push_back(&v[i]);
      left.push_back(&v[0]);
      rankInnerProductMulti(part, left, v[0]);    // <v_i, v_0>, then |v_0|^2
      all.insert(all.end(), part.begin(), part.end());
      grid->GlobalSumVector(&all[0], (int)all.size());

      Eigen::MatrixXcd G(s, s);
      Eigen::VectorXcd h(s);
      int idx = 0;
      for (int j = 0; j < s; j++) {
        for (int i = 0; i <= j; i++) {
          G(i, j) = std::complex<double>(all[idx].real(), all[idx].imag());
          G(j, i) = std::conj(G(i, j));
          idx++;
        }
      }
      for (int i = 0; i < s; i++, idx++) h(i) = std::complex<double>(all[idx].real(), all[idx].imag());
      const RealD r0sq = all[idx].real();
      if (r0sq == 0.0) {
        last_reduction = 0.0;
        return;
      }

      // the minimal-residual iterate after k steps, k = 1..s; keep the first that meets the
      // tolerance (or k = s)
      Eigen::VectorXcd c;
      RealD rnsq = r0sq;
      int k = Tolerance > 0.0 ? 1 : s;
      for (; k <= s; k++) {
        c = SolveProjected(G.topLeftCorner(k, k), h.head(k));
        // |r_new|^2 = |v_0|^2 - h^dag c for the solved projected system
        rnsq = r0sq - (h.head(k).adjoint() * c)(0, 0).real();
        if (rnsq < 0.0) rnsq = 0.0;
        if (rnsq <= Tolerance * Tolerance * r0sq) break;
      }
      if (k > s) k = s;
      last_steps = k;
      last_reduction = std::sqrt(rnsq / r0sq);

      for (int j = 1; j <= k; j++)
        axpy(psi, ComplexD(c(j - 1).real(), c(j - 1).imag()), v[j - 1], psi);
    }
  }

private:
  // c with G c = h, G Hermitian, through its eigendecomposition (eigenvalues below cutoff
  // times the largest dropped)
  Eigen::VectorXcd SolveProjected(const Eigen::MatrixXcd &G, const Eigen::VectorXcd &h) const
  {
    const int n = (int)h.size();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(G);
    const Eigen::VectorXd &lambda = eig.eigenvalues();  // ascending
    const RealD lmax = lambda(n - 1);
    Eigen::VectorXcd y = eig.eigenvectors().adjoint() * h;
    for (int i = 0; i < n; i++) {
      if (lmax > 0.0 && lambda(i) > cutoff * lmax) y(i) /= lambda(i);
      else y(i) = 0.0;
    }
    return eig.eigenvectors() * y;
  }

  void EnsureWork(GridBase *grid)
  {
    if (work_grid == grid && (int)v.size() == s + 1) return;
    v.clear();
    v.reserve(s + 1);
    for (int k = 0; k <= s; k++) v.emplace_back(grid);
    work_grid = grid;
  }

  LinearOperatorBase<Field> &Linop;
  int s;
  int cycles;
  RealD cutoff;
  int ZeroGuess = 0;
  RealD Tolerance = 0.0;
  RealD last_reduction = 1.0;
  int last_steps = 0;
  std::string name = "CAGCR";
  std::string trace_cycle = "CAGCR_cycle";
  std::vector<Field> v;  // the Krylov basis v_0 .. v_s, kept between calls
  GridBase *work_grid = nullptr;
};

NAMESPACE_END(Grid);
#endif
