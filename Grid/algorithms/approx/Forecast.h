/*************************************************************************************

Grid physics library, www.github.com/paboyle/Grid

Source file: ./lib/algorithms/approx/Forecast.h

Copyright (C) 2015

Author: Peter Boyle <paboyle@ph.ed.ac.uk>
Author: paboyle <paboyle@ph.ed.ac.uk>
Author: David Murphy <dmurphy@phys.columbia.edu>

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

#ifndef INCLUDED_FORECAST_H
#define INCLUDED_FORECAST_H

NAMESPACE_BEGIN(Grid);

// Abstract base class.
// Takes a matrix (Mat), a source (phi), and a vector of Fields (chi)
// and returns a forecasted solution to the system D*psi = phi (psi).
template<class Matrix, class Field>
class Forecast
{
public:
  virtual Field operator()(Matrix &Mat, const Field& phi, const std::vector<Field>& chi) = 0;
};

// Implementation of Brower et al.'s chronological inverter (arXiv:hep-lat/9509012),
// used to forecast solutions across poles of the EOFA heatbath.
//
// Modified from CPS (cps_pp/src/util/dirac_op/d_op_base/comsrc/minresext.C)
template<class Matrix, class Field>
class ChronoForecast : public Forecast<Matrix,Field>
{
public:
  Field operator()(Matrix &Mat, const Field& phi, const std::vector<Field>& prev_solns)
  {
    int degree = prev_solns.size();
    Field chi(phi); // forecasted solution

    // Trivial cases
    if(degree == 0){ chi = Zero(); return chi; }
    else if(degree == 1){ return prev_solns[0]; }

    //    RealD dot;
    ComplexD xp;
    Field r(phi); // residual
    Field Mv(phi);
    std::vector<Field> v(prev_solns); // orthonormalized previous solutions
    std::vector<Field> MdagMv(degree,phi);

    // Array to hold the matrix elements
    std::vector<std::vector<ComplexD>> G(degree, std::vector<ComplexD>(degree));

    // Solution and source vectors
    std::vector<ComplexD> a(degree);
    std::vector<ComplexD> b(degree);

    // Orthonormalize the vector basis
    for(int i=0; i<degree; i++){
      v[i] *= 1.0/std::sqrt(norm2(v[i]));
      for(int j=i+1; j<degree; j++){ v[j] -= innerProduct(v[i],v[j]) * v[i]; }
    }

    // Perform sparse matrix multiplication and construct rhs
    for(int i=0; i<degree; i++){
      b[i] = innerProduct(v[i],phi);
      Mat.M(v[i],Mv);
      Mat.Mdag(Mv,MdagMv[i]);
      G[i][i] = innerProduct(v[i],MdagMv[i]);
    }

    // Construct the matrix
    for(int j=0; j<degree; j++){
      for(int k=j+1; k<degree; k++){
	G[j][k] = innerProduct(v[j],MdagMv[k]);
	G[k][j] = conjugate(G[j][k]);
      }}

    // Gauss-Jordan elimination with partial pivoting
    for(int i=0; i<degree; i++){

      // Perform partial pivoting
      int k = i;
      for(int j=i+1; j<degree; j++){ if(abs(G[j][j]) > abs(G[k][k])){ k = j; } }
      if(k != i){
	xp = b[k];
	b[k] = b[i];
	b[i] = xp;
	for(int j=0; j<degree; j++){
	  xp = G[k][j];
	  G[k][j] = G[i][j];
	  G[i][j] = xp;
	}
      }

      // Convert matrix to upper triangular form
      for(int j=i+1; j<degree; j++){
	xp = G[j][i]/G[i][i];
	b[j] -= xp * b[i];
	for(int k=0; k<degree; k++){ G[j][k] -= xp*G[i][k]; }
      }
    }

    // Use Gaussian elimination to solve equations and calculate initial guess
    chi = Zero();
    r = phi;
    for(int i=degree-1; i>=0; i--){
      a[i] = 0.0;
      for(int j=i+1; j<degree; j++){ a[i] += G[i][j] * a[j]; }
      a[i] = (b[i]-a[i])/G[i][i];
      chi += a[i]*v[i];
      r -= a[i]*MdagMv[i];
    }

    RealD true_r(0.0);
    ComplexD tmp;
    for(int i=0; i<degree; i++){
      tmp = -b[i];
      for(int j=0; j<degree; j++){ tmp += G[i][j]*a[j]; }
      tmp = conjugate(tmp)*tmp;
      true_r += std::sqrt(tmp.real());
    }

    RealD error = std::sqrt(norm2(r)/norm2(phi));
    std::cout << GridLogMessage << "ChronoForecast: |res|/|src| = " << error << std::endl;

    return chi;
  };
};

// Chronological predictor with its own history, for a sequence of solves of
//
//     Mdag M x = src
//
// whose operator and source change slowly, as along a molecular-dynamics trajectory (Brower,
// Ivanenko, Levi and Orginos, arXiv:hep-lat/9509012). It keeps the last `depth` solutions,
// in the precision of StoreField (a single-precision history halves the memory), and returns
// the minimal-residual extrapolation
//
//     x0 = sum_i a_i v_i,   G a = b,   G_ij = <v_i, Mdag M v_j>,   b_i = <v_i, src>,
//
// the element of span{v_i} closest to the solution in the norm |M e|. G is solved through its
// eigendecomposition, dropping eigenvalues below `cutoff` times the largest, so nearly
// parallel history vectors do no harm. M is Linop.Op and Mdag is Linop.AdjOp.
//
// Unlike ChronoForecast it neither copies the history nor keeps M v_i: besides the history it
// needs four work fields of the solve's precision (k more for the least-squares guess below),
// for the duration of the call. With k stored vectors a forecast costs k applications of
// Mdag M, k(k+3)/2 inner products (k(k+3) with the least-squares guess) and k(k+5)/2
// precision changes. The result is the same on every rank (G and b are global sums).
template<class Field, class StoreField = Field>
class ChronoForecastHistory
{
public:
  ChronoForecastHistory(int depth, GridBase *storeGrid, RealD cutoff = 1.0e-12)
    : depth_(depth), cutoff_(cutoff), storeGrid_(storeGrid)
  {
    GRID_ASSERT(depth_ >= 0);
    GRID_ASSERT(storeGrid_ != nullptr);
    hist_.reserve(depth_);
  }

  int Depth() const { return depth_; }
  int Size() const { return count_; }
  // Forget the history (its storage is kept for reuse).
  void Reset() { count_ = 0; next_ = 0; }

  // Store a solution, replacing the oldest once `depth` are held.
  void Add(const Field &sol)
  {
    if (depth_ == 0) return;
    if ((int)hist_.size() < depth_ && next_ == (int)hist_.size()) hist_.emplace_back(storeGrid_);
    Convert(hist_[next_], sol, toStore_);
    next_ = (next_ + 1) % depth_;
    count_ = std::min(count_ + 1, depth_);
  }

  // guess = the extrapolation for src; returns the number of history vectors used (0 leaves
  // guess = 0). guess must be on src's grid.
  int operator()(LinearOperatorBase<Field> &Linop, const Field &src, Field &guess)
  {
    return Forecast(Linop, src, guess, nullptr);
  }

  // As above, and also lsq = the element x' of the same span that minimises the residual of
  // the normal equations, |src - Mdag M x'| (least squares with Mdag M; H_ij = <A v_i, A v_j>,
  // c_i = <A v_i, src>, A = Mdag M). Use it where a solve is judged by that residual, e.g. the
  // first of the two solves M^dag y = src, M x = y, whose starting residual it is. Keeps the k
  // vectors A v_j for the duration of the call (k more work fields).
  int operator()(LinearOperatorBase<Field> &Linop, const Field &src, Field &guess, Field &lsq)
  {
    return Forecast(Linop, src, guess, &lsq);
  }

  // Eigen-directions of G dropped by the last forecast (and of H, if computed).
  int Dropped() const { return dropped_; }

private:
  int Forecast(LinearOperatorBase<Field> &Linop, const Field &src, Field &guess, Field *lsq)
  {
    const int k = count_;
    guess = Zero();
    guess.Checkerboard() = src.Checkerboard();
    if (lsq) {
      *lsq = Zero();
      lsq->Checkerboard() = src.Checkerboard();
    }
    dropped_ = 0;
    if (k == 0) return 0;

    GridBase *grid = src.Grid();
    Field vi(grid), vj(grid), Mv(grid), MdagMv(grid);
    std::vector<Field> Av;
    if (lsq) Av.resize(k, Field(grid));
    Eigen::MatrixXcd G(k, k), H(k, k);
    Eigen::VectorXcd b(k), c(k);
    for (int j = 0; j < k; j++) {
      Convert(vj, hist_[j], fromStore_);
      b(j) = ToStd(innerProduct(vj, src));
      Linop.Op(vj, Mv);
      Linop.AdjOp(Mv, MdagMv);
      G(j, j) = ToStd(innerProduct(vj, MdagMv));
      for (int i = 0; i < j; i++) {
        Convert(vi, hist_[i], fromStore_);
        G(i, j) = ToStd(innerProduct(vi, MdagMv));
        G(j, i) = std::conj(G(i, j));
      }
      if (lsq) {
        Av[j] = MdagMv;
        c(j) = ToStd(innerProduct(Av[j], src));
        for (int i = 0; i <= j; i++) {
          H(i, j) = ToStd(innerProduct(Av[i], Av[j]));
          H(j, i) = std::conj(H(i, j));
        }
      }
    }
    Combine(G, b, guess);
    if (lsq) Combine(H, c, *lsq);
    guess.Checkerboard() = src.Checkerboard();
    if (lsq) lsq->Checkerboard() = src.Checkerboard();
    return k;
  }

  // out = sum_i a_i v_i with G a = rhs, G Hermitian, solved by its eigendecomposition with the
  // eigenvalues below cutoff_ times the largest dropped.
  void Combine(const Eigen::MatrixXcd &G, const Eigen::VectorXcd &rhs, Field &out)
  {
    const int k = (int)rhs.size();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXcd> eig(G);
    const Eigen::VectorXd &lambda = eig.eigenvalues();  // ascending
    const RealD lmax = lambda(k - 1);
    Eigen::VectorXcd c = eig.eigenvectors().adjoint() * rhs;
    for (int n = 0; n < k; n++) {
      if (lmax > 0.0 && lambda(n) > cutoff_ * lmax) {
        c(n) /= lambda(n);
      } else {
        c(n) = 0.0;
        dropped_++;
      }
    }
    const Eigen::VectorXcd a = eig.eigenvectors() * c;
    Field vi(out.Grid());
    for (int i = 0; i < k; i++) {
      Convert(vi, hist_[i], fromStore_);
      axpy(out, ComplexD(a(i).real(), a(i).imag()), vi, out);
    }
  }

  static std::complex<double> ToStd(const ComplexD &z) { return std::complex<double>(z.real(), z.imag()); }

  template<class Out, class In>
  static void Convert(Out &out, const In &in, std::unique_ptr<precisionChangeWorkspace> &ws)
  {
    if constexpr (std::is_same<Out, In>::value) {
      out = in;
    } else {
      if (!ws) ws.reset(new precisionChangeWorkspace(out.Grid(), in.Grid()));
      precisionChange(out, in, *ws);
    }
    out.Checkerboard() = in.Checkerboard();
  }

  int depth_;
  RealD cutoff_;
  GridBase *storeGrid_;
  std::vector<StoreField> hist_;
  int count_ = 0;
  int next_ = 0;
  int dropped_ = 0;
  std::unique_ptr<precisionChangeWorkspace> toStore_, fromStore_;
};

NAMESPACE_END(Grid);

#endif
