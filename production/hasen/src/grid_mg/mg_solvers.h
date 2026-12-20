// mg_solvers.h  (multigrid helpers that Grid's library does not provide)
//
// What the multigrid (grid_mg_hierarchy.h + grid_mg_levels.h) takes from here:
//   OpCounts, CountingLinearOperator  operator-application tallies, wrapped around the fine and
//                                      level-1 operators of the solve chains (the per-solve log
//                                      line's "op_applies fine N coarse M": operator
//                                      applications);
//   create_subspace_gcr                the level-1 near-null vectors: GCR inverse iteration from
//                                      Gaussian noise into an Aggregation (the procedure of
//                                      Grid's Aggregation::CreateSubspaceGCR with the tolerance,
//                                      round count, Krylov sizes and checkerboard exposed);
//   FlexibleGCR                        its inner solver: the flexible GCR recursion of Grid's
//                                      PrecGeneralisedConjugateResidualNonHermitian, with a
//                                      persistent workspace and a zero-initial-guess shortcut.
//
// ---- FlexibleGCR ----
// The near-null vectors, and through them every coarse operator and every multigrid solve, are
// computed with this class. Grid's PrecGeneralisedConjugateResidualNonHermitian runs the same
// recursion with one difference: its Gram-Schmidt coefficient is the complex <q_j, A p>/|q_j|^2
// where this class keeps the real part, so its iterates, and the vectors, are not these. What
// this class does beyond the recursion itself:
//   zero guess  the caller may promise psi == 0 on entry (`zero_guess`); the first GCRnStep of a
//               solve then takes r = src instead of applying the operator to a zero field. A
//               restart carries a non-zero psi, so the shortcut applies to the first step only.
//   workspace   r, a scratch for the restart residual and the mmax search directions p and q
//               are allocated at the first call and reused while the grid and mmax stay the
//               same. They are held by unique_ptr: a Lattice has no default constructor, and
//               std::vector<Field>(n, grid) would build one temporary field and copy it n times.
//   logging     the converged exit logs the recursion residual it already holds; no operator
//               application and no reduction is made only to print a number.
//   one pass    the step's Gram-Schmidt is one pass over memory per kind of operation, not one
//               per history vector: all coefficients from one pass over the new A p
//               (inner_products_one_pass below), the updates of p and of q one pass each
//               (Grid's axpyMultiFrom and axpyMulti), and the new directions written straight
//               into their history slots.
//
// The flexible-orthogonalisation recursion uses classical (not modified) Gram-Schmidt: the
// coefficients are formed against the ORIGINAL A p, not the partially-updated q[peri_kp], and
// keep only their real part. Changing either, or the order in which the history is added, would
// change the iterates.

#pragma once

#include <Grid/Grid.h>

#include <memory>
#include <sstream>
#include <string>
#include <vector>

namespace GridMG {

using namespace Grid;

// ---------------------------------------------------------------------------
// Operator-application counters
// ---------------------------------------------------------------------------
//
// One Mpc (fine) or one level-1 (coarse) application is the unit of the per-solve log line.
struct OpCounts {
  long long fine = 0;
  long long coarse = 0;
};

// Forwarding decorator that tallies Op/AdjOp/HermOp on whatever it wraps.
//
// Wraps a LinearOperatorBase, so it composes with both the Schur operator and the shifted
// forms the smoother and coarse solver actually drive. Counting at this level rather than
// inside the fermion operator is deliberate: one Mpc application is the unit, and Mpc is
// itself built from several Meooe/Mooee calls.
template <class Field>
class CountingLinearOperator : public LinearOperatorBase<Field> {
  LinearOperatorBase<Field> &inner_;
  long long &count_;

public:
  CountingLinearOperator(LinearOperatorBase<Field> &inner, long long &count)
      : inner_(inner), count_(count)
  {
  }

  void Op(const Field &in, Field &out) override
  {
    ++count_;
    inner_.Op(in, out);
  }
  void AdjOp(const Field &in, Field &out) override
  {
    ++count_;
    inner_.AdjOp(in, out);
  }
  void HermOp(const Field &in, Field &out) override
  {
    // Mpc^dag Mpc is two applications.
    count_ += 2;
    inner_.HermOp(in, out);
  }
  void HermOpAndNorm(const Field &in, Field &out, RealD &n1, RealD &n2) override
  {
    count_ += 2;
    inner_.HermOpAndNorm(in, out, n1, n2);
  }
  void OpDiag(const Field &in, Field &out) override { inner_.OpDiag(in, out); }
  void OpDir(const Field &in, Field &out, int dir, int disp) override
  {
    inner_.OpDir(in, out, dir, disp);
  }
  void OpDirAll(const Field &in, std::vector<Field> &out) override { inner_.OpDirAll(in, out); }
};

// ---------------------------------------------------------------------------
// Several inner products against one field, in one pass
// ---------------------------------------------------------------------------
//
// out[j] = innerProduct(*left[j], right) for every j, each value bit-for-bit what Grid's
// innerProduct returns. One kernel reads `right` once and writes, for every j, the per-site
// products innerProduct writes (its expression, lane by lane). Each j is then summed on the
// device by the routine innerProduct uses, over the same sites, and the ranks are summed by one
// GlobalSumP2P of the whole batch, which adds the ranks' values element by element in the
// order of the scalar call. Against one innerProduct per j this saves the repeated reads of
// `right`, every kernel launch but one and every rank sum but one. The device sums stay one per
// j: a device sum is partitioned into blocks by the size of the summed object, so one sum of a
// batch object (Grid's innerProductMulti) adds the sites in another order and can round
// differently. At most kInnerBatch fields per kernel; a longer list goes in chunks.
constexpr int kInnerBatch = 16;

struct InnerBatch {
  ComplexD v[kInnerBatch];
  InnerBatch operator+(const InnerBatch &o) const
  {
    InnerBatch s;
    for (int j = 0; j < kInnerBatch; ++j) s.v[j] = v[j] + o.v[j];
    return s;
  }
};

template <class vobj>
void inner_products_one_pass(std::vector<ComplexD> &out,
                             const std::vector<const Lattice<vobj> *> &left,
                             const Lattice<vobj> &right)
{
  typedef decltype(innerProduct(vobj(), vobj())) inner_t;
  typedef decltype(right.View(AcceleratorRead)) View;

  const int n = static_cast<int>(left.size());
  out.assign(n, ComplexD(0.0));
  GridBase *grid = right.Grid();
  const uint64_t nsimd = grid->Nsimd();
  const uint64_t sites = grid->oSites();

  for (int j0 = 0; j0 < n; j0 += kInnerBatch) {
    const int m = std::min(kInnerBatch, n - j0);

    std::vector<View> h_v;
    h_v.reserve(m);
    ViewPack<View, kInnerBatch> pack;
    for (int j = 0; j < m; ++j) {
      conformable(*left[j0 + j], right);
      h_v.push_back(left[j0 + j]->View(AcceleratorRead));
      pack.set(j, h_v[j]);
    }
    for (int j = m; j < kInnerBatch; ++j) pack.set(j, h_v[0]);  // valid, never read

    // m per-site arrays, one after the other, in the reductions' persistent scratch.
    inner_t *partial = ReductionScratch<inner_t>(ReductionScratchSites, uint64_t(m) * sites);
    {
      autoView(right_v, right, AcceleratorRead);
      accelerator_forNB(ss, sites, nsimd, {
        auto y_l = right_v(ss);
        for (int j = 0; j < kInnerBatch; ++j) {
          if (j < m) {
            auto x_l = coalescedRead(pack.v(j)[ss]);
            coalescedWrite(partial[uint64_t(j) * sites + ss], innerProduct(x_l, y_l));
          }
        }
      });
      acceleratorFenceComputeStream();
    }
    for (int j = 0; j < m; ++j) h_v[j].ViewClose();

    InnerBatch batch;
    for (int j = 0; j < kInnerBatch; ++j) batch.v[j] = ComplexD(0.0);
    for (int j = 0; j < m; ++j)
      batch.v[j] = TensorRemove(sumD(partial + uint64_t(j) * sites, sites));
    grid->GlobalSumP2P(batch);
    for (int j = 0; j < m; ++j) out[j0 + j] = batch.v[j];
  }
}

// ---------------------------------------------------------------------------
// FlexibleGCR -- flexible (variable-preconditioner) GCR
// ---------------------------------------------------------------------------
//
// VPGCR (Abe and Zhang 2005), the recursion of Grid's PrecGeneralisedConjugateResidualNonHermitian
// (file header). Its constructor takes the arguments of Grid's class.
template <class Field>
class FlexibleGCR : public LinearFunction<Field> {
public:
  using LinearFunction<Field>::operator();

  RealD Tolerance;
  Integer MaxIterations;
  int mmax;
  int nstep;
  int steps = 0;
  int level = 1;
  int verbose = 1;

  // Set by the caller when it guarantees psi == 0 on entry. Applied only to the FIRST
  // GCRnStep of a solve; a restart carries a non-zero iterate.
  bool zero_guess = false;

  LinearFunction<Field> &Preconditioner;
  LinearOperatorBase<Field> &Linop;

  FlexibleGCR(RealD tol, Integer maxit, LinearOperatorBase<Field> &linop,
              LinearFunction<Field> &prec, int mmax_, int nstep_)
      : Tolerance(tol), MaxIterations(maxit), mmax(mmax_), nstep(nstep_), Preconditioner(prec),
        Linop(linop)
  {
  }

private:
  // Persistent workspace. unique_ptr rather than std::vector<Field> for two reasons: a
  // Lattice has no default constructor, and vector<Field>(n, grid) would deep-copy.
  std::unique_ptr<Field> r_, Az_;
  std::vector<std::unique_ptr<Field>> q_, p_;
  std::vector<RealD> qq_;
  GridBase *workspace_grid_ = nullptr;

  void ensure_workspace(GridBase *grid)
  {
    if (workspace_grid_ == grid && static_cast<int>(q_.size()) == mmax) return;
    r_.reset(new Field(grid));
    Az_.reset(new Field(grid));
    q_.clear();
    p_.clear();
    q_.reserve(mmax);
    p_.reserve(mmax);
    for (int m = 0; m < mmax; ++m) {
      q_.emplace_back(new Field(grid));
      p_.emplace_back(new Field(grid));
    }
    qq_.assign(mmax, 0.0);
    workspace_grid_ = grid;
  }

  void log(const std::string &msg) const
  {
    if (verbose)
      std::cout << GridLogMessage << std::string(level, '\t') << " Level " << level << " " << msg
                << std::endl;
  }

public:
  void operator()(const Field &src, Field &psi) override
  {
    const RealD ssq = norm2(src);
    const RealD rsq = Tolerance * Tolerance * ssq;

    steps = 0;
    for (Integer k = 0; k < MaxIterations; k++) {

      // The zero-guess shortcut is legal only where psi is genuinely zero: the caller's
      // guarantee, and only on the FIRST inner call. A restart carries a non-zero iterate and
      // must form the residual.
      const bool guess_is_zero = zero_guess && (k == 0);

      const RealD cp = GCRnStep(src, psi, rsq, guess_is_zero);

      {
        std::ostringstream os;
        os << "PGCR(" << mmax << "," << nstep << ") " << steps << " steps cp = " << cp
           << " target " << rsq;
        log(os.str());
      }

      if (cp < rsq) {
        std::ostringstream os;
        os << "PGCR: Converged on iteration " << steps << " computed residual "
           << std::sqrt(cp / ssq);
        os << " target " << Tolerance;
        log(os.str());
        return;
      }
    }
    log("Variable Preconditioned GCR did not converge");
  }

  RealD GCRnStep(const Field &src, Field &psi, RealD rsq, bool guess_is_zero)
  {
    GridBase *grid = src.Grid();
    ensure_workspace(grid);

    Field &r = *r_;
    Field &Az = *Az_;
    r.Checkerboard() = src.Checkerboard();
    Az.Checkerboard() = src.Checkerboard();

    // p = Prec(r) is r itself for a trivial preconditioner: the copy is then folded into the
    // Gram-Schmidt update of p, and the operator is applied to r.
    const bool trivial = Preconditioner.isTrivial();

    RealD cp;
    ComplexD a;
    ComplexD rq;

    //////////////////////////////////////////////////////////////////////////
    // r0 = src - A psi.  With a guaranteed-zero psi this is r0 = src, and the
    // operator application is skipped entirely.
    //////////////////////////////////////////////////////////////////////////
    if (guess_is_zero) {
      r = src;
    } else {
      Linop.Op(psi, Az);
      r = src - Az;
    }

    /////////////////////
    // p[0] = Prec(r), q[0] = A p[0], written straight into their history slots
    /////////////////////
    Preconditioner(r, *p_[0]);
    Linop.Op(*p_[0], *q_[0]);
    qq_[0] = norm2(*q_[0]);

    cp = norm2(r);

    std::vector<const Field *> qwin, pwin;
    std::vector<ComplexD> bcoef;
    qwin.reserve(mmax);
    pwin.reserve(mmax);

    for (int k = 0; k < nstep; k++) {

      steps++;

      const int kp = k + 1;
      const int peri_k = k % mmax;
      const int peri_kp = kp % mmax;

      rq = innerProduct(*q_[peri_k], r);
      a = rq / qq_[peri_k];

      axpy(psi, a, *p_[peri_k], psi);

      cp = axpy_norm(r, -a, *q_[peri_k], r);

      {
        std::ostringstream os;
        os << "PGCR step[" << steps << "]  resid " << cp << " target " << rsq;
        log(os.str());
      }

      if ((k == nstep - 1) || (cp < rsq)) {
        return cp;
      }

      // The new direction, written straight into its history slots: p[kp] = Prec(r) and
      // q[kp] = A p[kp].
      if (trivial) {
        Linop.Op(r, *q_[peri_kp]);
      } else {
        Preconditioner(r, *p_[peri_kp]);
        Linop.Op(*p_[peri_kp], *q_[peri_kp]);
      }

      // Classical Gram-Schmidt against the history: every coefficient is formed against the
      // unmodified A p[kp] and keeps only its real part, then the history is added to p[kp] and
      // q[kp] in the order back = 0, 1, ... . Each kind of operation is one pass over memory:
      // the coefficients (inner_products_one_pass, each the value innerProduct gives), the
      // update of p (Grid's axpyMultiFrom, or axpyMulti when p[kp] already holds Prec(r)) and
      // the update of q. A coefficient against the updated q[kp], its complex value or another
      // order of the additions would change the iterates.
      const int northog = ((kp) > (mmax - 1)) ? (mmax - 1) : (kp);
      if (northog == 0) {
        if (trivial) *p_[peri_kp] = r;
      } else {
        qwin.clear();
        pwin.clear();
        for (int back = 0; back < northog; back++) {
          const int peri_back = (k - back) % mmax;
          GRID_ASSERT((k - back) >= 0);
          GRID_ASSERT(peri_back != peri_kp);
          qwin.push_back(q_[peri_back].get());
          pwin.push_back(p_[peri_back].get());
        }
        inner_products_one_pass(bcoef, qwin, *q_[peri_kp]);
        for (int back = 0; back < northog; back++) {
          const int peri_back = (k - back) % mmax;
          const ComplexD b = -real(bcoef[back]) / qq_[peri_back];
          bcoef[back] = b;
        }
        if (trivial) {
          axpyMultiFrom(*p_[peri_kp], r, bcoef, pwin);
        } else {
          axpyMulti(*p_[peri_kp], bcoef, pwin);
        }
        axpyMulti(*q_[peri_kp], bcoef, qwin);
      }

      qq_[peri_kp] = norm2(*q_[peri_kp]);
    }
    GRID_ASSERT(0); // never reached
    return cp;
  }
};

// ---------------------------------------------------------------------------
// Null-space generation with a configurable tolerance
// ---------------------------------------------------------------------------
//
// The procedure of Grid's Aggregation::CreateSubspaceGCR: per basis vector, Gaussian noise,
// normalised, then `rounds` rounds of inverse iteration, each a GCR solve A x = v of the current
// vector v from a zero guess, x normalised to the next v. Here the solve's tolerance, iteration
// cap, restart length (mmax, nstep) and round count are the caller's, and the noise carries the
// Aggregation's checkerboard. A loose setup tolerance gives a cheaper setup but a weaker
// preconditioner (more outer iterations per solve). Unlike Grid's version, this one applies the
// operator only inside the solves (Grid's also prints <n|Op|n> diagnostics before, between and
// after the rounds), and it does not orthonormalise the basis at the end: the coarsening
// block-orthonormalises it.
//
// Inverse iteration solves against the noise. Grid's Aggregation::CreateSubspaceGCR carries the
// alternative in its `#else` branch: the noise as the initial guess and a zero right-hand side,
// so the GCR relaxes A x = 0 from the noise, damping the high modes it can resolve and leaving
// the near-null ones (QUDA's null-vector setup does the same with CG on M†M rather than GCR on
// M). Only inverse iteration is implemented here.
//
// `from_subspace` starts each vector from what is already in Agg.subspace[b] (normalised)
// instead of fresh Gaussian noise: the warm start of GridMGHierarchy::Refresh, whose previous
// near-null vectors are already rich in the low modes. No noise is drawn then.
// `gcr_verbose` is the per-step log of the null-vector GCR: 1 prints every step; the HMC
// hierarchy passes 0 unless GRID_MG_VERBOSE >= 3, so a build does not print thousands of lines.
template <class Aggregates>
void create_subspace_gcr(GridParallelRNG &RNG,
                         LinearOperatorBase<typename Aggregates::FineField> &DiracOp,
                         Aggregates &Agg, int nn, RealD tol, int rounds, int mmax, int nstep,
                         Integer maxiter, bool from_subspace, int gcr_verbose)
{
  typedef typename Aggregates::FineField FineField;
  GridBase *FineGrid = Agg.FineGrid;

  TrivialPrecon<FineField> simple_fine;
  FlexibleGCR<FineField> GCR(tol, maxiter, DiracOp, simple_fine, mmax, nstep);
  GCR.zero_guess = true; // `guess` is zeroed before every solve below
  GCR.verbose = gcr_verbose;

  FineField noise(FineGrid);
  FineField src(FineGrid);
  FineField guess(FineGrid);
  // Honour the Aggregation's checkerboard. A red-black field is constructed Even
  // (Lattice_base.h), so on an Odd aggregation the noise would otherwise be Even
  // (GridParallelRNG::fill picks the field's own checkerboard) and, the Schur operators
  // being parity-agnostic, the null vectors would be those of the EVEN Schur complement. For an
  // Even aggregation, and for a full (non-checkerboarded) grid, this assigns the default 0 and
  // changes nothing.
  noise.Checkerboard() = Agg.Checkerboard();
  src.Checkerboard() = Agg.Checkerboard();
  guess.Checkerboard() = Agg.Checkerboard();

  for (int b = 0; b < nn; b++) {

    if (from_subspace) {
      noise = Agg.subspace[b];
    } else {
      Agg.subspace[b] = Zero();
      gaussian(RNG, noise);
    }
    noise = noise * RealD(std::pow(norm2(noise), -0.5));

    // Inverse iteration: each round solves against the previous iterate, pulling the vector
    // towards the low modes the coarse space has to represent.
    for (int i = 0; i < rounds; i++) {
      src = noise;
      guess = Zero();
      GCR(src, guess);
      Agg.subspace[b] = guess;
      noise = Agg.subspace[b];
      noise = noise * RealD(std::pow(norm2(noise), -0.5));
    }

    Agg.subspace[b] = noise;
  }
}

} // namespace GridMG
