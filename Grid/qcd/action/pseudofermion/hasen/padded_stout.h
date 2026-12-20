/*************************************************************************************

    Grid physics library, www.github.com/paboyle/Grid

    Source file: ./lib/qcd/action/pseudofermion/hasen/padded_stout.h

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
// padded_stout.h  (stout smearing and its chain-rule pullback without Cshift)
//
// PaddedSmearedConfiguration<Gimpl>: Grid's SmearedConfiguration (Grid/qcd/smearing/
// GaugeConfiguration.h) with the stout smearing (fill_smearedSet -> Smear_Stout::smear) and
// the chain-rule pullback (smeared_force -> AnalyticSmearedForce) rebuilt without Cshift. A
// caller makes one of these instead of the stock object unless HASEN_GRID_PADDED_SMEAR=0
// (read once, default_on_switch.h: unset, empty or 1 = this class, the default; 0 = the stock
// SmearedConfiguration and nothing here runs; any other value stops the run with an error
// message and a GRID_ASSERT).
//
// What changes, per smearing and per pullback:
//   * The APE staple sum C (Smear_APE::smear, 12 WilsonLoops::Staple calls with 4 PeekIndex
//     and 6 Cshifts each) and the APE derivative (Smear_APE::derivative, 12 StapleUpper calls,
//     5 Cshifts and 3 AddLink each) run as one PaddedCell exchange of the links (and one of
//     iLambda) plus one site-local kernel per direction mu on the padded grid, through a
//     21-point GeneralLocalStencil (0, +-d, +mu-nu): the pattern of Grid's
//     WilsonLoops::StaplePaddedAll / HISQSmearing.h and of clover_cmunu.h's stage 2. The
//     exchange is ExchangePeriodic (face exchange, no Cshift, so no MPI_Barrier per shift).
//   * Every PeekIndex / PokeIndex of these routines is a coalesced copy (padded_helpers.h).
//   * The debug-only plaquette that fill_smearedSet computes on every smearing is computed only
//     when GridLogDebug is active (as get_U does): nothing else reads it.
//   * The site-local stout algebra of each direction (Ta, exponentiate_iQ, set_iLambda, the
//     SigmaK assembly) runs as one kernel per smearing and one per pullback, with no temporary
//     fields (StoutSiteExp, StoutSiteLambda below), unless HASEN_GRID_STOUT_SITE_KERNELS=0
//     (default on): then it is the stock Lattice code, statement by statement.
// What does not change: the outer U^dag F and U Sigma products and projectForce are the stock
// Lattice code on the same Lattices; the log lines ("Smearing in", " Gauge Configuration:
// Smeared Force chain rule took") are the stock ones.
//
// Numerics: designed to be BIT-IDENTICAL to the stock chain on CUDA (HasenOpaque is a PTX
// barrier there and compiles to nothing elsewhere; see padded_helpers.h);
// production/hasen/tests/test_cmunu_stencil.cc compares the two (its STOUT lines). The two
// kernels evaluate the stock statements in the stock association and accumulation order
// (Staple: staple = 0 + A; += B; Cup += staple*rho; C = adj(Cup). Derivative: SigmaK_mu += T1;
// += T2; += T3; += lower(x-nu), per nu ascending, each term with the stock product order), with
// HasenOpaque at each of the stock's kernel boundaries (each Cshift input, each materialised
// adj(), each Lattice assignment), the technique clover_cmunu.h uses to match its chain bit
// for bit.
//
// Applicability (else the stock code runs, with a one-line notice): the stout smearing must
// be Smear_Stout's default construction (APE base, rho constant off the diagonal, no
// orthogonal direction: all 12 off-diagonal SmearRho entries non-zero) and Gimpl periodic
// (plain Cshift link shifts). Smear_Stout(rho) with the default orthogdim = -1 is that case.
//
// Memory: persistent only the stencil table (21 points x 16 B per padded outer site) and
// Face_exchange's static face buffers for the GaugeField type. Transient per pullback: padded U,
// padded iLambda, padded SigmaK, C, SigmaK, iLambda, in place of the stock path's link-field
// temporaries and Cshift buffers; with the site kernels off, also the link and complex fields
// of the stock exponentiate_iQ and set_iLambda.
#include <Grid/Grid.h>
#include <Grid/qcd/action/pseudofermion/hasen/padded_helpers.h>

#include <cstdlib>
#include <memory>
#include <vector>

NAMESPACE_BEGIN(Grid);

inline bool PaddedSmearEnabled()
{
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_PADDED_SMEAR");  // default on
  return on;
}

// The two padded-cell kernels and their stencil, one instance per grid (in practice one).
template <class Gimpl>
class PaddedStoutKernels {
 public:
  INHERIT_GIMPL_TYPES(Gimpl);

  static PaddedStoutKernels &Instance(GridBase *grid)
  {
    static PaddedStoutKernels *k = nullptr;  // a previous one (other grid) is leaked on purpose
    if (!k || k->S->grid != grid) k = new PaddedStoutKernels(grid);
    return *k;
  }

  HasenPaddedStencil *S;
  int pt[Nd][Nd][5];  // per (mu,nu): 0, +mu, +nu, -nu, +mu-nu
  // cumulative seconds (boss-rank summary lines)
  double t_pad = 0, t_staple = 0, t_extract = 0, t_local = 0, t_deriv = 0, t_outer = 0, t_stout = 0;
  long n_smear = 0, n_force = 0;

  explicit PaddedStoutKernels(GridBase *grid)
  {
    std::vector<Coordinate> shifts;
    shifts.push_back(HasenPaddedStencil::Shift(-1, 0));
    for (int d = 0; d < Nd; d++) shifts.push_back(HasenPaddedStencil::Shift(d, +1));
    for (int d = 0; d < Nd; d++) shifts.push_back(HasenPaddedStencil::Shift(d, -1));
    for (int mu = 0; mu < Nd; mu++)
      for (int nu = 0; nu < Nd; nu++)
        if (nu != mu) shifts.push_back(HasenPaddedStencil::Shift(mu, +1, nu, -1));
    S = new HasenPaddedStencil(grid, shifts, "PaddedStout HASEN_GRID_PADDED_SMEAR on");
    for (int mu = 0; mu < Nd; mu++)
      for (int nu = 0; nu < Nd; nu++) {
        if (mu == nu) continue;
        pt[mu][nu][0] = S->Find(HasenPaddedStencil::Shift(-1, 0));
        pt[mu][nu][1] = S->Find(HasenPaddedStencil::Shift(mu, +1));
        pt[mu][nu][2] = S->Find(HasenPaddedStencil::Shift(nu, +1));
        pt[mu][nu][3] = S->Find(HasenPaddedStencil::Shift(nu, -1));
        pt[mu][nu][4] = S->Find(HasenPaddedStencil::Shift(mu, +1, nu, -1));
      }
  }

  GridBase *PaddedGrid() const { return S->PaddedGrid(); }

  struct StapleArgs {
    int mu;
    int nu[3];
    RealD rho[3];   // rho[mu + Nd nu]
    int pt[3][5];
  };
  struct DerivArgs {
    int mu;
    int nu[3];
    RealD rmn[3], nrmn[3];  // rho_munu, -rho_munu
    RealD rnm[3], nrnm[3];  // rho_numu, -rho_numu
    int pt[3][5];
  };

  // Cpad(mu) = Smear_APE::smear's C_mu = adj( sum_{nu != mu} rho[mu+Nd nu] * Staple(U, mu, nu) )
  // on every padded site (valid on the interior; Extract keeps that).
  void ApeStaples(const GaugeField &Upad, const RealD rho[Nd][Nd], GaugeField &Cpad)
  {
    GRID_ASSERT(Upad.Grid() == PaddedGrid());
    GRID_ASSERT(Cpad.Grid() == PaddedGrid());
    GridBase *pgrid = PaddedGrid();
    autoView(U_v, Upad, AcceleratorRead);
    autoView(C_v, Cpad, AcceleratorWrite);
    auto st_v = S->stencil->View(AcceleratorRead);
    for (int mu = 0; mu < Nd; mu++) {
      StapleArgs A;
      A.mu = mu;
      int j = 0;
      for (int nu = 0; nu < Nd; nu++) {
        if (nu == mu) continue;
        A.nu[j] = nu;
        A.rho[j] = rho[mu][nu];
        for (int q = 0; q < 5; q++) A.pt[j][q] = pt[mu][nu][q];
        j++;
      }
#define HPS_RD(dir, q) coalescedReadGeneralPermute(U_v[st_v.GetEntry(A.pt[jj][q], ss)->_offset](dir), st_v.GetEntry(A.pt[jj][q], ss)->_permute, Nd)
      accelerator_for(ss, pgrid->oSites(), (size_t)pgrid->Nsimd(), {
        typedef decltype(coalescedRead(U_v[0](0))) M;
        M zero;
        zeroit(zero);
        M cup = HasenOpaque(zero);                 // Cup = Zero()
        for (int jj = 0; jj < 3; jj++) {
          const int nu = A.nu[jj];
          const int mu_ = A.mu;
          M Unu0 = HPS_RD(nu, 0);     // U_nu(x)
          M UnuM = HPS_RD(nu, 1);     // U_nu(x+mu)
          M UmuN = HPS_RD(mu_, 2);    // U_mu(x+nu)
          M UmuN_ = HPS_RD(mu_, 3);   // U_mu(x-nu)
          M UnuN_ = HPS_RD(nu, 3);    // U_nu(x-nu)
          M UnuMN_ = HPS_RD(nu, 4);   // U_nu(x+mu-nu)
          // WilsonLoops::Staple(staple, U, mu, nu), term A: ShiftStaple(CovShiftForward(U_nu, nu,
          // CovShiftBackward(U_mu, mu, CovShiftIdentityBackward(U_nu, nu))), mu)
          M a = HasenOpaque(adj(Unu0));                        // Cshift(adj(U_nu), nu, -1)
          M b = HasenOpaque(HasenOpaque(adj(UmuN)) * a);       // adj(U_mu) * a, then Cshift
          M c = HasenOpaque(UnuM * b);                         // U_nu * Cshift(b, nu, +1)
          M s = HasenOpaque(HasenOpaque(zero) + c);            // staple = Zero(); staple += A
          // term B: ShiftStaple(CovShiftBackward(U_nu, nu, CovShiftBackward(U_mu, mu, U_nu)), mu)
          M e = HasenOpaque(HasenOpaque(adj(UmuN_)) * UnuN_);  // adj(U_mu) * U_nu, then Cshift
          M f = HasenOpaque(HasenOpaque(adj(UnuMN_)) * e);     // adj(U_nu) * e, then Cshift
          s = HasenOpaque(s + f);                              // staple += B
          cup = HasenOpaque(cup + s * A.rho[jj]);              // Cup += tmp_stpl*rho[mu + Nd*nu]
        }
        coalescedWrite(C_v[ss](A.mu), adj(cup));                // pokeLorentz(u_smr, adj(Cup), mu)
      });
#undef HPS_RD
    }
  }

  // Spad(mu) += Smear_APE::derivative's terms for direction mu, in place: on entry the interior
  // of Spad holds SigmaK (before the derivative), on exit SigmaK after it (interior valid).
  void ApeDerivative(const GaugeField &Upad, const GaugeField &Lpad, const RealD rho[Nd][Nd], GaugeField &Spad)
  {
    GRID_ASSERT(Upad.Grid() == PaddedGrid());
    GRID_ASSERT(Lpad.Grid() == PaddedGrid());
    GRID_ASSERT(Spad.Grid() == PaddedGrid());
    GridBase *pgrid = PaddedGrid();
    autoView(U_v, Upad, AcceleratorRead);
    autoView(L_v, Lpad, AcceleratorRead);
    autoView(S_v, Spad, AcceleratorWrite);
    auto st_v = S->stencil->View(AcceleratorRead);
    for (int mu = 0; mu < Nd; mu++) {
      DerivArgs A;
      A.mu = mu;
      int j = 0;
      for (int nu = 0; nu < Nd; nu++) {
        if (nu == mu) continue;
        A.nu[j] = nu;
        A.rmn[j] = rho[mu][nu];
        A.nrmn[j] = -rho[mu][nu];
        A.rnm[j] = rho[nu][mu];
        A.nrnm[j] = -rho[nu][mu];
        for (int q = 0; q < 5; q++) A.pt[j][q] = pt[mu][nu][q];
        j++;
      }
#define HPD_U(dir, q) coalescedReadGeneralPermute(U_v[st_v.GetEntry(A.pt[jj][q], ss)->_offset](dir), st_v.GetEntry(A.pt[jj][q], ss)->_permute, Nd)
#define HPD_L(dir, q) coalescedReadGeneralPermute(L_v[st_v.GetEntry(A.pt[jj][q], ss)->_offset](dir), st_v.GetEntry(A.pt[jj][q], ss)->_permute, Nd)
      accelerator_for(ss, pgrid->oSites(), (size_t)pgrid->Nsimd(), {
        typedef decltype(coalescedRead(U_v[0](0))) M;
        M acc = coalescedRead(S_v[ss](A.mu));     // SigmaTerm[mu] as the derivative finds it
        for (int jj = 0; jj < 3; jj++) {
          const int nu = A.nu[jj];
          const int mu_ = A.mu;
          M Unu0 = HPD_U(nu, 0);      // U_nu(x)
          M UnuM = HPD_U(nu, 1);      // U_nu(x+mu)
          M UmuN = HPD_U(mu_, 2);     // U_mu(x+nu)
          M UmuN_ = HPD_U(mu_, 3);    // U_mu(x-nu)
          M UnuN_ = HPD_U(nu, 3);     // U_nu(x-nu)
          M UnuMN_ = HPD_U(nu, 4);    // U_nu(x+mu-nu)
          M Lnu0 = HPD_L(nu, 0);      // iLambda_nu(x)
          M LnuM = HPD_L(nu, 1);      // iLambda_nu(x+mu)
          M LmuN = HPD_L(mu_, 2);     // iLambda_mu(x+nu)
          M LmuN_ = HPD_L(mu_, 3);    // iLambda_mu(x-nu)
          M LnuN_ = HPD_L(nu, 3);     // iLambda_nu(x-nu)
          M LnuMN_ = HPD_L(nu, 4);    // iLambda_nu(x+mu-nu)
          // WL.StapleUpper(staple, U, mu, nu)
          M a = HasenOpaque(adj(Unu0));
          M b = HasenOpaque(HasenOpaque(adj(UmuN)) * a);
          M st = HasenOpaque(UnuM * b);
          // temp_Sigma = -rho_numu*staple*iLambda_nu;  AddLink
          M t = HasenOpaque((A.nrnm[jj] * st) * Lnu0);
          acc = HasenOpaque(acc + t);
          // temp_Sigma = rho_numu*Cshift(iLambda_nu, mu, 1)*staple;  AddLink
          t = HasenOpaque((A.rnm[jj] * LnuM) * st);
          acc = HasenOpaque(acc + t);
          // temp_Sigma = -rho_munu*staple*U_nu*Cshift(iLambda_mu, nu, 1)*adj(U_nu);  AddLink
          t = HasenOpaque((((A.nrmn[jj] * st) * Unu0) * LmuN) * HasenOpaque(adj(Unu0)));
          acc = HasenOpaque(acc + t);
          // The lower part, evaluated at y = x - nu (Cshift(temp_Sigma, nu, -1)):
          //   sh = Cshift(U_nu, mu, 1) -> U_nu(x+mu-nu); U_mu(y) = U_mu(x-nu); ...
          M ash = HasenOpaque(adj(UnuMN_));   // adj(sh_field)
          M aum = HasenOpaque(adj(UmuN_));    // adj(U_mu)
          // temp_Sigma = -rho_munu*adj(sh_field)*adj(U_mu)*iLambda_mu*U_nu;
          M l = HasenOpaque((((A.nrmn[jj] * ash) * aum) * LmuN_) * UnuN_);
          // temp_Sigma += rho_numu*adj(sh_field)*adj(U_mu)*iLambda_nu*U_nu;
          l = HasenOpaque(l + ((((A.rnm[jj] * ash) * aum) * LnuN_) * UnuN_));
          // u_tmp = adj(U_nu)*iLambda_nu; sh_field = Cshift(u_tmp, mu, 1)  (at y+mu = x+mu-nu)
          M ut = HasenOpaque(HasenOpaque(adj(UnuMN_)) * LnuMN_);
          // temp_Sigma += -rho_numu*sh_field*adj(U_mu)*U_nu;
          l = HasenOpaque(l + (((A.nrnm[jj] * ut) * aum) * UnuN_));
          // AddLink(SigmaTerm, Cshift(temp_Sigma, nu, -1), mu)
          acc = HasenOpaque(acc + l);
        }
        coalescedWrite(S_v[ss](A.mu), acc);
      });
#undef HPD_U
#undef HPD_L
    }
  }

  void Report(GridBase *grid) const
  {
    const long n = n_smear + n_force;
    if (grid->IsBoss() && HasenReportNow(n)) {
      std::cout << GridLogMessage << "[PaddedStout] smearings=" << n_smear << " pullbacks=" << n_force
                << " pad_s=" << t_pad << " staple_s=" << t_staple << " extract_s=" << t_extract
                << " stout_local_s=" << t_stout << " force_local_s=" << t_local << " deriv_s=" << t_deriv
                << " outer_s=" << t_outer << " (HASEN_GRID_PADDED_SMEAR on)" << std::endl;
    }
  }
};

// ---- the site-local stout algebra as one kernel per call ----
// Smear_Stout::exponentiate_iQ (with set_uw, set_fj) and SmearedConfiguration::set_iLambda are
// written as Lattice statements: each statement is one kernel over the lattice and each named
// field, function result and closure one device allocation (about 35 per direction for the
// exponential, about 70 for iLambda). The two functions below evaluate the same statements for
// one site and one direction on the scalar objects a lattice expression evaluates on, so a caller
// runs the whole per-direction body in one kernel with no temporary fields.
//
// Numerics: every value the Lattice code stores to a field (a named field, the result of adj,
// real, imag, pow, a function's returned field, an expression closed into a field) is a variable
// here, and a statement reads every occurrence of an operand through HasenOpaque (STOUT_LD
// below), so the compiler sees each statement as it does in a kernel of its own. A statement is copied operand
// for operand in the stock association. real, imag and pow, which the Lattice code applies per
// SIMD lane with Grid's functors, use the same functors. The scalars come in a struct captured
// by the kernel (run-time values on the device, as the scalars inside a lattice expression
// are), and the unit fields are built from them per thread. Statements set_iLambda repeats from
// set_fj (xi0, u2, w2, cos w, the two phases) are evaluated once: the same operands give the
// same values.
inline bool PaddedStoutSiteKernelsEnabled()
{
  static const bool on = HasenDefaultOnSwitch("HASEN_GRID_STOUT_SITE_KERNELS");  // default on
  return on;
}

struct StoutSiteScalars {
  Complex third = 1.0 / 3.0, half = 1.0 / 2.0;
  RealD one = 1.0;
  RealD p15 = 1.5;
  RealD c2 = 2.0, c3 = 3.0, c4 = 4.0, c6 = 6.0, c8 = 8.0, c9 = 9.0, c16 = 16.0, c24 = 24.0, c30 = 30.0;
  RealD m2 = -2.0, m3 = -3.0, m8 = -8.0;
};

// Lattice real(), imag() and pow() act per SIMD lane through Grid's functors. On the innermost
// element of a site object: the same functor for a scalar (a device thread holds one lane), the
// SIMD function for a SIMD word (a host thread holds them all).
template <class S>
accelerator_inline S StoutLaneReal(const S &z) { return RealFunctor<S>()(z); }
template <class S, class V>
accelerator_inline Grid_simd<S, V> StoutLaneReal(const Grid_simd<S, V> &z) { return real(z); }
template <class S>
accelerator_inline S StoutLaneImag(const S &z) { return ImagFunctor<S>()(z); }
template <class S, class V>
accelerator_inline Grid_simd<S, V> StoutLaneImag(const Grid_simd<S, V> &z) { return imag(z); }
template <class S>
accelerator_inline S StoutLanePow(const S &z, RealD y) { return PowRealFunctor<S>(y)(z); }
template <class S, class V>
accelerator_inline Grid_simd<S, V> StoutLanePow(const Grid_simd<S, V> &z, RealD y) { return pow(z, y); }

// What exponentiate_iQ leaves for its caller and for set_iLambda. LM is the object a kernel
// thread holds of one GaugeLinkField site, SC that of one LatticeComplex site.
template <class LM, class SC>
struct StoutSiteValues {
  LM iQ2, e_iQ;
  SC u, w, f0, f1, f2, xi0, u2, w2, cosw, emiu, e2iu;
  SC c0, c1, tmp, c0max, theta;  // set_uw's fields, kept for the stage-by-stage test
};

// The Lattice code's "unity = 1.0" fields as the objects of one kernel thread.
template <class LM, class SC>
accelerator_inline void StoutSiteUnits(const StoutSiteScalars &K, LM &unity, SC &one)
{
  zeroit(unity);
  for (int c = 0; c < Nc; c++) unity()()(c, c) = K.one;
  unity = HasenOpaque(unity);
  zeroit(one);
  one()()() = K.one;
  one = HasenOpaque(one);
}

// A statement of the Lattice code reads each operand from its field, and an operand that appears
// twice is read twice: the two reads go through two views, which the compiler cannot tell are
// the same field. STOUT_LD is one such read, the stored value through HasenOpaque. With one per
// operand occurrence nothing is shared or combined between two statements or two occurrences
// (a product of a matrix with itself is compiled as a product of two matrices, as it is in the
// Lattice code).
#define STOUT_LD(stored) HasenOpaque(stored)
// The Lattice code compiles each statement as a kernel of its own. STOUT_STMT gives a statement a
// function of its own, never inlined into the kernel that calls it: which of Grid's tensor
// functions the compiler inlines into a statement, and so which multiplies and adds it fuses,
// depends on the size of the function around it, and inside one large kernel the same statement
// does not always come out as it does alone.
template <class F>
accelerator __attribute__((noinline)) auto StoutStatement(const F &f) -> decltype(f())
{
  return f();
}
#define STOUT_STMT(expr) StoutStatement([&]() { return (expr); })
// The operands most statements read.
#define LD_u STOUT_LD(v.u)
#define LD_w STOUT_LD(v.w)
#define LD_u2 STOUT_LD(v.u2)
#define LD_w2 STOUT_LD(v.w2)
#define LD_cosw STOUT_LD(v.cosw)
#define LD_emiu STOUT_LD(v.emiu)
#define LD_e2iu STOUT_LD(v.e2iu)
#define LD_xi0 STOUT_LD(v.xi0)

// The statements of the callers around exponentiate_iQ and set_iLambda, each a function of its
// own for the same reason: adj(a); Ta(c a); a b; sp e + cd il.
template <class LM>
accelerator __attribute__((noinline)) LM StoutSiteAdj(const LM &a)
{
  return adj(STOUT_LD(a));
}
template <class LM>
accelerator __attribute__((noinline)) LM StoutSiteTaProduct(const LM &c, const LM &a)
{
  return Ta(STOUT_LD(c) * STOUT_LD(a));
}
template <class LM>
accelerator __attribute__((noinline)) LM StoutSiteProduct(const LM &a, const LM &b)
{
  return STOUT_LD(a) * STOUT_LD(b);
}
template <class LM>
accelerator __attribute__((noinline)) LM StoutSiteSigma(const LM &sp, const LM &e, const LM &cd, const LM &il)
{
  return STOUT_LD(sp) * STOUT_LD(e) + STOUT_LD(cd) * STOUT_LD(il);
}

// exponentiate_iQ(e_iQ, iQ): v.e_iQ = exp(iQ) for the anti-Hermitian traceless iQ.
template <class LM, class SC>
accelerator_inline void StoutSiteExp(const StoutSiteScalars &K, const LM &unity, const SC &one, const LM &iQ,
                                     StoutSiteValues<LM, SC> &v)
{
  v.iQ2 = STOUT_STMT(STOUT_LD(iQ) * STOUT_LD(iQ));
  const LM iQ3 = STOUT_STMT(STOUT_LD(iQ) * STOUT_LD(v.iQ2));

  // set_uw(u, w, iQ2, iQ3)
  const SC tr3 = STOUT_STMT(trace(STOUT_LD(iQ3)));
  SC im3 = STOUT_LD(tr3);
  im3()()() = StoutLaneImag(im3()()());                 // imag(trace(iQ3))
  v.c0 = STOUT_STMT(-STOUT_LD(im3) * K.third);
  const SC tr2 = STOUT_STMT(trace(STOUT_LD(v.iQ2)));
  SC re2 = STOUT_LD(tr2);
  re2()()() = StoutLaneReal(re2()()());                 // real(trace(iQ2))
  v.c1 = STOUT_STMT(-STOUT_LD(re2) * K.half);
  v.tmp = STOUT_STMT(STOUT_LD(v.c1) * K.third);
  SC pw = STOUT_LD(v.tmp);
  pw()()() = StoutLanePow(pw()()(), K.p15);             // pow(tmp, 1.5)
  v.c0max = STOUT_STMT(K.c2 * STOUT_LD(pw));
  v.theta = STOUT_STMT(acos(STOUT_LD(v.c0) / STOUT_LD(v.c0max)) * K.third);
  v.u = STOUT_STMT(sqrt(STOUT_LD(v.tmp)) * cos(STOUT_LD(v.theta)));
  v.w = STOUT_STMT(sqrt(STOUT_LD(v.c1)) * sin(STOUT_LD(v.theta)));

  // set_fj(f0, f1, f2, u, w)
  v.xi0 = STOUT_STMT(sin(LD_w) / LD_w);                 // func_xi0(w)
  v.u2 = STOUT_STMT(LD_u * LD_u);
  v.w2 = STOUT_STMT(LD_w * LD_w);
  v.cosw = STOUT_STMT(cos(LD_w));
  const SC ixi0 = STOUT_STMT(timesI(LD_xi0));
  v.emiu = STOUT_STMT(cos(LD_u) - timesI(sin(LD_u)));
  v.e2iu = STOUT_STMT(cos(K.c2 * LD_u) + timesI(sin(K.c2 * LD_u)));
  const SC h0 = STOUT_STMT(LD_e2iu * (LD_u2 - LD_w2) +
                           LD_emiu * ((K.c8 * LD_u2 * LD_cosw) + (K.c2 * LD_u * (K.c3 * LD_u2 + LD_w2) * STOUT_LD(ixi0))));
  const SC h1 = STOUT_STMT(LD_e2iu * (K.c2 * LD_u) -
                           LD_emiu * ((K.c2 * LD_u * LD_cosw) - (K.c3 * LD_u2 - LD_w2) * STOUT_LD(ixi0)));
  const SC h2 = STOUT_STMT(LD_e2iu - LD_emiu * (LD_cosw + (K.c3 * LD_u) * STOUT_LD(ixi0)));
  const SC fden = STOUT_STMT(STOUT_LD(one) / (K.c9 * LD_u2 - LD_w2));
  v.f0 = STOUT_STMT(STOUT_LD(h0) * STOUT_LD(fden));
  v.f1 = STOUT_STMT(STOUT_LD(h1) * STOUT_LD(fden));
  v.f2 = STOUT_STMT(STOUT_LD(h2) * STOUT_LD(fden));

  v.e_iQ = STOUT_STMT(STOUT_LD(v.f0) * STOUT_LD(unity) + timesMinusI(STOUT_LD(v.f1)) * STOUT_LD(iQ) -
                      STOUT_LD(v.f2) * STOUT_LD(v.iQ2));
}

// The fields of set_iLambda, one per Lattice statement (b1j, b2j after their "*= fden").
template <class LM, class SC>
struct StoutSiteLambdaValues {
  SC xi1, r01, r11, r21, r02, r12, r22, fden, b10, b11, b12, b20, b21, b22, tr1, tr2;
  LM B1, B2, USigmap, QUS, USQ, iGamma;
};

// set_iLambda(iLambda, e_iQ, iQ, Sigmap, GaugeK) after its exponential (v from StoutSiteExp(iQ)).
template <class LM, class SC>
accelerator_inline void StoutSiteLambda(const StoutSiteScalars &K, const LM &unity, const SC &one, const LM &iQ,
                                        const LM &Sigmap, const LM &GaugeK, const StoutSiteValues<LM, SC> &v,
                                        StoutSiteLambdaValues<LM, SC> &s, LM &iLambda)
{
  s.xi1 = STOUT_STMT(cos(LD_w) / (LD_w * LD_w) - sin(LD_w) / (LD_w * LD_w * LD_w));  // func_xi1(w)
#define LD_xi1 STOUT_LD(s.xi1)

  // The first factor goes through HasenOpaque before its product: the Lattice kernel of this
  // statement, the largest of the function, does not fuse across that point, and without the
  // barrier this function does (found by trying each sub-expression; the stage-by-stage lines of
  // production/hasen/tests/test_cmunu_stencil.cc check it).
  s.r01 = STOUT_STMT(HasenOpaque(K.c2 * LD_u + timesI(K.c2 * (LD_u2 - LD_w2))) * LD_e2iu +
                     LD_emiu * ((K.c16 * LD_u * LD_cosw + K.c2 * LD_u * (K.c3 * LD_u2 + LD_w2) * LD_xi0) +
                                timesI(K.m8 * LD_u2 * LD_cosw + K.c2 * (K.c9 * LD_u2 + LD_w2) * LD_xi0)));
  s.r11 = STOUT_STMT((K.c2 * STOUT_LD(one) + timesI(K.c4 * LD_u)) * LD_e2iu +
                     LD_emiu * ((K.m2 * LD_cosw + (K.c3 * LD_u2 - LD_w2) * LD_xi0) +
                                timesI((K.c2 * LD_u * LD_cosw + K.c6 * LD_u * LD_xi0))));
  s.r21 = STOUT_STMT(K.c2 * timesI(LD_e2iu) + LD_emiu * (K.m3 * LD_u * LD_xi0 + timesI(LD_cosw - K.c3 * LD_xi0)));
  s.r02 = STOUT_STMT(K.m2 * LD_e2iu + LD_emiu * (K.m8 * LD_u2 * LD_xi0 +
                                                 timesI(K.c2 * LD_u * (LD_cosw + LD_xi0 + K.c3 * LD_u2 * LD_xi1))));
  s.r12 = STOUT_STMT(LD_emiu * (K.c2 * LD_u * LD_xi0 + timesI(-LD_cosw - LD_xi0 + K.c3 * LD_u2 * LD_xi1)));
  s.r22 = STOUT_STMT(LD_emiu * (LD_xi0 - timesI(K.c3 * LD_u * LD_xi1)));

  s.fden = STOUT_STMT(STOUT_LD(one) / (K.c2 * (K.c9 * LD_u2 - LD_w2) * (K.c9 * LD_u2 - LD_w2)));

  s.b10 = STOUT_STMT(K.c2 * LD_u * STOUT_LD(s.r01) + (K.c3 * LD_u2 - LD_w2) * STOUT_LD(s.r02) -
                     (K.c30 * LD_u2 + K.c2 * LD_w2) * STOUT_LD(v.f0));
  s.b11 = STOUT_STMT(K.c2 * LD_u * STOUT_LD(s.r11) + (K.c3 * LD_u2 - LD_w2) * STOUT_LD(s.r12) -
                     (K.c30 * LD_u2 + K.c2 * LD_w2) * STOUT_LD(v.f1));
  s.b12 = STOUT_STMT(K.c2 * LD_u * STOUT_LD(s.r21) + (K.c3 * LD_u2 - LD_w2) * STOUT_LD(s.r22) -
                     (K.c30 * LD_u2 + K.c2 * LD_w2) * STOUT_LD(v.f2));
  s.b20 = STOUT_STMT(STOUT_LD(s.r01) - (K.c3 * LD_u) * STOUT_LD(s.r02) - (K.c24 * LD_u) * STOUT_LD(v.f0));
  s.b21 = STOUT_STMT(STOUT_LD(s.r11) - (K.c3 * LD_u) * STOUT_LD(s.r12) - (K.c24 * LD_u) * STOUT_LD(v.f1));
  s.b22 = STOUT_STMT(STOUT_LD(s.r21) - (K.c3 * LD_u) * STOUT_LD(s.r22) - (K.c24 * LD_u) * STOUT_LD(v.f2));
  s.b10 = STOUT_STMT(STOUT_LD(s.b10) * STOUT_LD(s.fden));
  s.b11 = STOUT_STMT(STOUT_LD(s.b11) * STOUT_LD(s.fden));
  s.b12 = STOUT_STMT(STOUT_LD(s.b12) * STOUT_LD(s.fden));
  s.b20 = STOUT_STMT(STOUT_LD(s.b20) * STOUT_LD(s.fden));
  s.b21 = STOUT_STMT(STOUT_LD(s.b21) * STOUT_LD(s.fden));
  s.b22 = STOUT_STMT(STOUT_LD(s.b22) * STOUT_LD(s.fden));

  s.B1 = STOUT_STMT(STOUT_LD(s.b10) * STOUT_LD(unity) + timesMinusI(STOUT_LD(s.b11)) * STOUT_LD(iQ) -
                    STOUT_LD(s.b12) * STOUT_LD(v.iQ2));
  s.B2 = STOUT_STMT(STOUT_LD(s.b20) * STOUT_LD(unity) + timesMinusI(STOUT_LD(s.b21)) * STOUT_LD(iQ) -
                    STOUT_LD(s.b22) * STOUT_LD(v.iQ2));
  s.USigmap = STOUT_STMT(STOUT_LD(GaugeK) * STOUT_LD(Sigmap));
  s.tr1 = STOUT_STMT(trace(STOUT_LD(s.USigmap) * STOUT_LD(s.B1)));
  s.tr2 = STOUT_STMT(trace(STOUT_LD(s.USigmap) * STOUT_LD(s.B2)));
  s.QUS = STOUT_STMT(STOUT_LD(iQ) * STOUT_LD(s.USigmap));
  s.USQ = STOUT_STMT(STOUT_LD(s.USigmap) * STOUT_LD(iQ));
  s.iGamma = STOUT_STMT(STOUT_LD(s.tr1) * STOUT_LD(iQ) - timesI(STOUT_LD(s.tr2)) * STOUT_LD(v.iQ2) +
                        timesI(STOUT_LD(v.f1)) * STOUT_LD(s.USigmap) + STOUT_LD(v.f2) * STOUT_LD(s.QUS) +
                        STOUT_LD(v.f2) * STOUT_LD(s.USQ));
  iLambda = STOUT_STMT(Ta(STOUT_LD(s.iGamma)));
#undef LD_xi1
}
#undef LD_u
#undef LD_w
#undef LD_u2
#undef LD_w2
#undef LD_cosw
#undef LD_emiu
#undef LD_e2iu
#undef LD_xi0

template <class Gimpl>
class PaddedSmearedConfiguration : public SmearedConfiguration<Gimpl> {
 public:
  INHERIT_GIMPL_TYPES(Gimpl);
  typedef SmearedConfiguration<Gimpl> Base;

  PaddedSmearedConfiguration(GridCartesian *UGrid, unsigned int Nsmear, Smear_Stout<Gimpl> &Stout)
      : Base(UGrid, Nsmear, Stout)
  {
    const std::vector<double> &rho = Stout.SmearRho;
    fast_ = Gimpl::isPeriodicGaugeField() && (rho.size() == (size_t)(Nd * Nd));
    for (int mu = 0; mu < Nd; mu++)
      for (int nu = 0; nu < Nd; nu++) {
        rho_[mu][nu] = fast_ ? rho[mu + Nd * nu] : 0.0;
        if (fast_ && mu != nu && rho_[mu][nu] == 0.0) fast_ = false;  // an orthogonal direction
      }
    if (UGrid->IsBoss())
      std::cout << GridLogMessage << "HASEN_GRID_PADDED_SMEAR on (default, =0 runs the stock code): "
                << (fast_ ? "padded-cell stout smearing and pullback ON"
                          : "the stout smearing is not the supported case (default Smear_Stout, periodic Gimpl,"
                            " no orthogonal direction): stock SmearedConfiguration code used")
                << std::endl;
  }

 protected:
  PaddedStoutKernels<Gimpl> &K(GridBase *grid) const { return PaddedStoutKernels<Gimpl>::Instance(grid); }

  // Smear_APE::smear(C, U), padded: Upad is U padded by the caller (the pullback keeps its Upad
  // for the derivative as well).
  void ApeSmear(GaugeField &C, const GaugeField &Upad) const
  {
    auto &k = K(C.Grid());
    double t0 = usecond();
    GaugeField Cpad(k.PaddedGrid());
    k.ApeStaples(Upad, rho_, Cpad);
    double t1 = usecond();
    C = k.S->Extract(Cpad);
    double t2 = usecond();
    k.t_staple += (t1 - t0) * 1e-6;
    k.t_extract += (t2 - t1) * 1e-6;
  }

 public:
  // Public: a function that holds a device kernel cannot be a protected or private member.
  // In the two kernels below M2 is what a kernel thread reads of one direction of a GaugeField
  // site, LM the same as a GaugeLinkField site and SC the matching LatticeComplex site.

  // The loop over mu of Smear_Stout::smear in one kernel, every direction of u_smr written:
  //   iQ = Ta(C_mu adj(U_mu));  u_smr_mu = exp(iQ) U_mu.
  void StoutLinksSite(GaugeField &u_smr, const GaugeField &U, const GaugeField &C) const
  {
    GridBase *grid = U.Grid();
    conformable(grid, C.Grid());
    conformable(grid, u_smr.Grid());
    const StoutSiteScalars sc;
    autoView(U_v, U, AcceleratorRead);
    autoView(C_v, C, AcceleratorRead);
    autoView(S_v, u_smr, AcceleratorWriteDiscard);
    accelerator_for(ss, grid->oSites(), (size_t)grid->Nsimd(), {
      typedef decltype(coalescedRead(U_v[0](0))) M2;
      typedef iScalar<M2> LM;
      typedef decltype(trace(LM())) SC;
      LM unity;
      SC one;
      StoutSiteUnits(sc, unity, one);
      for (int mu = 0; mu < Nd; mu++) {
        LM Umu, Cmu, Udag, iQ, t;
        Umu() = coalescedRead(U_v[ss](mu));
        Cmu() = coalescedRead(C_v[ss](mu));
        Udag = StoutSiteAdj(Umu);
        iQ = StoutSiteTaProduct(Cmu, Udag);
        StoutSiteValues<LM, SC> v;
        StoutSiteExp(sc, unity, one, iQ, v);
        t = StoutSiteProduct(v.e_iQ, Umu);
        coalescedWrite(S_v[ss](mu), t());
      }
    });
  }

  // The loop over mu of AnalyticSmearedForce before the derivative of the staples, in one kernel,
  // every direction of SigmaK and iLambda written:
  //   iQ = Ta(C_mu adj(U_mu));  iLambda_mu, exp(iQ) from set_iLambda;
  //   SigmaK_mu = SigmaKPrime_mu exp(iQ) + adj(C_mu) iLambda_mu.
  void ForceLocalSite(GaugeField &SigmaK, GaugeField &iLambda, const GaugeField &C, const GaugeField &GaugeK,
                      const GaugeField &SigmaKPrime) const
  {
    GridBase *grid = GaugeK.Grid();
    conformable(grid, C.Grid());
    conformable(grid, SigmaKPrime.Grid());
    conformable(grid, SigmaK.Grid());
    conformable(grid, iLambda.Grid());
    const StoutSiteScalars sc;
    autoView(U_v, GaugeK, AcceleratorRead);
    autoView(C_v, C, AcceleratorRead);
    autoView(P_v, SigmaKPrime, AcceleratorRead);
    autoView(S_v, SigmaK, AcceleratorWriteDiscard);
    autoView(L_v, iLambda, AcceleratorWriteDiscard);
    accelerator_for(ss, grid->oSites(), (size_t)grid->Nsimd(), {
      typedef decltype(coalescedRead(U_v[0](0))) M2;
      typedef iScalar<M2> LM;
      typedef decltype(trace(LM())) SC;
      LM unity;
      SC one;
      StoutSiteUnits(sc, unity, one);
      for (int mu = 0; mu < Nd; mu++) {
        LM Umu, Cmu, Sp, Udag, iQ, iL, Cdag, t;
        Umu() = coalescedRead(U_v[ss](mu));
        Cmu() = coalescedRead(C_v[ss](mu));
        Sp() = coalescedRead(P_v[ss](mu));
        Udag = StoutSiteAdj(Umu);
        iQ = StoutSiteTaProduct(Cmu, Udag);
        StoutSiteValues<LM, SC> v;
        StoutSiteExp(sc, unity, one, iQ, v);
        StoutSiteLambdaValues<LM, SC> s;
        StoutSiteLambda(sc, unity, one, iQ, Sp, Umu, v, s, iL);
        Cdag = StoutSiteAdj(Cmu);
        t = StoutSiteSigma(Sp, v.e_iQ, Cdag, iL);
        coalescedWrite(S_v[ss](mu), t());
        coalescedWrite(L_v[ss](mu), iL());
      }
    });
  }

 protected:
  // Smear_Stout::smear(u_smr, U), statement by statement, with the padded staples and the
  // coalesced peek/poke. OrthogDim is -1 here (checked in the constructor).
  void StoutSmear(GaugeField &u_smr, const GaugeField &U) const
  {
    GridBase *grid = U.Grid();
    auto &k = K(grid);
    GaugeField C(grid);

    std::cout << GridLogDebug << "Stout smearing started\n";

    double t0 = usecond();
    {
      GaugeField Upad = k.S->Pad(U);
      k.t_pad += (usecond() - t0) * 1e-6;
      ApeSmear(C, Upad);
    }
    double t1 = usecond();
    if (PaddedStoutSiteKernelsEnabled()) {
      StoutLinksSite(u_smr, U, C);
    } else {
      GaugeLinkField tmp(grid), iq_mu(grid), Umu(grid);
      u_smr = U;
      for (int mu = 0; mu < Nd; mu++) {
        HasenPeekLorentz(Umu, U, mu);
        HasenPeekLorentz(tmp, C, mu);
        iq_mu = Ta(tmp * adj(Umu));
        this->StoutSmearing->exponentiate_iQ(tmp, iq_mu);
        GaugeLinkField t = tmp * Umu;
        HasenPokeLorentz(u_smr, t, mu);
      }
    }
    k.t_stout += (usecond() - t1) * 1e-6;
    std::cout << GridLogDebug << "Stout smearing completed\n";
  }

  void fill_smearedSet(GaugeField &U) override
  {
    if (!fast_) {
      Base::fill_smearedSet(U);
      return;
    }
    this->ThinLinks = &U;
    if (this->ThinLinks == NULL)
      std::cout << GridLogError << "[SmearedConfiguration] Error in ThinLinks pointer\n";
    if (this->smearingLevels > 0) {
      std::cout << GridLogDebug << "[SmearedConfiguration] Filling SmearedSet\n";
      GaugeField previous_u(this->ThinLinks->Grid());
      previous_u = *this->ThinLinks;
      for (int smearLvl = 0; smearLvl < (int)this->smearingLevels; ++smearLvl) {
        StoutSmear(this->SmearedSet[smearLvl], previous_u);
        previous_u = this->SmearedSet[smearLvl];
        // For debug purposes (the stock code computes it unconditionally; only the Debug
        // stream reads it)
        if (GridLogDebug.isActive()) {
          RealD impl_plaq = WilsonLoops<Gimpl>::avgPlaquette(previous_u);
          std::cout << GridLogDebug << "[SmearedConfiguration] Plaq: " << impl_plaq << std::endl;
        }
      }
      auto &k = K(U.Grid());
      k.n_smear++;
      k.Report(U.Grid());
    }
  }

  GaugeField AnalyticSmearedForce(const GaugeField &SigmaKPrime, const GaugeField &GaugeK) const override
  {
    if (!fast_) return Base::AnalyticSmearedForce(SigmaKPrime, GaugeK);
    GridBase *grid = GaugeK.Grid();
    auto &k = K(grid);
    GaugeField SigmaK(grid), iLambda(grid);

    double t0 = usecond();
    GaugeField Upad = k.S->Pad(GaugeK);  // for the staples and the derivative
    k.t_pad += (usecond() - t0) * 1e-6;
    {
      GaugeField C(grid);
      ApeSmear(C, Upad);  // StoutSmearing->BaseSmear(C, GaugeK)
      double t1 = usecond();
      if (PaddedStoutSiteKernelsEnabled()) {
        ForceLocalSite(SigmaK, iLambda, C, GaugeK, SigmaKPrime);
      } else {
        GaugeLinkField iLambda_mu(grid);
        GaugeLinkField iQ(grid), e_iQ(grid);
        GaugeLinkField SigmaKPrime_mu(grid);
        GaugeLinkField GaugeKmu(grid), Cmu(grid);
        SigmaK = Zero();
        iLambda = Zero();
        for (int mu = 0; mu < Nd; mu++) {
          HasenPeekLorentz(Cmu, C, mu);
          HasenPeekLorentz(GaugeKmu, GaugeK, mu);
          HasenPeekLorentz(SigmaKPrime_mu, SigmaKPrime, mu);
          iQ = Ta(Cmu * adj(GaugeKmu));
          this->set_iLambda(iLambda_mu, e_iQ, iQ, SigmaKPrime_mu, GaugeKmu);
          GaugeLinkField t = SigmaKPrime_mu * e_iQ + adj(Cmu) * iLambda_mu;
          HasenPokeLorentz(SigmaK, t, mu);
          HasenPokeLorentz(iLambda, iLambda_mu, mu);
        }
      }
      k.t_local += (usecond() - t1) * 1e-6;
    }
    // StoutSmearing->derivative(SigmaK, iLambda, GaugeK)
    double t2 = usecond();
    GaugeField Lpad = k.S->Pad(iLambda);
    double t3 = usecond();
    GaugeField Spad(k.PaddedGrid());
    k.S->InsertInterior(SigmaK, Spad);
    k.ApeDerivative(Upad, Lpad, rho_, Spad);
    double t4 = usecond();
    SigmaK = k.S->Extract(Spad);
    double t5 = usecond();
    k.t_pad += (t3 - t2) * 1e-6;
    k.t_deriv += (t4 - t3) * 1e-6;
    k.t_extract += (t5 - t4) * 1e-6;
    return SigmaK;
  }

 public:
  void smeared_force(GaugeField &SigmaTilde) override
  {
    if (!fast_) {
      Base::smeared_force(SigmaTilde);
      return;
    }
    const unsigned int L = this->smearingLevels;
    if (L > 0) {
      double start = usecond();
      GridBase *grid = SigmaTilde.Grid();
      auto &k = K(grid);
      GaugeField force = SigmaTilde;  // actually = U*SigmaTilde
      GaugeLinkField tmp_mu(grid), pa(grid), pb(grid);

      for (int mu = 0; mu < Nd; mu++) {
        // to get just SigmaTilde
        HasenPeekLorentz(pa, this->SmearedSet[L - 1], mu);
        HasenPeekLorentz(pb, force, mu);
        tmp_mu = adj(pa) * pb;
        HasenPokeLorentz(force, tmp_mu, mu);
      }
      double ta = usecond();

      for (int ismr = (int)L - 1; ismr > 0; --ismr)
        force = AnalyticSmearedForce(force, this->get_smeared_conf(ismr - 1));

      force = AnalyticSmearedForce(force, *this->ThinLinks);

      double tb = usecond();
      for (int mu = 0; mu < Nd; mu++) {
        HasenPeekLorentz(pa, *this->ThinLinks, mu);
        HasenPeekLorentz(pb, force, mu);
        tmp_mu = pa * pb;
        HasenPokeLorentz(SigmaTilde, tmp_mu, mu);
      }
      double end = usecond();
      k.t_outer += ((ta - start) + (end - tb)) * 1e-6;
      double time = (end - start) / 1e3;
      std::cout << GridLogMessage << " GaugeConfiguration: Smeared Force chain rule took " << time << " ms" << std::endl;
      k.n_force++;
      k.Report(grid);
    }  // if smearingLevels = 0 do nothing
    SigmaTilde = Gimpl::projectForce(SigmaTilde);  // Ta
  }

  bool Fast() const { return fast_; }

 private:
  bool fast_ = false;
  RealD rho_[Nd][Nd];
};

#undef STOUT_STMT
#undef STOUT_LD

NAMESPACE_END(Grid);
