// test_cmunu_stencil.cc  (acceptance test of the clover insertion variants, padded stout
//                         smearing and maxLocalNorm2)
//
// Standalone check of hasen/clover_cmunu.h against the stock clover insertion
// WilsonCloverHelpers<WilsonImplR>::Cmunu (the 31-Cshift chain) it replaces, of
// hasen/padded_stout.h against the stock stout smearing, and of Grid's maxLocalNorm2, before any
// HMC run ("the driver" below: production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc).
// Random SU(3) links (scaled by -0.5, the operator's doubled-link normalisation; irrelevant to
// the algebra) and six random gaussian colour-matrix lambdas, one per unordered pair as the
// callers build them. For all 12 ordered (mu,nu):
//   1. STAGE 1 full (HASEN_GRID_CLOVER_STAPLE_CACHE=1): cache.Cmunu vs the chain, first on a
//      cache miss (Prepare builds), then on a hit. max |diff| and |diff|/|ref| per pair.
//   2. STAGE 1 lean (HASEN_GRID_CLOVER_STAPLE_CACHE_LEAN=1): the same.
//   3. The callers' whole pass, force_mu = - sum_nu f_{mu nu} Cmunu(...), chain vs each variant.
//   4. STAGE 2 (HASEN_GRID_CLOVER_STENCIL=1): CloverCmunuStencil::ForceMu, the same pass as one
//      PaddedCell exchange per field + site-local kernels; max |diff| and rel per force_mu.
//   5. padded_stout.h: PaddedSmearedConfiguration vs the stock
//      SmearedConfiguration, smeared links and smeared_force of a random force, 1 and 2 levels.
//   5b. padded_stout.h's site kernels (StoutSiteExp, StoutSiteLambda) against the Lattice
//      statements of exponentiate_iQ and set_iLambda, one STOUTSTAGE line per statement: on a
//      CUDA build every line should read max_abs_diff=0. Diagnostic lines; they say which
//      statement parts from the Lattice code when check 5 is not exact.
//   6. Grid's maxLocalNorm2 (a device maximum per outer site) vs a host site-by-site loop.
// Expect max |diff| = 0 for both stages (bit-identical; stage 2 through its Opaque barriers).
// PASS needs stage 1 exact, |ref| > 0, no NaN, stage 2 within 1e-14 relative on every force_mu
// (the bound if not exact; the line says "(exact)" when max |diff| = 0), and checks 5 and 6 as
// their sections state (5: rel <= 1e-14 and the padded path taken; 6: equal maxima).
// Timings (s per 12-pair pass, mean of --reps): chain, full miss, full hit, lean miss, lean hit,
// stage 2 with a link miss and a link hit.
// Comms timing for stage 2 (COMMS lines): one Cshift of a colour-matrix field per direction and
// sign, vs one PaddedCell Exchange / ExchangePeriodic at depth 1 and 2, and the build time of a
// GeneralLocalStencil table of 27 entries on the depth-1 padded grid (all 27 are the zero shift:
// it times a table of that size, not the 27-point neighbour footprint). Timings only, apart from
// one check that PASS needs: Extract of the exchanged padded field gives the field back exactly.
//
// Usage (4 GPUs, one rank per GPU):
//   test_cmunu_stencil --grid 16.16.16.48 --mpi 1.1.2.2 [--reps 3]

#include <Grid/Grid.h>

#include <Grid/qcd/action/pseudofermion/hasen/fused_clover_force.h>
#include <Grid/qcd/action/pseudofermion/hasen/clover_cmunu.h>
#include <Grid/qcd/action/pseudofermion/hasen/padded_stout.h>

#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace Grid;

namespace {

typedef WilsonImplR Impl;
typedef typename Impl::GaugeLinkField GLF;

int arg_int(int argc, char **argv, const std::string &opt, int fallback)
{
  if (!GridCmdOptionExists(argv, argv + argc, opt)) return fallback;
  return std::stoi(GridCmdOptionPayload(argv, argv + argc, opt));
}

// max over all sites and colour entries of |a - b|, global.
double max_abs_diff(const GLF &a, const GLF &b)
{
  GLF d(a.Grid());
  d = a - b;
  std::vector<typename GLF::scalar_object> host(a.Grid()->lSites());
  unvectorizeToLexOrdArray(host, d);
  double m = 0.0;
  for (const auto &s : host)
    for (int i = 0; i < Nc; i++)
      for (int j = 0; j < Nc; j++) {
        const double re = s()()(i, j).real(), im = s()()(i, j).imag();
        m = std::max(m, std::sqrt(re * re + im * im));
      }
  a.Grid()->GlobalMax(m);
  return m;
}

// The global maximum of the site norm2 by a host loop over every local site: the reference
// for Grid's maxLocalNorm2.
template <class vobj>
double host_max_local_norm2(const Lattice<vobj> &arg)
{
  typedef typename vobj::tensor_reduced vscalar;
  typedef typename vscalar::scalar_object scalar;
  Lattice<vscalar> inner = localNorm2(arg);
  GridBase *grid = arg.Grid();
  RealD max = 0.0;
  {
    autoView(inner_v, inner, CpuRead);
    for (int l = 0; l < grid->lSites(); l++) {
      Coordinate coor;
      scalar val;
      grid->LocalIndexToLocalCoor(l, coor);
      peekLocalSite(val, inner_v, coor);
      const RealD r = real(TensorRemove(val));
      if ((l == 0) || (r > max)) max = r;
    }
  }
  grid->GlobalMax(max);
  return max;
}

double rel_diff(const GLF &a, const GLF &ref)
{
  GLF d(ref.Grid());
  d = a - ref;
  return std::sqrt(norm2(d) / norm2(ref));
}

// max |real word| of a - b over all sites, global; and |a - b| / |b|. Any field type.
template <class F>
void field_diff(const F &a, const F &ref, double &maxabs, double &rel)
{
  F d(ref.Grid());
  d = a - ref;
  double m = 0.0;
  {
    autoView(v, d, CpuRead);
    typedef typename F::scalar_type S;
    typedef typename S::value_type R;
    const R *p = (const R *)&v[0];
    const size_t n = (size_t)d.Grid()->oSites() * sizeof(typename F::vector_object) / sizeof(R);
    for (size_t i = 0; i < n; ++i) m = std::max(m, (double)std::fabs(p[i]));
  }
  d.Grid()->GlobalMax(m);
  maxabs = m;
  const double nr = norm2(ref);
  rel = nr > 0 ? std::sqrt(norm2(d) / nr) : std::sqrt(norm2(d));
}

const int sigma_idx[4][4] = {{-1, 0, 1, 2}, {0, -1, 3, 4}, {1, 3, -1, 5}, {2, 4, 5, -1}};

// The complex fields of Smear_Stout::set_uw and set_fj, one per Lattice statement that
// StoutSiteExp (padded_stout.h) reproduces, in the order the statements run.
#define STOUT_STAGES(F) \
  F(c0) F(c1) F(tmp) F(c0max) F(theta) F(u) F(w) F(xi0) F(u2) F(w2) F(cosw) F(emiu) F(e2iu) F(f0) F(f1) F(f2)
#define STOUT_STAGE_MEMBER(n) LatticeComplex n;
#define STOUT_STAGE_INIT(n) n(g),
#define STOUT_STAGE_VIEW(n) autoView(n##_v, S.n, AcceleratorWriteDiscard);
#define STOUT_STAGE_WRITE(n) coalescedWrite(n##_v[ss], v.n);
struct StoutStageFields {
  STOUT_STAGES(STOUT_STAGE_MEMBER)
  GLF iQ2, e_iQ;
  explicit StoutStageFields(GridBase *g) : STOUT_STAGES(STOUT_STAGE_INIT) iQ2(g), e_iQ(g) {}
};

// StoutSiteExp on every site of iQ, every stage written to a field.
void stout_site_stages(const GLF &iQ, StoutStageFields &S)
{
  GridBase *grid = iQ.Grid();
  const StoutSiteScalars sc;
  autoView(q_v, iQ, AcceleratorRead);
  autoView(q2_v, S.iQ2, AcceleratorWriteDiscard);
  autoView(e_v, S.e_iQ, AcceleratorWriteDiscard);
  STOUT_STAGES(STOUT_STAGE_VIEW)
  accelerator_for(ss, grid->oSites(), (size_t)grid->Nsimd(), {
    typedef decltype(coalescedRead(q_v[0])) LM;
    typedef decltype(trace(LM())) SC;
    LM unity;
    SC one;
    StoutSiteUnits(sc, unity, one);
    const LM q = coalescedRead(q_v[ss]);
    StoutSiteValues<LM, SC> v;
    StoutSiteExp(sc, unity, one, q, v);
    coalescedWrite(q2_v[ss], v.iQ2);
    coalescedWrite(e_v[ss], v.e_iQ);
    STOUT_STAGES(STOUT_STAGE_WRITE)
  });
}

// The fields of SmearedConfiguration::set_iLambda, one per Lattice statement that
// StoutSiteLambda reproduces, and the SigmaK statement of AnalyticSmearedForce after it.
#define STOUT_LSTAGES_C(F) \
  F(xi1) F(r01) F(r11) F(r21) F(r02) F(r12) F(r22) F(fden) F(b10) F(b11) F(b12) F(b20) F(b21) F(b22) F(tr1) F(tr2)
#define STOUT_LSTAGES_M(F) F(B1) F(B2) F(USigmap) F(QUS) F(USQ) F(iGamma)
#define STOUT_LSTAGE_MEMBER_M(n) GLF n;
#define STOUT_LSTAGE_VIEW(n) autoView(n##_v, L.n, AcceleratorWriteDiscard);
#define STOUT_LSTAGE_WRITE(n) coalescedWrite(n##_v[ss], s.n);
struct StoutLambdaFields {
  STOUT_LSTAGES_C(STOUT_STAGE_MEMBER)
  STOUT_LSTAGES_M(STOUT_LSTAGE_MEMBER_M)
  GLF iLambda, SigmaK;
  explicit StoutLambdaFields(GridBase *g)
      : STOUT_LSTAGES_C(STOUT_STAGE_INIT) STOUT_LSTAGES_M(STOUT_STAGE_INIT) iLambda(g), SigmaK(g) {}
};

// StoutSiteExp, StoutSiteLambda and the SigmaK statement on every site, as
// PaddedSmearedConfiguration::ForceLocalSite runs them, every stage written to a field.
void stout_site_lambda(const GLF &iQ, const GLF &Sigmap, const GLF &GaugeK, const GLF &Cmu, StoutLambdaFields &L)
{
  GridBase *grid = iQ.Grid();
  const StoutSiteScalars sc;
  autoView(q_v, iQ, AcceleratorRead);
  autoView(p_v, Sigmap, AcceleratorRead);
  autoView(g_v, GaugeK, AcceleratorRead);
  autoView(c_v, Cmu, AcceleratorRead);
  autoView(l_v, L.iLambda, AcceleratorWriteDiscard);
  autoView(k_v, L.SigmaK, AcceleratorWriteDiscard);
  STOUT_LSTAGES_C(STOUT_LSTAGE_VIEW)
  STOUT_LSTAGES_M(STOUT_LSTAGE_VIEW)
  accelerator_for(ss, grid->oSites(), (size_t)grid->Nsimd(), {
    typedef decltype(coalescedRead(q_v[0])) LM;
    typedef decltype(trace(LM())) SC;
    LM unity;
    SC one;
    StoutSiteUnits(sc, unity, one);
    const LM q = coalescedRead(q_v[ss]);
    const LM Sp = coalescedRead(p_v[ss]);
    const LM Umu = coalescedRead(g_v[ss]);
    const LM C = coalescedRead(c_v[ss]);
    StoutSiteValues<LM, SC> v;
    StoutSiteExp(sc, unity, one, q, v);
    StoutSiteLambdaValues<LM, SC> s;
    LM iL;
    StoutSiteLambda(sc, unity, one, q, Sp, Umu, v, s, iL);
    const LM Cdag = StoutSiteAdj(C);
    const LM t = StoutSiteSigma(Sp, v.e_iQ, Cdag, iL);
    coalescedWrite(l_v[ss], iL);
    coalescedWrite(k_v[ss], t);
    STOUT_LSTAGES_C(STOUT_LSTAGE_WRITE)
    STOUT_LSTAGES_M(STOUT_LSTAGE_WRITE)
  });
}

// The same stages by the Lattice statements of set_iLambda, from the Lattice stages E of the
// exponential of the same iQ.
void stout_lattice_lambda(const Smear_Stout<PeriodicGimplR> &Stout, const GLF &iQ, const GLF &Sigmap,
                          const GLF &GaugeK, const GLF &Cmu, const StoutStageFields &E, StoutLambdaFields &L)
{
  GridBase *grid = iQ.Grid();
  GLF unity(grid);
  unity = 1.0;
  LatticeComplex LatticeUnitComplex(grid);
  LatticeUnitComplex = 1.0;
  const LatticeComplex &u = E.u, &w = E.w, &f0 = E.f0, &f1 = E.f1, &f2 = E.f2;
  const GLF &iQ2 = E.iQ2;
  LatticeComplex xi0(grid), u2(grid), w2(grid), cosw(grid), emiu(grid), e2iu(grid);
  xi0 = Stout.func_xi0(w);
  L.xi1 = Stout.func_xi1(w);
  const LatticeComplex &xi1 = L.xi1;
  u2 = u * u;
  w2 = w * w;
  cosw = cos(w);
  emiu = cos(u) - timesI(sin(u));
  e2iu = cos(2.0 * u) + timesI(sin(2.0 * u));
  L.r01 = (2.0 * u + timesI(2.0 * (u2 - w2))) * e2iu +
          emiu * ((16.0 * u * cosw + 2.0 * u * (3.0 * u2 + w2) * xi0) +
                  timesI(-8.0 * u2 * cosw + 2.0 * (9.0 * u2 + w2) * xi0));
  L.r11 = (2.0 * LatticeUnitComplex + timesI(4.0 * u)) * e2iu +
          emiu * ((-2.0 * cosw + (3.0 * u2 - w2) * xi0) + timesI((2.0 * u * cosw + 6.0 * u * xi0)));
  L.r21 = 2.0 * timesI(e2iu) + emiu * (-3.0 * u * xi0 + timesI(cosw - 3.0 * xi0));
  L.r02 = -2.0 * e2iu + emiu * (-8.0 * u2 * xi0 + timesI(2.0 * u * (cosw + xi0 + 3.0 * u2 * xi1)));
  L.r12 = emiu * (2.0 * u * xi0 + timesI(-cosw - xi0 + 3.0 * u2 * xi1));
  L.r22 = emiu * (xi0 - timesI(3.0 * u * xi1));
  L.fden = LatticeUnitComplex / (2.0 * (9.0 * u2 - w2) * (9.0 * u2 - w2));
  L.b10 = 2.0 * u * L.r01 + (3.0 * u2 - w2) * L.r02 - (30.0 * u2 + 2.0 * w2) * f0;
  L.b11 = 2.0 * u * L.r11 + (3.0 * u2 - w2) * L.r12 - (30.0 * u2 + 2.0 * w2) * f1;
  L.b12 = 2.0 * u * L.r21 + (3.0 * u2 - w2) * L.r22 - (30.0 * u2 + 2.0 * w2) * f2;
  L.b20 = L.r01 - (3.0 * u) * L.r02 - (24.0 * u) * f0;
  L.b21 = L.r11 - (3.0 * u) * L.r12 - (24.0 * u) * f1;
  L.b22 = L.r21 - (3.0 * u) * L.r22 - (24.0 * u) * f2;
  L.b10 *= L.fden;
  L.b11 *= L.fden;
  L.b12 *= L.fden;
  L.b20 *= L.fden;
  L.b21 *= L.fden;
  L.b22 *= L.fden;
  L.B1 = L.b10 * unity + timesMinusI(L.b11) * iQ - L.b12 * iQ2;
  L.B2 = L.b20 * unity + timesMinusI(L.b21) * iQ - L.b22 * iQ2;
  L.USigmap = GaugeK * Sigmap;
  L.tr1 = trace(L.USigmap * L.B1);
  L.tr2 = trace(L.USigmap * L.B2);
  L.QUS = iQ * L.USigmap;
  L.USQ = L.USigmap * iQ;
  L.iGamma = L.tr1 * iQ - timesI(L.tr2) * iQ2 + timesI(f1) * L.USigmap + f2 * L.QUS + f2 * L.USQ;
  L.iLambda = Ta(L.iGamma);
  GLF t = Sigmap * E.e_iQ + adj(Cmu) * L.iLambda;
  L.SigmaK = t;
}

// The same stages by the Lattice statements of Smear_Stout::exponentiate_iQ, set_uw and set_fj.
void stout_lattice_stages(const Smear_Stout<PeriodicGimplR> &Stout, const GLF &iQ, StoutStageFields &S)
{
  GridBase *grid = iQ.Grid();
  Complex one_over_three = 1.0 / 3.0;
  Complex one_over_two = 1.0 / 2.0;
  GLF iQ3(grid);
  S.iQ2 = iQ * iQ;
  iQ3 = iQ * S.iQ2;
  S.c0 = -imag(trace(iQ3)) * one_over_three;
  S.c1 = -real(trace(S.iQ2)) * one_over_two;
  S.tmp = S.c1 * one_over_three;
  S.c0max = 2.0 * pow(S.tmp, 1.5);
  S.theta = acos(S.c0 / S.c0max) * one_over_three;
  S.u = sqrt(S.tmp) * cos(S.theta);
  S.w = sqrt(S.c1) * sin(S.theta);
  S.xi0 = Stout.func_xi0(S.w);
  S.u2 = S.u * S.u;
  S.w2 = S.w * S.w;
  S.cosw = cos(S.w);
  S.emiu = cos(S.u) - timesI(sin(S.u));
  S.e2iu = cos(2.0 * S.u) + timesI(sin(2.0 * S.u));
  Stout.set_fj(S.f0, S.f1, S.f2, S.u, S.w);
  Stout.exponentiate_iQ(S.e_iQ, iQ);
}

// The callers' loop (fused_clover_force.h FinishLinks / log-det deriv_gpu) for one Cmunu flavour.
template <class CmunuFn>
void force_pass(std::vector<GLF> &force_mu, std::vector<GLF> &U, std::vector<GLF> &lambda, CmunuFn cmunu)
{
  const RealD factor = 2.0 * 0.62465485233233;  // 2 csw_r, any real number serves
  for (int mu = 0; mu < Nd; mu++) {
    force_mu[mu] = Zero();
    for (int nu = 0; nu < Nd; nu++) {
      if (mu == nu) continue;
      const RealD signed_factor = (mu < nu) ? factor : -factor;
      force_mu[mu] -= signed_factor * cmunu(U, lambda[sigma_idx[mu][nu]], mu, nu);
    }
  }
}

}  // namespace

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  bool pass = true;
  {
    const int reps = arg_int(argc, argv, "--reps", 3);
    const Coordinate latt = GridDefaultLatt();
    const Coordinate mpi = GridDefaultMpi();
    GridCartesian Grid_(latt, GridDefaultSimd(Nd, vComplex::Nsimd()), mpi);
    const bool boss = Grid_.IsBoss();
    if (boss) std::cout << "RUN test_cmunu_stencil latt " << latt << " mpi " << mpi << " reps " << reps << std::endl;

    GridParallelRNG pRNG(&Grid_);
    pRNG.SeedFixedIntegers(std::vector<int>({27, 18, 28, 18}));
    LatticeGaugeField Umu(&Grid_);
    SU<Nc>::HotConfiguration(pRNG, Umu);
    std::vector<GLF> U(Nd, &Grid_);
    for (int mu = 0; mu < Nd; mu++) U[mu] = -0.5 * PeekIndex<LorentzIndex>(Umu, mu);
    std::vector<GLF> lambda(6, &Grid_);
    for (auto &l : lambda) gaussian(pRNG, l);

    auto chain = [](std::vector<GLF> &Uv, GLF &l, int mu, int nu) {
      return WilsonCloverHelpers<Impl>::Cmunu(Uv, l, mu, nu);
    };

    std::cout << std::scientific << std::setprecision(6);

    // ---- 1./2. per pair, full and lean, miss then hit ----
    for (int lean = 0; lean < 2; lean++) {
      CloverStapleCache<Impl> cache(lean == 1);
      for (int round = 0; round < 2; round++) {
        const bool hit = cache.Prepare(U);
        double worst_abs = 0, worst_rel = 0;
        for (int mu = 0; mu < Nd; mu++)
          for (int nu = 0; nu < Nd; nu++) {
            if (mu == nu) continue;
            GLF &l = lambda[sigma_idx[mu][nu]];
            GLF ref = chain(U, l, mu, nu);
            GLF got = cache.Cmunu(U, l, mu, nu);
            const double mad = max_abs_diff(got, ref), rel = rel_diff(got, ref);
            const double nref = norm2(ref);
            if (!(nref > 0) || !std::isfinite(rel) || mad != 0.0) pass = false;
            worst_abs = std::max(worst_abs, mad);
            worst_rel = std::max(worst_rel, rel);
            if (boss)
              std::cout << "PAIR " << (lean ? "lean" : "full") << (hit ? " hit " : " miss") << " mu=" << mu
                        << " nu=" << nu << " max_abs_diff=" << mad << " rel=" << rel << " |ref|^2=" << nref
                        << std::endl;
          }
        if (boss)
          std::cout << "STAGE1 " << (lean ? "lean" : "full") << (hit ? " hit " : " miss") << " worst max_abs_diff="
                    << worst_abs << " worst rel=" << worst_rel << (worst_abs == 0.0 ? " (exact)" : " BAD") << std::endl;
      }
    }

    // ---- 3. the callers' pass, and timings ----
    std::vector<GLF> f_ref(Nd, &Grid_), f_got(Nd, &Grid_);
    force_pass(f_ref, U, lambda, chain);  // warm-up
    double t0 = usecond();
    for (int r = 0; r < reps; r++) force_pass(f_ref, U, lambda, chain);
    const double t_chain = (usecond() - t0) / 1e6 / reps;

    std::vector<GLF> Ualt(Nd, &Grid_);  // a second link set, to force misses
    for (int mu = 0; mu < Nd; mu++) Ualt[mu] = 0.5 * U[mu];
    for (int lean = 0; lean < 2; lean++) {
      CloverStapleCache<Impl> cache(lean == 1);
      auto cached = [&cache](std::vector<GLF> &Uv, GLF &l, int mu, int nu) { return cache.Cmunu(Uv, l, mu, nu); };
      cache.Prepare(Ualt);
      cache.Prepare(U);
      force_pass(f_got, U, lambda, cached);  // warm-up
      double t_miss = 0, t_hit = 0;
      for (int r = 0; r < reps; r++) {
        cache.Prepare(Ualt);  // untimed: leaves the cache on the other field
        t0 = usecond();
        cache.Prepare(U);     // miss: rebuild
        force_pass(f_got, U, lambda, cached);
        t_miss += usecond() - t0;
        t0 = usecond();
        cache.Prepare(U);     // hit
        force_pass(f_got, U, lambda, cached);
        t_hit += usecond() - t0;
      }
      double worst = 0;
      for (int mu = 0; mu < Nd; mu++) worst = std::max(worst, max_abs_diff(f_got[mu], f_ref[mu]));
      if (worst != 0.0) pass = false;
      if (boss)
        std::cout << "PASS-LEVEL " << (lean ? "lean" : "full") << " force_mu max_abs_diff=" << worst
                  << (worst == 0.0 ? " (exact)" : " BAD") << " t_chain_s=" << t_chain
                  << " t_miss_s=" << t_miss / 1e6 / reps << " t_hit_s=" << t_hit / 1e6 / reps
                  << " speedup_hit=" << t_chain / (t_hit / 1e6 / reps) << " fields=" << cache.NumFields()
                  << " hits=" << cache.Hits() << " misses=" << cache.Misses() << std::endl;
    }

    // ---- 4. stage 2 (HASEN_GRID_CLOVER_STENCIL=1): the callers' whole pass, vs the chain ----
    {
      CloverCmunuStencil<Impl> &S2 = CloverCmunuStencil<Impl>::Instance();
      const GLF *lam[6] = {&lambda[0], &lambda[1], &lambda[2], &lambda[3], &lambda[4], &lambda[5]};
      const RealD factor = 2.0 * 0.62465485233233;  // as force_pass
      RealD sf[4][4];
      for (int mu = 0; mu < Nd; mu++)
        for (int nu = 0; nu < Nd; nu++) sf[mu][nu] = (mu == nu) ? 0.0 : ((mu < nu) ? factor : -factor);
      S2.ForceMu(U, lam, sigma_idx, sf, f_got);  // first call: setup + link exchange
      double worst_abs = 0, worst_rel = 0;
      for (int mu = 0; mu < Nd; mu++) {
        const double mad = max_abs_diff(f_got[mu], f_ref[mu]), rel = rel_diff(f_got[mu], f_ref[mu]);
        const double nref = norm2(f_ref[mu]);  // collective: outside the boss-only print
        worst_abs = std::max(worst_abs, mad);
        worst_rel = std::max(worst_rel, rel);
        if (boss)
          std::cout << "STAGE2 force_mu mu=" << mu << " max_abs_diff=" << mad << " rel=" << rel
                    << " |ref|^2=" << nref << std::endl;
      }
      if (!std::isfinite(worst_rel) || worst_rel > 1.0e-14) pass = false;
      double t_miss = 0, t_hit = 0;
      for (int r = 0; r < reps; r++) {
        S2.ForceMu(Ualt, lam, sigma_idx, sf, f_got);  // untimed: leaves the links on the other field
        t0 = usecond();
        S2.ForceMu(U, lam, sigma_idx, sf, f_got);     // link miss
        t_miss += usecond() - t0;
        t0 = usecond();
        S2.ForceMu(U, lam, sigma_idx, sf, f_got);     // link hit
        t_hit += usecond() - t0;
      }
      double worst_again = 0;
      for (int mu = 0; mu < Nd; mu++) worst_again = std::max(worst_again, max_abs_diff(f_got[mu], f_ref[mu]));
      if (worst_again != worst_abs) pass = false;  // deterministic: hit == first call
      if (boss)
        std::cout << "STAGE2 worst max_abs_diff=" << worst_abs << " worst rel=" << worst_rel
                  << (worst_abs == 0.0 ? " (exact)" : "") << " t_chain_s=" << t_chain
                  << " t_miss_s=" << t_miss / 1e6 / reps << " t_hit_s=" << t_hit / 1e6 / reps
                  << " speedup_hit=" << t_chain / (t_hit / 1e6 / reps) << " link_hits=" << S2.Hits()
                  << " link_misses=" << S2.Misses() << std::endl;
    }

    // ---- comms measurement for stage 2 ----
    {
      GLF F(&Grid_), S(&Grid_);
      F = lambda[0];
      const int nrep = 10;
      for (int dim = 0; dim < Nd; dim++)
        for (int sgn = -1; sgn <= 1; sgn += 2) {
          S = Cshift(F, dim, sgn);  // warm-up
          t0 = usecond();
          for (int r = 0; r < nrep; r++) S = Cshift(F, dim, sgn);
          const double t = (usecond() - t0) / nrep;
          if (boss) std::cout << "COMMS Cshift dim=" << dim << " shift=" << sgn << " ms=" << t / 1e3 << std::endl;
        }
      for (int depth = 1; depth <= 2; depth++) {
        PaddedCell Ghost(depth, &Grid_);
        GLF P = Ghost.Exchange(F);  // warm-up
        t0 = usecond();
        for (int r = 0; r < nrep; r++) P = Ghost.Exchange(F);
        const double t_ex = (usecond() - t0) / nrep;
        P = Ghost.ExchangePeriodic(F);
        t0 = usecond();
        for (int r = 0; r < nrep; r++) P = Ghost.ExchangePeriodic(F);
        const double t_exp = (usecond() - t0) / nrep;
        GLF E = Ghost.Extract(P);
        const double ex_ok = max_abs_diff(E, F);
        if (ex_ok != 0.0) pass = false;
        if (boss)
          std::cout << "COMMS PaddedCell depth=" << depth << " padded_local=" << P.Grid()->LocalDimensions()
                    << " Exchange_ms=" << t_ex / 1e3 << " ExchangePeriodic_ms=" << t_exp / 1e3
                    << " extract_roundtrip_max_abs_diff=" << ex_ok << std::endl;
        if (depth == 1) {
          // 27 copies of the zero shift: the table build time for 27 entries (file header).
          std::vector<Coordinate> shifts;
          for (int i = 0; i < 27; i++) shifts.push_back(Coordinate(Nd, 0));
          t0 = usecond();
          GeneralLocalStencil st(P.Grid(), shifts);
          const double t_st = (usecond() - t0) / 1e3;
          if (boss) std::cout << "COMMS GeneralLocalStencil 27 points depth 1 build_ms=" << t_st << std::endl;
        }
      }
    }

    // ---- 5. padded stout smearing and pullback (HASEN_GRID_PADDED_SMEAR=1, padded_stout.h) ----
    // The stock SmearedConfiguration and PaddedSmearedConfiguration on the same thin links: the
    // smeared links after set_Field, and smeared_force of one random force field. 1 level (the
    // driver's STOUT_NSMEAR) and 2 levels (the AnalyticSmearedForce chain through a smeared
    // level). Expect max |diff| = 0; PASS needs rel <= 1e-14 on both, and the fast path taken.
    for (int nsmear = 1; nsmear <= 2; nsmear++) {
      Smear_Stout<PeriodicGimplR> Stout(0.125);
      SmearedConfiguration<PeriodicGimplR> SmStock(&Grid_, nsmear, Stout);
      PaddedSmearedConfiguration<PeriodicGimplR> SmPad(&Grid_, nsmear, Stout);
      if (!SmPad.Fast()) pass = false;
      SmStock.set_Field(Umu);
      SmPad.set_Field(Umu);
      double mad_s, rel_s, mad_f, rel_f;
      field_diff(SmPad.get_SmearedU(), SmStock.get_SmearedU(), mad_s, rel_s);
      LatticeGaugeField F(&Grid_), F1(&Grid_), F2(&Grid_);
      gaussian(pRNG, F);
      F1 = F;
      F2 = F;
      SmStock.smeared_force(F1);
      SmPad.smeared_force(F2);
      field_diff(F2, F1, mad_f, rel_f);
      if (!std::isfinite(rel_s) || !std::isfinite(rel_f) || rel_s > 1e-14 || rel_f > 1e-14) pass = false;
      // timings (mean of reps): set_Field = one smearing, smeared_force = one pullback
      double t_ss = 0, t_sp = 0, t_fs = 0, t_fp = 0;
      for (int r = 0; r < reps; r++) {
        accelerator_barrier();
        t0 = usecond();
        SmStock.set_Field(Umu);
        accelerator_barrier();
        t_ss += usecond() - t0;
        t0 = usecond();
        SmPad.set_Field(Umu);
        accelerator_barrier();
        t_sp += usecond() - t0;
        F1 = F;
        F2 = F;
        accelerator_barrier();
        t0 = usecond();
        SmStock.smeared_force(F1);
        accelerator_barrier();
        t_fs += usecond() - t0;
        t0 = usecond();
        SmPad.smeared_force(F2);
        accelerator_barrier();
        t_fp += usecond() - t0;
      }
      double mad_f2, rel_f2;
      field_diff(F2, F1, mad_f2, rel_f2);
      if (mad_f2 != mad_f) pass = false;  // deterministic: the repeat equals the first call
      if (boss)
        std::cout << "STOUT nsmear=" << nsmear << " smeared_links max_abs_diff=" << mad_s << " rel=" << rel_s
                  << (mad_s == 0.0 ? " (exact)" : "") << " pullback max_abs_diff=" << mad_f << " rel=" << rel_f
                  << (mad_f == 0.0 ? " (exact)" : "") << " t_smear_stock_s=" << t_ss / 1e6 / reps
                  << " t_smear_padded_s=" << t_sp / 1e6 / reps << " t_pullback_stock_s=" << t_fs / 1e6 / reps
                  << " t_pullback_padded_s=" << t_fp / 1e6 / reps << std::endl;
    }

    // ---- 5b. the stout exponential stage by stage: StoutSiteExp vs the Lattice statements ----
    // iQ = Ta(C_0 adj(U_0)) of this gauge field, as the smearing forms it. One line per stage,
    // in the order the statements run: the first stage that is not exact is where the site
    // kernel and the Lattice code part. Diagnostic lines; section 5 decides PASS.
    {
      Smear_Stout<PeriodicGimplR> Stout(0.125);
      LatticeGaugeField C(&Grid_);
      Stout.BaseSmear(C, Umu);
      GLF Cmu = peekLorentz(C, 0), U0 = peekLorentz(Umu, 0), iQ(&Grid_);
      iQ = Ta(Cmu * adj(U0));
      StoutStageFields site(&Grid_), latt(&Grid_);
      stout_site_stages(iQ, site);
      stout_lattice_stages(Stout, iQ, latt);
      double mad, rel;
      field_diff(site.iQ2, latt.iQ2, mad, rel);
      if (boss) std::cout << "STOUTSTAGE iQ2 max_abs_diff=" << mad << " rel=" << rel << std::endl;
#define STOUT_STAGE_REPORT(n) \
  field_diff(site.n, latt.n, mad, rel); \
  if (boss) std::cout << "STOUTSTAGE " #n " max_abs_diff=" << mad << " rel=" << rel << std::endl;
      STOUT_STAGES(STOUT_STAGE_REPORT)
#undef STOUT_STAGE_REPORT
      field_diff(site.e_iQ, latt.e_iQ, mad, rel);
      if (boss) std::cout << "STOUTSTAGE e_iQ max_abs_diff=" << mad << " rel=" << rel << std::endl;

      // set_iLambda and the SigmaK statement for the same iQ and a random Sigma' field.
      GLF Sigmap(&Grid_);
      gaussian(pRNG, Sigmap);
      StoutLambdaFields lsite(&Grid_), llatt(&Grid_);
      stout_site_lambda(iQ, Sigmap, U0, Cmu, lsite);
      stout_lattice_lambda(Stout, iQ, Sigmap, U0, Cmu, latt, llatt);
#define STOUT_LSTAGE_REPORT(n) \
  field_diff(lsite.n, llatt.n, mad, rel); \
  if (boss) std::cout << "STOUTSTAGE " #n " max_abs_diff=" << mad << " rel=" << rel << std::endl;
      STOUT_LSTAGES_C(STOUT_LSTAGE_REPORT)
      STOUT_LSTAGES_M(STOUT_LSTAGE_REPORT)
      STOUT_LSTAGE_REPORT(iLambda)
      STOUT_LSTAGE_REPORT(SigmaK)
#undef STOUT_LSTAGE_REPORT
      // The Lattice statements above are a copy of set_iLambda: the copy against the original.
      SmearedConfiguration<PeriodicGimplR> Sm(&Grid_, 1, Stout);
      GLF iL(&Grid_), eQ(&Grid_);
      Sm.set_iLambda(iL, eQ, iQ, Sigmap, U0);
      field_diff(llatt.iLambda, iL, mad, rel);
      if (boss) std::cout << "STOUTSTAGE copy_vs_set_iLambda max_abs_diff=" << mad << " rel=" << rel << std::endl;
    }

    // ---- 6. maxLocalNorm2 (device maximum per outer site) vs a host site-by-site loop ----
    {
      LatticeGaugeField F(&Grid_);
      gaussian(pRNG, F);
      const double a = host_max_local_norm2(F), b = maxLocalNorm2(F);
      const double c = host_max_local_norm2(lambda[0]), d = maxLocalNorm2(lambda[0]);
      if (!(a == b) || !(c == d) || !(a > 0)) pass = false;
      double t_up = 0, t_dev = 0;
      for (int r = 0; r < reps; r++) {
        t0 = usecond();
        volatile double x = host_max_local_norm2(F);
        t_up += usecond() - t0;
        t0 = usecond();
        volatile double y = maxLocalNorm2(F);
        t_dev += usecond() - t0;
        (void)x;
        (void)y;
      }
      if (boss)
        std::cout << std::setprecision(17) << "MAXNORM gauge host=" << a << " device=" << b
                  << " link host=" << c << " device=" << d << ((a == b && c == d) ? " (exact)" : " BAD")
                  << std::scientific << std::setprecision(6) << " t_host_s=" << t_up / 1e6 / reps
                  << " t_device_s=" << t_dev / 1e6 / reps << std::endl;
    }

    if (boss) std::cout << "TEST RESULT: " << (pass ? "PASS" : "FAIL") << std::endl;
  }
  Grid_finalize();
  return pass ? 0 : 1;
}
