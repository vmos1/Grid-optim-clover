// test_multishift_single_shifts.cc  (acceptance test of ConjugateGradientMultiShiftSingleShifts)
//
// Standalone check of ConjugateGradientMultiShiftSingleShifts
// (Grid/algorithms/iterative/ConjugateGradientMultiShiftSingleShifts.h) against Grid's other
// multishift solvers, before any HMC run. On the --cfg configuration, stout-smeared exactly as the
// driver (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc) does, with the compact clover
// operator at --mass in double and single precision and the even-odd Schur operator
// Q = Mpc^dag Mpc on the odd checkerboard, the test solves (Q + sigma_s) x_s = b for the poles
// sigma_s of the degree --degree approximation of x^(-1/2) on [--lo, --hi] (the system of the
// one-flavour rational force), b Gaussian noise, tolerance --tol, with three solvers:
//   REF     ConjugateGradientMultiShift, all double precision (the reference solutions)
//   MIXED   ConjugateGradientMultiShiftMixedPrec
//   SINGLE  ConjugateGradientMultiShiftSingleShifts
// For MIXED and SINGLE and every shift it prints the true residual
// |b - (Q + sigma_s) x_s| / |b|, recomputed here with the double-precision operator, and the
// distance |x_s - x_s(REF)| / |x_s(REF)|; per solver the time of --nrep solves (the first solve of
// MIXED and SINGLE is a warm-up and not timed; REF is solved once). The solution fields are zeroed
// before each solver, so a shift a solver left untouched shows a residual of 1.
// Then SINGLE's fused kernels (FUSED lines): InnerProductNormShift and ShiftUpdatesAxpyNorm on
// noise fields against the Lattice calls they replace, and the whole solve with each of the
// solver's three switches off against the solve above. Every difference must be exactly zero
// (--require-exact 0: reported, not judged; for a build whose compiler may contract the fused
// and the separate expressions differently).
// Then SINGLE alone on cases off the production path (CASE lines):
//   tolerances  the lowest shift at 1e-6 and the others alternating tol and 100 tol, so that the
//               lowest shift stops before shifted ones
//   one-shift   the lowest pole only
//   limit       the multishift loop limited to 40 iterations: the refinement must take over
//   no-update   an update interval larger than the iteration count
//   zero        a zero source: zero solutions
// PASS needs, for SINGLE and every shift: true residual <= tol, distance to the reference
// <= --xtol (default 1e-5: the residual bound divided by the smallest eigenvalue leaves the
// solutions that close), and no NaN; and for every case every shift's true residual at or below
// its own tolerance (zero: every solution exactly zero). MIXED's lines are for comparison only.
//
// Usage (4 GPUs, one rank per GPU):
//   test_multishift_single_shifts --grid 16.16.16.48 --mpi 1.1.2.2 --cfg <lime> [--mass -0.205]
//       [--csw 1.24930970916466] [--lo 1e-4] [--hi 100] [--degree 12] [--tol 1e-9]
//       [--update-freq 50] [--nrep 3] [--xtol 1e-5] [--stout-rho 0.125] [--stout-nsmear 1]
//       [--require-exact 1]
// --cfg (a NERSC or LIME gauge configuration) is required.

#include <Grid/Grid.h>
#include <Grid/parallelIO/IldgIO.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <string>
#include <vector>

using namespace Grid;

namespace {

typedef CompactWilsonCloverFermion<WilsonImplR, CompactCloverHelpers<WilsonImplR>> WCF;
typedef CompactWilsonCloverFermion<WilsonImplF, CompactCloverHelpers<WilsonImplF>> WCF_f;

std::string arg_string(int argc, char **argv, const std::string &opt, const std::string &fallback)
{
  if (!GridCmdOptionExists(argv, argv + argc, opt)) return fallback;
  return GridCmdOptionPayload(argv, argv + argc, opt);
}
double arg_double(int argc, char **argv, const std::string &opt, double fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stod(s);
}
int arg_int(int argc, char **argv, const std::string &opt, int fallback)
{
  const std::string s = arg_string(argc, argv, opt, "");
  return s.empty() ? fallback : std::stoi(s);
}

struct ShiftCheck {
  double residual;  // |b - (Q + sigma) x| / |b|, double-precision operator
  double distance;  // |x - x_ref| / |x_ref|
};

}  // namespace

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  bool pass = true;
  {
    const std::string cfg = arg_string(argc, argv, "--cfg", "");
    if (cfg.empty()) {
      std::cerr << "test_multishift_single_shifts: --cfg <gauge configuration, NERSC or LIME> is required"
                << std::endl;
      Grid_finalize();
      return 2;
    }
    const double mass = arg_double(argc, argv, "--mass", -0.205);
    const double csw = arg_double(argc, argv, "--csw", 1.24930970916466);
    const double lo = arg_double(argc, argv, "--lo", 1.0e-4);
    const double hi = arg_double(argc, argv, "--hi", 100.0);
    const int degree = arg_int(argc, argv, "--degree", 12);
    const double tol = arg_double(argc, argv, "--tol", 1.0e-9);
    const int update_freq = arg_int(argc, argv, "--update-freq", 50);
    const int nrep = arg_int(argc, argv, "--nrep", 3);
    const double xtol = arg_double(argc, argv, "--xtol", 1.0e-5);
    const double stout_rho = arg_double(argc, argv, "--stout-rho", 0.125);
    const int stout_nsmear = arg_int(argc, argv, "--stout-nsmear", 1);
    const bool require_exact = arg_int(argc, argv, "--require-exact", 1) != 0;
    const int maxit = 20000;

    // ---- grids: as the driver builds them ----
    const Coordinate latt = GridDefaultLatt();
    const Coordinate mpi = GridDefaultMpi();
    GridCartesian Grid_(latt, GridDefaultSimd(Nd, vComplex::Nsimd()), mpi);
    GridRedBlackCartesian RBGrid_(&Grid_);
    GridCartesian GridF(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
    GridRedBlackCartesian RBGridF(&GridF);
    const bool boss = Grid_.IsBoss();
    if (boss)
      std::cout << "RUN cfg " << cfg << " mass " << mass << " csw " << csw << " interval [" << lo << ", "
                << hi << "] degree " << degree << " tol " << tol << " update_freq " << update_freq
                << " nrep " << nrep << " stout rho " << stout_rho << " nsmear " << stout_nsmear
                << std::endl;

    // ---- gauge field: read, as the driver's IMPORT_CFG branch ----
    LatticeGaugeField Umu(&Grid_);
    {
      FILE *fp = std::fopen(cfg.c_str(), "rb");
      if (!fp) {
        if (boss) std::cout << "cannot open --cfg " << cfg << std::endl << "TEST RESULT: FAIL" << std::endl;
        Grid_finalize();
        return 1;
      }
      char magic[16] = {0};
      const size_t nread = std::fread(magic, 1, sizeof(magic), fp);
      std::fclose(fp);
      FieldMetaData header;
      if (nread >= 12 && std::memcmp(magic, "BEGIN_HEADER", 12) == 0) {
        NerscIO::readConfiguration<GaugeStatistics<PeriodicGimplR>>(Umu, header, cfg);
      } else {
#ifdef HAVE_LIME
        IldgReader IR;
        IR.open(cfg);
        IR.readConfiguration(Umu, header);
        IR.close();
#else
        if (boss) std::cout << "this Grid has no LIME; cannot read " << cfg << std::endl;
        GRID_ASSERT(0);
#endif
      }
    }
    const double plaq = WilsonLoops<PeriodicGimplR>::avgPlaquette(Umu);

    // ---- stout smearing: as the driver (SmearedConfiguration over Smear_Stout) ----
    Smear_Stout<PeriodicGimplR> Stout(stout_rho);
    SmearedConfiguration<PeriodicGimplR> Smear(&Grid_, stout_nsmear, Stout);
    Smear.set_Field(Umu);
    LatticeGaugeField &Usm = (stout_nsmear > 0) ? Smear.get_SmearedU() : Umu;
    const double plaq_sm = WilsonLoops<PeriodicGimplR>::avgPlaquette(Usm);
    if (boss) std::cout << "GAUGE plaquette " << plaq << " smeared " << plaq_sm << std::endl;

    // ---- single-precision copy of the smeared links ----
    LatticeGaugeFieldF UsmF(&GridF);
    precisionChange(UsmF, Usm);

    // ---- operators: as the driver's strange pair (antiperiodic T, cF = 1) ----
    WilsonImplParams impl_p, impl_pF;
    impl_p.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    impl_pF.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
    WilsonAnisotropyCoefficients anis;
    WCF op(Usm, Grid_, RBGrid_, mass, csw, csw, /*cF=*/1.0, anis, impl_p);
    WCF_f opF(UsmF, GridF, RBGridF, mass, csw, csw, /*cF=*/1.0, anis, impl_pF);
    SchurDifferentiableOperator<WilsonImplR> Mpc(op);
    SchurDifferentiableOperator<WilsonImplF> Mpc_f(opF);

    // ---- the force's multishift system ----
    AlgRemez remez(lo, hi, 64);
    const double remez_err = remez.generateApprox(degree, 1, 2);
    MultiShiftFunction PowerNegHalf;
    PowerNegHalf.Init(remez, tol, true);
    const int nshift = PowerNegHalf.order;
    if (boss) {
      std::cout << std::scientific << std::setprecision(6);
      std::cout << "APPROX x^(-1/2) degree " << nshift << " error " << remez_err << " poles "
                << PowerNegHalf.poles[0] << " .. " << PowerNegHalf.poles[nshift - 1] << std::endl;
    }

    // ---- source: Gaussian noise on the odd checkerboard ----
    GridParallelRNG pRNG(&Grid_);
    pRNG.SeedFixedIntegers(std::vector<int>({27, 18, 28, 18}));
    LatticeFermion full(&Grid_);
    gaussian(pRNG, full);
    LatticeFermion src(&RBGrid_);
    pickCheckerboard(Odd, src, full);
    const double ssq = norm2(src);

    std::vector<LatticeFermion> x_ref(nshift, &RBGrid_), x(nshift, &RBGrid_);
    LatticeFermion tmp(&RBGrid_), r(&RBGrid_);

    // True residual and distance to the reference of every shift of x.
    auto check = [&](std::vector<ShiftCheck> &out) {
      out.resize(nshift);
      for (int s = 0; s < nshift; s++) {
        Mpc.HermOp(x[s], tmp);
        axpy(tmp, PowerNegHalf.poles[s], x[s], tmp);
        out[s].residual = std::sqrt(axpy_norm(r, -1.0, tmp, src) / ssq);
        r = x[s] - x_ref[s];
        out[s].distance = std::sqrt(norm2(r) / norm2(x_ref[s]));
      }
    };
    auto report = [&](const char *name, const std::vector<ShiftCheck> &c, bool judged) {
      bool ok = true;
      double worst_r = 0, worst_d = 0;
      for (int s = 0; s < nshift; s++) {
        const bool ok_s = std::isfinite(c[s].residual) && std::isfinite(c[s].distance) &&
                          c[s].residual <= tol && c[s].distance <= xtol;
        ok = ok && ok_s;
        worst_r = std::max(worst_r, c[s].residual);
        worst_d = std::max(worst_d, c[s].distance);
        if (boss)
          std::cout << "SHIFT " << name << " s=" << s << " sigma=" << PowerNegHalf.poles[s]
                    << " residual=" << c[s].residual << " distance=" << c[s].distance
                    << (ok_s ? " ok" : (judged ? " BAD" : " above the bounds")) << std::endl;
      }
      if (boss)
        std::cout << "CHECK " << name << " worst residual=" << worst_r << " worst distance=" << worst_d
                  << " (bounds " << tol << ", " << xtol << ")"
                  << (ok ? " ok" : (judged ? " BAD" : " above the bounds, not judged")) << std::endl;
      return ok;
    };

    // ---- REF: double precision throughout ----
    {
      ConjugateGradientMultiShift<LatticeFermion> ref(maxit, PowerNegHalf);
      const double t0 = usecond();
      ref(Mpc, src, x_ref);
      if (boss)
        std::cout << "TIME REF one solve " << (usecond() - t0) / 1.0e6 << " s" << std::endl;
    }

    std::vector<ShiftCheck> c;
    // Zero the solution fields, so that a shift a solver does not write shows a residual of 1.
    auto clear = [&](std::vector<LatticeFermion> &v) {
      for (auto &f : v) {
        f = Zero();
        f.Checkerboard() = Odd;
      }
    };

    // ---- MIXED ----
    {
      ConjugateGradientMultiShiftMixedPrec<LatticeFermion, LatticeFermionF> mixed(
          maxit, PowerNegHalf, &RBGridF, Mpc_f, update_freq);
      clear(x);
      mixed(Mpc, src, x);  // warm-up
      const double t0 = usecond();
      for (int i = 0; i < nrep; i++) mixed(Mpc, src, x);
      const double t = (usecond() - t0) / 1.0e6 / nrep;
      check(c);
      report("MIXED", c, false);
      if (boss)
        std::cout << "TIME MIXED per solve " << t << " s, loop iterations " << mixed.IterationsToComplete
                  << std::endl;
    }

    // ---- SINGLE ----
    {
      ConjugateGradientMultiShiftSingleShifts<LatticeFermion, LatticeFermionF> single(
          maxit, PowerNegHalf, &RBGridF, Mpc_f, update_freq);
      clear(x);
      single(Mpc, src, x);  // warm-up
      const double t0 = usecond();
      for (int i = 0; i < nrep; i++) single(Mpc, src, x);
      const double t = (usecond() - t0) / 1.0e6 / nrep;
      check(c);
      const bool ok = report("SINGLE", c, true);
      pass = pass && ok;
      if (boss)
        std::cout << "TIME SINGLE per solve " << t << " s, loop iterations " << single.IterationsToComplete
                  << ", refinement " << single.RefineIterations << " iterations on " << single.ShiftsRefined
                  << " shifts" << std::endl;
    }

    // ---- SINGLE's fused kernels against the Lattice calls they replace: must be bit for bit ----
    // x still holds SINGLE's solutions (every switch at its default).
    {
      using namespace ConjugateGradientMultiShiftSingleShiftsSupport;
      bool exact = true;
      GridParallelRNG pRNGF(&GridF);
      pRNGF.SeedFixedIntegers(std::vector<int>({5, 6, 7, 8}));
      LatticeFermionF fullF(&GridF), diffF(&RBGridF);
      auto noise = [&](LatticeFermionF &f) {
        gaussian(pRNGF, fullF);
        pickCheckerboard(Odd, f, fullF);
      };
      auto dist = [&](const LatticeFermionF &a, const LatticeFermionF &b) {
        diffF = a - b;
        return norm2(diffF);
      };
      if (boss) std::cout << std::scientific << std::setprecision(17);

      // the inner products and the shift
      {
        LatticeFermionF p(&RBGridF), mmpA(&RBGridF), mmpB(&RBGridF);
        noise(p);
        noise(mmpA);
        mmpB = mmpA;
        const RealD shift = 0.37;
        const ComplexD ipA = innerProduct(p, mmpA);
        const RealD nA = norm2(p);
        axpy(mmpA, shift, p, mmpA);
        ComplexD ipB;
        RealD nB;
        InnerProductNormShift(ipB, nB, shift, p, mmpB);
        const double dfield = dist(mmpA, mmpB);
        const bool ok = (ipA == ipB) && (nA == nB) && (dfield == 0.0);
        exact = exact && ok;
        if (boss)
          std::cout << "FUSED inner ip=" << ipA << " fused-ip diff=" << (ipB - ipA) << " norm=" << nA
                    << " fused-norm diff=" << (nB - nA) << " field |diff|^2=" << dfield
                    << (ok ? " (exact)" : " DIFFERENT") << std::endl;
      }

      // the updates of m shifts and of the residual; 17 takes two chunks
      for (int m : {1, 4, 12, 17}) {
        std::vector<LatticeFermionF> pA(m, &RBGridF), xA(m, &RBGridF), pB(m, &RBGridF), xB(m, &RBGridF);
        LatticeFermionF rA(&RBGridF), rB(&RBGridF), mmp(&RBGridF);
        std::vector<RealD> zr(m), ap(m), bx(m);
        std::vector<int> newp(m);
        std::vector<LatticeFermionF *> pp(m), xp(m);
        for (int j = 0; j < m; j++) {
          noise(pA[j]);
          noise(xA[j]);
          pB[j] = pA[j];
          xB[j] = xA[j];
          zr[j] = 0.9 - 0.03 * j;
          ap[j] = 0.2 + 0.011 * j;
          bx[j] = -(0.5 + 0.021 * j);
          newp[j] = (j != 0);
          pp[j] = &pB[j];
          xp[j] = &xB[j];
        }
        noise(rA);
        noise(mmp);
        rB = rA;
        const RealD br = -0.731;
        for (int j = 0; j < m; j++)
          if (newp[j]) axpby(pA[j], zr[j], ap[j], rA, pA[j]);
        for (int j = 0; j < m; j++) axpy(xA[j], bx[j], pA[j], xA[j]);
        const RealD cA = axpy_norm(rA, br, mmp, rA);
        const RealD cB = ShiftUpdatesAxpyNorm(pp, xp, zr, ap, bx, newp, rB, br, mmp);
        double dp = 0, dx = 0;
        for (int j = 0; j < m; j++) {
          dp = std::max(dp, (double)dist(pA[j], pB[j]));
          dx = std::max(dx, (double)dist(xA[j], xB[j]));
        }
        const double dr = dist(rA, rB);
        const bool ok = (cA == cB) && (dp == 0.0) && (dx == 0.0) && (dr == 0.0);
        exact = exact && ok;
        if (boss)
          std::cout << "FUSED updates m=" << m << " norm=" << cA << " fused-norm diff=" << (cB - cA)
                    << " largest |diff|^2: directions=" << dp << " increments=" << dx << " residual=" << dr
                    << (ok ? " (exact)" : " DIFFERENT") << std::endl;
      }

      // the whole solve with each switch off, and with all three off, against SINGLE above
      const char *arm_name[4] = {"inner-products-off", "shift-updates-off", "refine-residual-on", "all-off"};
      for (int arm = 0; arm < 4; arm++) {
        ConjugateGradientMultiShiftSingleShifts<LatticeFermion, LatticeFermionF> plain(
            maxit, PowerNegHalf, &RBGridF, Mpc_f, update_freq);
        if (arm == 0 || arm == 3) plain.FuseInnerProducts = false;
        if (arm == 1 || arm == 3) plain.FuseShiftUpdates = false;
        if (arm == 2 || arm == 3) plain.RefineCGTrueResidual = true;
        std::vector<LatticeFermion> y(nshift, &RBGrid_);
        clear(y);
        const double t0 = usecond();
        for (int i = 0; i < nrep; i++) plain(Mpc, src, y);
        const double t = (usecond() - t0) / 1.0e6 / nrep;
        double worst = 0;
        for (int s = 0; s < nshift; s++) {
          r = y[s] - x[s];
          worst = std::max(worst, (double)norm2(r));
        }
        const bool ok = (worst == 0.0);
        exact = exact && ok;
        if (boss)
          std::cout << "FUSED solve " << arm_name[arm] << " largest |x - x(SINGLE)|^2=" << worst
                    << " loop iterations=" << plain.IterationsToComplete << " refinement iterations="
                    << plain.RefineIterations << " per solve " << std::setprecision(6) << t << " s"
                    << std::setprecision(17) << (ok ? " (exact)" : " DIFFERENT") << std::endl;
      }
      if (boss) std::cout << std::setprecision(6);
      if (require_exact) pass = pass && exact;
      if (boss)
        std::cout << "CHECK FUSED " << (exact ? "exact" : "DIFFERENT")
                  << (require_exact ? "" : " (not judged)") << std::endl;
    }

    // ---- cases off the production path, SINGLE only ----
    // One solve of system f for source b with the loop limited to loop_limit iterations and the
    // given update interval; ok = every shift's true residual at or below its own tolerance
    // (for a zero source: every solution exactly zero).
    auto run_case = [&](const char *name, const MultiShiftFunction &f, const LatticeFermion &b, int loop_limit,
                        int interval) {
      const double bsq = norm2(b);
      ConjugateGradientMultiShiftSingleShifts<LatticeFermion, LatticeFermionF> solver(loop_limit, f, &RBGridF,
                                                                                      Mpc_f, interval);
      std::vector<LatticeFermion> y(f.order, &RBGrid_);
      clear(y);
      solver(Mpc, b, y);
      bool ok = true;
      double worst = 0;  // largest residual / tolerance (zero source: largest |y|^2)
      for (int s = 0; s < f.order; s++) {
        if (bsq == 0.0) {
          const double n = norm2(y[s]);
          worst = std::max(worst, n);
          ok = ok && (n == 0.0);
        } else {
          Mpc.HermOp(y[s], tmp);
          axpy(tmp, f.poles[s], y[s], tmp);
          const double res = std::sqrt(axpy_norm(r, -1.0, tmp, b) / bsq);
          worst = std::max(worst, res / f.tolerances[s]);
          ok = ok && std::isfinite(res) && (res <= f.tolerances[s]);
        }
      }
      if (boss)
        std::cout << "CASE " << name << " shifts=" << f.order
                  << (bsq == 0.0 ? " largest |x|^2=" : " worst residual/tolerance=") << worst
                  << " loop iterations=" << solver.IterationsToComplete << " refinement iterations="
                  << solver.RefineIterations << " on " << solver.ShiftsRefined << " shifts" << (ok ? " ok" : " BAD")
                  << std::endl;
      return ok;
    };
    {
      MultiShiftFunction f = PowerNegHalf;  // the lowest shift loose, the others alternating
      f.tolerances[0] = 1.0e-6;
      for (int s = 1; s < nshift; s++) f.tolerances[s] = (s % 2) ? tol : 100.0 * tol;
      pass = run_case("tolerances", f, src, maxit, update_freq) && pass;
    }
    {
      MultiShiftFunction f = PowerNegHalf;  // the lowest pole only
      f.order = 1;
      f.poles.resize(1);
      f.residues.resize(1);
      f.tolerances.resize(1);
      pass = run_case("one-shift", f, src, maxit, update_freq) && pass;
    }
    pass = run_case("limit", PowerNegHalf, src, 40, update_freq) && pass;
    pass = run_case("no-update", PowerNegHalf, src, maxit, 1000000) && pass;
    {
      LatticeFermion zero(&RBGrid_);
      zero = Zero();
      zero.Checkerboard() = Odd;
      pass = run_case("zero", PowerNegHalf, zero, maxit, update_freq) && pass;
    }

    if (boss) std::cout << "TEST RESULT: " << (pass ? "PASS" : "FAIL") << std::endl;
  }
  Grid_finalize();
  return pass ? 0 : 1;
}
