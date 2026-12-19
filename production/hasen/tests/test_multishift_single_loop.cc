// test_multishift_single_loop.cc  (acceptance test of hasen/multishift_single_loop.h)
//
// Standalone check of MultiShiftSingleLoopCG against Grid's own multishift solvers, before any
// HMC run. On the --cfg configuration, stout-smeared exactly as the driver
// (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc) does, with the compact clover
// operator at --mass in double and single precision and the even-odd Schur operator
// Q = Mpc^dag Mpc on the odd checkerboard, the test solves (Q + sigma_s) x_s = b for the poles
// sigma_s of the degree --degree approximation of x^(-1/2) on [--lo, --hi] (the system of the
// one-flavour rational force), b Gaussian noise, tolerance --tol, with four solvers:
//   REF     ConjugateGradientMultiShift, all double precision (the reference solutions)
//   MIXED   ConjugateGradientMultiShiftMixedPrec (the force solver in use)
//   SINGLE  MultiShiftSingleLoopCG, loop run to the tolerance
//   FLOOR   MultiShiftSingleLoopCG, loop stopped at the single-precision floor
// For MIXED, SINGLE and FLOOR and every shift it prints the true residual
// |b - (Q + sigma_s) x_s| / |b|, recomputed here with the double-precision operator, and the
// distance |x_s - x_s(REF)| / |x_s(REF)|; per solver the time of --nrep solves (the first solve of
// each solver is a warm-up and not timed).
// PASS needs, for SINGLE and FLOOR and every shift: true residual <= tol, distance to the
// reference <= --xtol (default 1e-5: the residual bound divided by the smallest eigenvalue
// leaves the solutions that close), and no NaN. MIXED's lines are for comparison only.
//
// Usage (4 GPUs, one rank per GPU):
//   test_multishift_single_loop --grid 16.16.16.48 --mpi 1.1.2.2 --cfg <lime> [--mass -0.205]
//       [--csw 1.24930970916466] [--lo 1e-4] [--hi 100] [--degree 12] [--tol 1e-9]
//       [--update-freq 50] [--nrep 3] [--xtol 1e-5] [--stout-rho 0.125] [--stout-nsmear 1]
// --cfg (a NERSC or LIME gauge configuration) is required.

#include <Grid/Grid.h>
#include <Grid/parallelIO/IldgIO.h>

#include <Grid/qcd/action/pseudofermion/hasen/multishift_single_loop.h>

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
      std::cerr << "test_multishift_single_loop: --cfg <gauge configuration, NERSC or LIME> is required"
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

    // ---- MIXED: the force solver in use ----
    {
      ConjugateGradientMultiShiftMixedPrec<LatticeFermion, LatticeFermionF> mixed(
          maxit, PowerNegHalf, &RBGridF, Mpc_f, update_freq);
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

    // ---- SINGLE and FLOOR: the new solver, loop to the tolerance / to the single-precision floor ----
    for (int floor = 0; floor < 2; floor++) {
      const char *name = floor ? "FLOOR" : "SINGLE";
      MultiShiftSingleLoopCG<LatticeFermion, LatticeFermionF> single(
          maxit, PowerNegHalf, &RBGridF, Mpc_f, update_freq, floor != 0);
      single(Mpc, src, x);  // warm-up
      const double t0 = usecond();
      for (int i = 0; i < nrep; i++) single(Mpc, src, x);
      const double t = (usecond() - t0) / 1.0e6 / nrep;
      check(c);
      const bool ok = report(name, c, true);
      pass = pass && ok;
      if (boss)
        std::cout << "TIME " << name << " per solve " << t << " s, loop iterations "
                  << single.IterationsToComplete << ", refinement " << single.RefineIterations
                  << " iterations on " << single.ShiftsRefined << " shifts" << std::endl;
    }

    if (boss) std::cout << "TEST RESULT: " << (pass ? "PASS" : "FAIL") << std::endl;
  }
  Grid_finalize();
  return pass ? 0 : 1;
}
