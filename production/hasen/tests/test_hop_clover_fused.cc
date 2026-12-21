// test_hop_clover_fused.cc  (acceptance test of the clover term inside the hopping kernels)
//
// CompactWilsonCloverFermion::MpcDiagMooee / MpcDagDiagMooee apply the even-odd Schur operator
// Mooee - Meooe MooeeInv Meooe as two hopping terms whose kernels apply the clover term
// themselves (MooeeInvMeooe, MooeeSubMeooe), where HopMooeeFused() says so. This test compares
// them with the four separate calls on a random spinor and a random gauge field close to the
// unit one, in single and in double precision, for both checkerboards, with and without dagger:
//   CHECK <prec> in=<cb> dag=<d> step1 ... step2 ... mpc ... schur ...
//     step1   MooeeInvMeooe(in)            against  MooeeInv(Meooe(in))
//     step2   MooeeSubMeooe(in, x)         against  MooeeSub(in, Meooe(x))
//     mpc     MpcDiagMooee(in)             against  the four calls
//     schur   SchurDiagMooeeOperator::Mpc  against  the four calls
//   each followed by norm2 of the difference. PASS needs every difference to be exactly 0: the
//   fused kernels hold the same per-site arithmetic as the separate ones.
//   TIME <prec>: microseconds per Mpc, the four calls and MpcDiagMooee.
// If the fused path is not active (a host build, no --comms-overlap, a kernel option other than
// the generic one, HASEN_GRID_FUSE_HOP_CLOVER=0) the result is SKIP.
//
// Usage (4 GPUs, one rank per GPU):
//   test_hop_clover_fused --grid 16.16.16.48 --mpi 1.1.2.2 --comms-overlap [--ncall 200]
//                         [--mass -0.245] [--csw 1.24930970916466]

#include <Grid/Grid.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <string>
#include <type_traits>
#include <vector>

using namespace Grid;

namespace {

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

// Microseconds per call of f, ncall calls after 10 warm-up calls; sync() ends the timing.
template <class F, class S>
double time_us(int ncall, F f, S sync)
{
  for (int i = 0; i < 10; i++) f();
  sync();
  const double t0 = usecond();
  for (int i = 0; i < ncall; i++) f();
  sync();
  return (usecond() - t0) / ncall;
}

struct Outcome {
  bool active = true;
  bool exact = true;
  bool finite = true;
};

template <class Impl>
void check(const char *prec, const LatticeGaugeField &Umu_d, GridCartesian &Grid_, GridRedBlackCartesian &RBGrid_,
           double mass, double csw, int ncall, Outcome &res)
{
  typedef CompactWilsonCloverFermion<Impl, CompactCloverHelpers<Impl>> WCF;
  typedef typename Impl::FermionField FermionField;
  typedef typename Impl::GaugeField GaugeField;
  const bool boss = Grid_.IsBoss();

  GaugeField Umu(&Grid_);
  if constexpr (std::is_same<GaugeField, LatticeGaugeField>::value) {
    Umu = Umu_d;
  } else {
    precisionChange(Umu, Umu_d);
  }
  WilsonImplParams impl_p;
  impl_p.boundary_phases = std::vector<Complex>({1., 1., 1., -1.});
  WilsonAnisotropyCoefficients anis;
  WCF op(Umu, Grid_, RBGrid_, mass, csw, csw, /*cF=*/1.0, anis, impl_p);
  SchurDiagMooeeOperator<WCF, FermionField> Schur(op);

  GridParallelRNG pRNG(&Grid_);
  pRNG.SeedFixedIntegers(std::vector<int>({16, 18, 3, 39}));
  FermionField full(&Grid_);
  gaussian(pRNG, full);

  FermionField in(&RBGrid_), t(&RBGrid_), x(&RBGrid_), ref(&RBGrid_), got(&RBGrid_), d(&RBGrid_);
  pickCheckerboard(Odd, in, full);
  const bool active = op.HopMooeeFused(in);
  if (boss) std::cout << "FUSED " << prec << " path active: " << (active ? "yes" : "no") << std::endl;
  if (!active) {
    res.active = false;
    return;
  }

  for (int cb = 0; cb < 2; cb++) {
    pickCheckerboard(cb == 0 ? Odd : Even, in, full);
    for (int dag = 0; dag < 2; dag++) {
      const int dagger = dag ? DaggerYes : DaggerNo;
      double diff[4], nrm[4];

      // step 1: x = MooeeInv Meooe in
      if (dag) { op.MeooeDag(in, t); op.MooeeInvDag(t, x); } else { op.Meooe(in, t); op.MooeeInv(t, x); }
      op.MooeeInvMeooe(in, got, dagger);
      d = x - got;
      nrm[0] = norm2(x);
      diff[0] = norm2(d);

      // step 2: ref = Mooee in - Meooe x
      if (dag) { op.MeooeDag(x, t); op.MooeeDagSub(in, t, ref); } else { op.Meooe(x, t); op.MooeeSub(in, t, ref); }
      op.MooeeSubMeooe(in, x, got, dagger);
      d = ref - got;
      nrm[1] = norm2(ref);
      diff[1] = norm2(d);

      // the operator's call, and the Schur operator
      t.Checkerboard() = x.Checkerboard();
      if (dag) op.MpcDagDiagMooee(in, t, got); else op.MpcDiagMooee(in, t, got);
      d = ref - got;
      nrm[2] = norm2(got);
      diff[2] = norm2(d);
      if (dag) Schur.MpcDag(in, got); else Schur.Mpc(in, got);
      d = ref - got;
      nrm[3] = norm2(got);
      diff[3] = norm2(d);

      for (int k = 0; k < 4; k++) {
        if (diff[k] != 0) res.exact = false;
        if (!std::isfinite(nrm[k]) || !std::isfinite(diff[k]) || nrm[k] <= 0) res.finite = false;
      }
      if (boss) {
        std::cout << std::scientific << std::setprecision(6) << "CHECK " << prec << " in=" << (cb == 0 ? "odd" : "even")
                  << " dag=" << dag << " step1 " << nrm[0] << " diff " << diff[0] << " step2 " << nrm[1] << " diff "
                  << diff[1] << " mpc " << nrm[2] << " diff " << diff[2] << " schur " << nrm[3] << " diff " << diff[3]
                  << std::endl;
      }
    }
  }

  pickCheckerboard(Odd, in, full);
  double sink = 0;
  auto sync = [&]() { sink += norm2(got); };
  const double t_sep =
    time_us(ncall, [&]() { op.Meooe(in, t); op.MooeeInv(t, x); op.Meooe(x, t); op.MooeeSub(in, t, got); }, sync);
  t.Checkerboard() = x.Checkerboard();
  const double t_fused = time_us(ncall, [&]() { op.MpcDiagMooee(in, t, got); }, sync);
  if (boss) {
    std::cout << std::fixed << std::setprecision(1) << "TIME " << prec << " us per Mpc: four calls " << t_sep
              << " MpcDiagMooee " << t_fused << " (" << 100.0 * (1.0 - t_fused / t_sep) << "% less)" << std::endl;
  }
  if (!std::isfinite(sink)) res.finite = false;
}

}  // namespace

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  {
    const double mass = arg_double(argc, argv, "--mass", -0.245);
    const double csw = arg_double(argc, argv, "--csw", 1.24930970916466);
    const int ncall = arg_int(argc, argv, "--ncall", 200);

    const Coordinate latt = GridDefaultLatt();
    const Coordinate mpi = GridDefaultMpi();
    GridCartesian GridD(latt, GridDefaultSimd(Nd, vComplexD::Nsimd()), mpi);
    GridRedBlackCartesian RBGridD(&GridD);
    GridCartesian GridF(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
    GridRedBlackCartesian RBGridF(&GridF);
    const bool boss = GridD.IsBoss();
    if (boss) {
      std::cout << "RUN lattice " << latt << " mpi " << mpi << " mass " << mass << " csw " << csw << " ncall " << ncall
                << std::endl;
    }

    GridParallelRNG pRNG(&GridD);
    pRNG.SeedFixedIntegers(std::vector<int>({1, 2, 3, 4}));
    LatticeGaugeField Umu(&GridD);
    SU<Nc>::TepidConfiguration(pRNG, Umu);

    Outcome res;
    check<WilsonImplF>("single", Umu, GridF, RBGridF, mass, csw, ncall, res);
    check<WilsonImplD>("double", Umu, GridD, RBGridD, mass, csw, ncall, res);
    if (boss) {
      if (!res.active) {
        std::cout << "TEST RESULT: SKIP (the fused path is not active)" << std::endl;
      } else {
        std::cout << "TEST RESULT: " << (res.exact && res.finite ? "PASS" : "FAIL") << std::endl;
      }
    }
  }
  Grid_finalize();
  return 0;
}
