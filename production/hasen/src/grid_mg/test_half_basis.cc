// test_half_basis.cc
//
// MultiRHSBlockProject with its basis in 16-bit storage (SetHalfBasis) against the fp32 store:
// relative difference of a projection and a promotion, for one and two right-hand sides, on a
// random basis of 48 single precision half-lattice fermions with 4^4 blocks, and the times of a
// call. The decoded basis must reproduce the 16-bit results' accuracy too.
// Usage: test_half_basis --grid 24.24.24.48 --mpi 1.1.1.1

#include <Grid/Grid.h>

using namespace Grid;

static constexpr int nbasis = 48;
typedef iVector<sTComplexF, nbasis> CoarseSite;
typedef Lattice<CoarseSite> CoarseField;

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  const Coordinate latt = GridDefaultLatt(), mpi = GridDefaultMpi();
  GridCartesian *grid = SpaceTimeGrid::makeFourDimGrid(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
  GridRedBlackCartesian *rb = SpaceTimeGrid::makeFourDimRedBlackGrid(grid);
  Coordinate c4(4), c5(5), ones4(std::vector<int>({1, 1, 1, 1})), ones5(std::vector<int>({1, 1, 1, 1, 1})),
      mpi5(5);
  for (int d = 0; d < 4; ++d) {
    c4[d] = latt[d] / 4;
    c5[d + 1] = c4[d];
    mpi5[d + 1] = mpi[d];
  }
  mpi5[0] = 1;
  GridCartesian coarse(c4, ones4, mpi);
  GridParallelRNG rng(grid);
  rng.SeedFixedIntegers(std::vector<int>({1, 2, 3, 4}));
  LatticeFermionF full(grid);
  std::vector<LatticeFermionF> basis;
  basis.reserve(nbasis);
  for (int b = 0; b < nbasis; ++b) {
    gaussian(rng, full);
    basis.emplace_back(rb);
    pickCheckerboard(Odd, basis[b], full);
  }
  MultiRHSBlockProject<LatticeFermionF> P;
  P.Allocate(nbasis, rb, &coarse);
  P.ImportBasis(basis);
  basis.clear();
  P.ReleaseScratch();

  int bad = 0;
  const int calls = 100;
  for (int nrhs : {1, 2}) {
    c5[0] = nrhs;
    GridCartesian mrhs(c5, ones5, mpi5);
    std::vector<LatticeFermionF> f(nrhs, LatticeFermionF(rb));
    for (int v = 0; v < nrhs; ++v) {
      gaussian(rng, full);
      pickCheckerboard(Odd, f[v], full);
    }
    // 0: fp32 store, 1: 16-bit, 2: decoded from 16-bit
    std::vector<CoarseField> c(3, CoarseField(&mrhs));
    std::vector<std::vector<LatticeFermionF> > g(3, std::vector<LatticeFermionF>(nrhs, LatticeFermionF(rb)));
    double us_project[3], us_promote[3];
    if (nrhs == 2) P.SetHalfBasis(false);
    for (int k = 0; k < 3; ++k) {
      P.SetHalfBasis(k == 1);
      for (int v = 0; v < nrhs; ++v) g[k][v].Checkerboard() = Odd;
      P.blockProject(f, c[k]);
      P.blockPromote(g[k], c[0]);
      accelerator_barrier();
      double t0 = usecond();
      for (int i = 0; i < calls; ++i) P.blockProject(f, c[k]);
      accelerator_barrier();
      us_project[k] = (usecond() - t0) / calls;
      t0 = usecond();
      for (int i = 0; i < calls; ++i) P.blockPromote(g[k], c[0]);
      accelerator_barrier();
      us_promote[k] = (usecond() - t0) / calls;
    }
    for (int k = 1; k < 3; ++k) {
      CoarseField dc(&mrhs);
      dc = c[k] - c[0];
      const RealD ep = std::sqrt(norm2(dc) / norm2(c[0]));
      RealD eq = 0.0;
      for (int v = 0; v < nrhs; ++v) {
        LatticeFermionF df(rb);
        df = g[k][v] - g[0][v];
        eq = std::max(eq, (RealD)std::sqrt(norm2(df) / norm2(g[0][v])));
      }
      const bool ok = ep < 2.0e-4 && eq < 2.0e-4;
      if (!ok) ++bad;
      std::cout << GridLogMessage << (k == 1 ? "16-bit " : "decoded") << " nrhs " << nrhs
                << ": project " << us_project[0] << " -> " << us_project[k] << " us, promote "
                << us_promote[0] << " -> " << us_promote[k] << " us, relative difference project "
                << ep << " promote " << eq << (ok ? " ok" : " BAD") << std::endl;
    }
  }
  std::cout << GridLogMessage << "TEST RESULT: " << (bad ? "FAIL" : "PASS") << std::endl;
  Grid_finalize();
  return bad != 0;
}
