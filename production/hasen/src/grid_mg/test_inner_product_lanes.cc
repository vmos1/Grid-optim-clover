// test_inner_product_lanes.cc
//
// rankInnerProductMulti with one thread per site against one thread per SIMD lane
// (InnerProductLanes(), Lattice_reduction.h): the sums must agree in every bit, for single and
// double precision half-lattice fermions and every batch width. Prints the time of a call.
// Usage: test_inner_product_lanes --grid 24.24.24.48 --mpi 1.1.1.1

#include <Grid/Grid.h>

#include <cstring>

using namespace Grid;

template <class Field>
static int Compare(const char *name, GridBase *grid, GridParallelRNG &rng, GridBase *full, int calls)
{
  int bad = 0;
  const int nmax = 9;
  std::vector<Field> x;
  x.reserve(nmax);
  Field y(grid), f(full);
  random(rng, f);
  pickCheckerboard(Odd, y, f);
  for (int j = 0; j < nmax; j++) {
    random(rng, f);
    x.emplace_back(grid);
    pickCheckerboard(Odd, x[j], f);
  }
  for (int m : {1, 2, 3, 4, 6, 9}) {
    std::vector<const Field *> win;
    for (int j = 0; j < m; j++) win.push_back(&x[j]);
    std::vector<ComplexD> out[2];
    double us[2];
    for (int lanes : {0, 1}) {
      InnerProductLanes() = lanes;
      rankInnerProductMulti(out[lanes], win, y);  // warm up, and the fields to the device
      const double t0 = usecond();
      for (int c = 0; c < calls; c++) rankInnerProductMulti(out[lanes], win, y);
      us[lanes] = (usecond() - t0) / calls;
    }
    int differ = 0;
    RealD worst = 0.0;
    for (int j = 0; j < m; j++) {
      if (std::memcmp(&out[0][j], &out[1][j], sizeof(ComplexD)) != 0) differ++;
      worst = std::max(worst, (RealD)(abs(out[0][j] - out[1][j]) / abs(out[0][j])));
    }
    bad += differ;
    std::cout << GridLogMessage << name << " batch " << m << ": per site " << us[0]
              << " us, per lane " << us[1] << " us, ratio " << us[0] / us[1] << ", "
              << (differ ? "DIFFER" : "identical") << " (" << differ << " of " << m
              << ", largest relative difference " << worst << ")" << std::endl;
  }
  return bad;
}

int main(int argc, char **argv)
{
  Grid_init(&argc, &argv);
  const Coordinate latt = GridDefaultLatt(), mpi = GridDefaultMpi();
  GridCartesian *gD = SpaceTimeGrid::makeFourDimGrid(latt, GridDefaultSimd(Nd, vComplexD::Nsimd()), mpi);
  GridCartesian *gF = SpaceTimeGrid::makeFourDimGrid(latt, GridDefaultSimd(Nd, vComplexF::Nsimd()), mpi);
  GridRedBlackCartesian *rbD = SpaceTimeGrid::makeFourDimRedBlackGrid(gD);
  GridRedBlackCartesian *rbF = SpaceTimeGrid::makeFourDimRedBlackGrid(gF);
  GridParallelRNG rngD(gD), rngF(gF);
  rngD.SeedFixedIntegers(std::vector<int>({1, 2, 3, 4}));
  rngF.SeedFixedIntegers(std::vector<int>({5, 6, 7, 8}));
  int bad = 0;
#ifndef GRID_ACCELERATED
  std::cout << GridLogMessage << "no accelerator: the per-lane kernel is not compiled" << std::endl;
  bad++;
#endif
  bad += Compare<LatticeFermionF>("fp32", rbF, rngF, gF, 200);
  bad += Compare<LatticeFermionD>("fp64", rbD, rngD, gD, 200);
  std::cout << GridLogMessage << "TEST RESULT: " << (bad ? "FAIL" : "PASS") << std::endl;
  Grid_finalize();
  return bad != 0;
}
