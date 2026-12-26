#!/bin/bash
# Build the five standalone helper tests of production/hasen against this repository's
# Grid build (BUILD), out of source: binaries in
# BUILD/production/hasen/, then copied to INSTALL_BIN. Same compiler flags as
# build_driver_fork.sh (the HDF5 libraries stay in the link), an ldd check per binary;
# one niced nvcc compile per test (login-node safe).
#   test_grid_mg_odd         production/hasen/src/grid_mg/test_grid_mg_odd.cc
#   test_fused_clover_force  production/hasen/tests/test_fused_clover_force.cc
#   test_cmunu_stencil       production/hasen/tests/test_cmunu_stencil.cc
#   test_fast_import         production/hasen/tests/test_fast_import.cc
#   test_multishift_single_shifts  production/hasen/tests/test_multishift_single_shifts.cc
# Also known, built when named in TESTS:
#   test_hop_clover_fused    production/hasen/tests/test_hop_clover_fused.cc
#   test_half_basis          production/hasen/src/grid_mg/test_half_basis.cc
# Env overrides: TREE, BUILD, INSTALL_BIN, TESTS (space-separated subset), NICE, OUTDIR.

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
source "$HERE/paths.sh"
source "$MACHINE_ENV"
set -e

GRID_CONFIG=$BUILD/grid-config
HB=$TREE/production/hasen
OUTDIR=${OUTDIR:-$BUILD/production/hasen}
NICE=${NICE:-10}
TESTS=${TESTS:-"test_grid_mg_odd test_fused_clover_force test_cmunu_stencil test_fast_import test_multishift_single_shifts"}

[ -x "$GRID_CONFIG" ] || { echo "ERROR: $GRID_CONFIG missing." >&2; exit 1; }
[ -f "$BUILD/Grid/libGrid.a" ] || { echo "ERROR: libGrid.a missing." >&2; exit 1; }

CXX=$("$GRID_CONFIG" --cxx)
CXXFLAGS="-I$HB -I$HB/src -I$TREE -I$BUILD/Grid $("$GRID_CONFIG" --cxxflags)"
LDFLAGS="$("$GRID_CONFIG" --ldflags) -L$BUILD/Grid"
# -lcusolver: the multigrid headers (src/grid_mg/grid_mg_hierarchy.h, which every multigrid test
# includes) reach the dense coarsest level, which inverts its big leaves with cuSOLVER's blocked
# LU (Grid/algorithms/blas/BatchedInverse.h, inverseLU). configure.ac puts -lcusolver in a CUDA
# library's grid-config --libs; it is added here as well so that a library tree configured
# without it links too (a repeated -l is harmless). A CPU library (no GRID_CUDA in its
# Config.h, e.g. lq3) falls back to Eigen's LU and links without.
LIBS="$("$GRID_CONFIG" --libs)"
if grep -q '^#define GRID_CUDA 1' "$BUILD/Grid/Config.h"; then
  LIBS="$LIBS -lcusolver"
fi
mkdir -p "$OUTDIR" "$INSTALL_BIN"

src_of() {
  case "$1" in
    test_grid_mg_odd|test_half_basis) echo "$HB/src/grid_mg/$1.cc" ;;
    test_fused_clover_force|test_cmunu_stencil|test_fast_import|test_multishift_single_shifts|test_hop_clover_fused) echo "$HB/tests/$1.cc" ;;
    *) echo "ERROR: unknown test $1" >&2; exit 2 ;;
  esac
}

for t in $TESTS; do
  SRC=$(src_of "$t")
  BIN=$OUTDIR/$t
  echo "=== $t  ($(date '+%H:%M:%S'))"
  nice -n "$NICE" $CXX $CXXFLAGS -MD -MF "$BIN.d" -o "$BIN" "$SRC" $LDFLAGS $LIBS
  LDD_OUT=$(ldd "$BIN" 2>&1)
  if echo "$LDD_OUT" | grep -q 'not found'; then echo "ERROR: unresolved libraries in $t" >&2; echo "$LDD_OUT" | grep 'not found' >&2; exit 1; fi
  cp -p "$BIN" "$INSTALL_BIN/"
  echo "OK: $BIN (0 not found), installed to $INSTALL_BIN"
done
