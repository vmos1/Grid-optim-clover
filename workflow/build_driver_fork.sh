#!/bin/bash
# Build the HMC driver (production/hasen/) against this repository's Grid build
# (BUILD), out of source: the binary goes to BUILD/production/hasen/ and, after the
# checks, is copied to INSTALL_BIN (durable; what jobs run). Paths: workflow/paths.sh.
# The pseudofermion action headers the driver includes are part of the Grid tree
# (Grid/qcd/action/pseudofermion/ and its hasen/ helpers), found through -I$TREE;
# -I production/hasen resolves "params.h", -I production/hasen/src resolves "grid_mg/...".
#
# Env overrides: TREE, BUILD, INSTALL_BIN, SRC, BIN, DRIVER_HDF5=1 (keep the HDF5 libraries).

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
source "$HERE/paths.sh"
source "$MACHINE_ENV"
set -e

GRID_CONFIG=$BUILD/grid-config
HB=$TREE/production/hasen

[ -x "$GRID_CONFIG" ] || { echo "ERROR: $GRID_CONFIG missing: configure the fork first." >&2; exit 1; }
[ -f "$BUILD/Grid/libGrid.a" ] || { echo "ERROR: $BUILD/Grid/libGrid.a missing: build the library first." >&2; exit 1; }
[ -f "$HB/params.h" ] || { echo "ERROR: $HB/params.h missing." >&2; exit 1; }

# The multigrid route coarsens on the Odd checkerboard, which needs
# MultiGeneralCoarsenedOperator::CoarsenOperator to give its phase fields the subspace's
# checkerboard; the check below refuses a tree without that line.
GCM=$TREE/Grid/algorithms/multigrid/GeneralCoarsenedMatrixMultiRHS.h
NCB=$(grep -c "phaF\[p\].Checkerboard() = Subspace\[0\].Checkerboard()" "$GCM" || true)
[ "$NCB" -ge 1 ] || { echo "ERROR: $GCM lacks the fork's checkerboard fix to CoarsenOperator." >&2; exit 1; }
echo "OK: checkerboard fix present in $GCM."

SRC=${SRC:-$HB/gen_qcd_hasenbusch_tune_compact_schur.cc}
BIN=${BIN:-$BUILD/production/hasen/gen_qcd_hasenbusch_tune_compact_schur_fork}
mkdir -p "$(dirname "$BIN")"

CXX=$("$GRID_CONFIG" --cxx)
# Source tree and build dir BEFORE grid-config's flags (its -I<prefix>/include could
# otherwise shadow the tree after a `make install`).
CXXFLAGS="-I$HB -I$HB/src -I$TREE -I$BUILD/Grid $("$GRID_CONFIG" --cxxflags)"
LDFLAGS="$("$GRID_CONFIG" --ldflags) -L$BUILD/Grid"
LIBS=$("$GRID_CONFIG" --libs)
# The HMC driver uses no HDF5 symbol, and it must not load the HDF5 libraries: Cray's
# libhdf5_cpp brings libgfortran and libquadmath, and libquadmath registers printf hooks when
# it is loaded, which put every printf of the process on glibc's slow path (1.7 times per call).
# The CUDA driver formats a string on every MPI call of Cray's GPU transport layer, so this
# costs 0.26 ms per multigrid V-cycle at 48^3 (profiled). HDF5 stays on in libGrid
# for the programs that use it. DRIVER_HDF5=1 keeps the two libraries for a driver that does.
if [ "${DRIVER_HDF5:-0}" != 1 ]; then
  LIBS=$(printf '%s\n' $LIBS | grep -v -x -e '-lhdf5_cpp' -e '-lhdf5' | tr '\n' ' ')
fi
# cuSOLVER: the dense coarsest level of Grid's multigrid classes inverts its big leaves with
# cuSOLVER's blocked LU (Grid/algorithms/blas/BatchedInverse.h, inverseLU); the driver reaches
# it through src/grid_mg/grid_mg_hierarchy.h. configure.ac puts -lcusolver in a CUDA library's
# grid-config --libs; it is added here as well so that a library tree configured without it
# links too (a repeated -l is harmless). A CPU library (no GRID_CUDA in its Config.h, e.g.
# lq3) falls back to Eigen's LU (BatchedInverse.h) and links without.
if grep -q '^#define GRID_CUDA 1' "$BUILD/Grid/Config.h"; then
  LIBS="$LIBS -lcusolver"
fi

SHA=$(git -C "$TREE" rev-parse --short HEAD)
DIRTY=$(git -C "$TREE" status --porcelain --untracked-files=no | wc -l)
echo "Compiler: $CXX"
echo "Tree:     $TREE (HEAD $SHA, $DIRTY modified tracked files)"
echo "Source:   $SRC"
echo "Binary:   $BIN"

DEPS=$BIN.d
echo "Building the driver ..."
$CXX $CXXFLAGS -MD -MF "$DEPS" -o "$BIN" "$SRC" $LDFLAGS $LIBS
echo "Done: $BIN"
printf 'built %s from tree %s HEAD %s (%s modified tracked files) by %s on %s\n' \
  "$(date '+%Y-%m-%d %H:%M:%S %Z')" "$TREE" "$SHA" "$DIRTY" "$USER" "$(hostname)" > "$BIN.provenance"

# The dependency file proves which copies of two key headers were compiled.
check_used() {
  local pattern=$1 expect=$2 used
  used=$(tr ' \\' '\n\n' < "$DEPS" | grep "$pattern" | head -1)
  if [ -z "$used" ] || [ "$(readlink -f "$used")" != "$(readlink -f "$expect")" ]; then
    echo "ERROR: compiled $pattern = '${used:-none}', expected $expect" >&2
    exit 1
  fi
  echo "OK: compiled $used"
}
check_used 'multigrid/GeneralCoarsenedMatrixMultiRHS.h$' "$GCM"
check_used 'pseudofermion/TwoFlavourSchurCloverAction.h$' "$TREE/Grid/qcd/action/pseudofermion/TwoFlavourSchurCloverAction.h"

echo "--- ldd: zero 'not found' ---"
LDD_OUT=$(ldd "$BIN" 2>&1) || { echo "ERROR: ldd failed:" >&2; echo "$LDD_OUT" >&2; exit 1; }
NOTFOUND=$(echo "$LDD_OUT" | grep -c 'not found' || true)
if [ "$NOTFOUND" -ne 0 ]; then
  echo "ERROR: $NOTFOUND unresolved shared libraries:" >&2
  echo "$LDD_OUT" | grep 'not found' >&2
  exit 1
fi
echo "OK: ldd reports 0 'not found'."
if [ "${DRIVER_HDF5:-0}" != 1 ] && echo "$LDD_OUT" | grep -q -E 'libquadmath|libhdf5'; then
  echo "ERROR: the driver loads HDF5 or libquadmath (printf hooks, see the note at LIBS):" >&2
  echo "$LDD_OUT" | grep -E 'libquadmath|libhdf5|libgfortran' >&2
  exit 1
fi
echo "OK: no HDF5 library and no libquadmath loaded."

mkdir -p "$INSTALL_BIN"
cp -p "$BIN" "$BIN.provenance" "$INSTALL_BIN/"
echo "Installed: $INSTALL_BIN/$(basename "$BIN")"
