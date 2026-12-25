#!/usr/bin/env bash
# Perlmutter (NERSC) -- CPU nodes: 2 x AMD EPYC 7763 (Zen 3, AVX2, no AVX-512), 128 cores,
# 8 NUMA domains of 16 cores, 512 GB, one Slingshot NIC. PrgEnv-gnu, cray-mpich 9.0.1, FFTW.
# The CPU twin of perlmutter.sh. The login nodes are Zen 3 too, so configure runs there.
#
# Sourced by the build scripts in workflow/ (MACHINE_ENV in workflow/paths.sh) and by the
# run launchers in production/hasen/perlmutter_cpu/, at build time and on compute nodes.
#
# GMP: complete in /usr (Grid's configure finds it with no flag).
# MPFR: no dev header in /usr; the complete copy lives in the Cray PE gcc tree.
# FFTW: required. Grid's CPU FFT.h does not compile without it (GPU builds use cuFFT).

module load PrgEnv-gnu
# The cpu module unloads cudatoolkit and craype-accel-nvidia80 (loaded at login) and sets
# MPICH_GPU_SUPPORT_ENABLED=0. With the accelerator module left in, CC links Cray's GPU
# transport layer; with the variable left at 1, a binary without that layer aborts in MPI_Init.
module load cpu
unset CRAY_ACCEL_TARGET
export MPICH_GPU_SUPPORT_ENABLED=0
# The MPI of the GPU builds (perlmutter.sh), so that both machines' binaries use one release.
module swap cray-mpich cray-mpich/9.0.1
module load cray-fftw/3.3.10.11
# Grid uses no BLAS from cray-libsci, and it would bring libgfortran and libquadmath into the
# link (libquadmath's printf hooks slow every printf; see workflow/build_driver_fork.sh).
module unload cray-libsci

# The dynamic loader reads LD_LIBRARY_PATH; Cray's modules set CRAY_LD_LIBRARY_PATH only.
# Without this line the system's default PE libraries win over the versions above.
export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH:-}:${LD_LIBRARY_PATH:-}"

export GRID_MPFR_PREFIX=/opt/cray/pe/gcc/mpfr/3.1.4
export LD_LIBRARY_PATH="${GRID_MPFR_PREFIX}/lib:${LD_LIBRARY_PATH:-}"
export GRID_FFTW_PREFIX=${FFTW_ROOT:?cray-fftw did not set FFTW_ROOT}

# LIME (libGrid's --with-lime): <workspace>/lime-install, the workspace being WS (workflow/paths.sh,
# or the caller's) or else the folder that holds this repository. CLIME_ROOT set by the caller wins.
_machine_ws=${WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}
export CLIME_ROOT=${CLIME_ROOT:-$_machine_ws/lime-install}
unset _machine_ws
