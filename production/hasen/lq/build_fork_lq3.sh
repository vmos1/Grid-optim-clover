#!/usr/bin/env bash
# Build this repository's Grid and HMC driver for lq3 (EPYC 9355, Zen 5, AVX-512) into a release
#   <WS>/installs/dev/fork-<sha8>_cpu/{bin/, PROVENANCE.txt}
# where <sha8> is GRID_REF's commit (default f44a76fb, see GRID_REF below). The release name says
# which Grid and driver it holds, so the tree's Grid/, driver sources and configure.ac must
# equal GRID_REF's; lq's own files (machines/lq.sh, production/hasen/lq/, workflow/) may differ.
#
# The CPU twin of build_fork_lq.sh (lq2). Reuses workflow/build_grid_fork.sh for prepare,
# build and install, and workflow/build_driver_fork.sh for the driver (which links cuSOLVER
# only for a CUDA library). Configure is lq3's own, the recipe of mode 1's lq3 release
# m10_cpu (installs/prod/m10_cpu/PROVENANCE.txt): spack gcc 15.3, Grid-CPU's OpenMPI 4.1.8,
# GMP/MPFR/FFTW from spack, --enable-simd=AVX512 --enable-shm=shmopen, -march=znver5.
# No HDF5 (the driver does not use it).
#
# Where each action runs:
#   info                                lq login node or lq3
#   prepare                             lq login node (autotools; output is portable)
#   configure, build, install, driver, tests   inside the lq3 build job
#                                       (build_fork_lq3_job.sh): the EL9 toolchain runs only on lq3
#
# Env overrides: GRID_REF (f44a76fb), JOBS (64), and the workflow/paths.sh variables.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=${REPO:-$(cd "${HERE}/../../.." && pwd)}
# The worktree lives at <WS>/builds/worktrees/fork-lq3-v6, so paths.sh's default (REPO/..) is not
# the workspace root; derive it from this file's known location instead.
export WS=${WS:-/lustre2/nplqcd/vayyar/grid_qcd}
export MACHINE_ENV=${MACHINE_ENV:-${REPO}/machines/lq.sh}
export LQ_TARGET=cpu
source "${REPO}/workflow/paths.sh"          # TREE (= REPO) and defaults

# f44a76fb = v6.0-pure-hmc + the CPU compile fix in MultiRHSBlockCGLinalg.h (BLAS constants in
# the field's scalar type; same values on GPU; v6.0-pure-hmc alone does not compile on CPU).
GRID_REF=${GRID_REF:-f44a76fb}
GRID_SHA=$(git -C "${TREE}" rev-parse --short=8 "${GRID_REF}^{commit}")
RELEASE=fork-${GRID_SHA}_cpu
export BUILD=${WS}/builds/grid-${RELEASE}
export BUILD_DIR=${BUILD}
export INSTALL_PREFIX=${WS}/installs/dev/${RELEASE}
export INSTALL_BIN=${INSTALL_PREFIX}/bin
export PROVENANCE=${INSTALL_PREFIX}/PROVENANCE.txt
export EXTRA_CONFIGURE=""                  # no HDF5 on lq
export JOBS=${JOBS:-64}                    # lq3: 64 cores, 1.5 TB
EXE=gen_qcd_hasenbusch_tune_compact_schur_fork
GRID_FORK=${REPO}/workflow/build_grid_fork.sh
DRIVER_FORK=${REPO}/workflow/build_driver_fork.sh
# What must equal GRID_REF: the library, the driver and its headers, the build system.
SOURCE_PATHS=(Grid configure.ac Makefile.am production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc
              production/hasen/params.h production/hasen/src)

ACTION=${1:-info}
now() { date '+%Y-%m-%d %H:%M:%S %Z'; }
prov() { mkdir -p "${INSTALL_PREFIX}"; printf '%s\n' "$*" >> "${PROVENANCE}"; }

check_sources() {
  if ! git -C "${TREE}" diff --quiet "${GRID_REF}" -- "${SOURCE_PATHS[@]}"; then
    echo "ERROR: the tree's Grid or driver sources differ from ${GRID_REF} (${GRID_SHA}):" >&2
    git -C "${TREE}" diff --stat "${GRID_REF}" -- "${SOURCE_PATHS[@]}" >&2
    exit 1
  fi
  echo "OK: Grid, driver and build system equal ${GRID_REF} (${GRID_SHA})."
}

info() {
  printf 'REPO=%s (HEAD %s, branch %s)\n' "${REPO}" "$(git -C "${TREE}" rev-parse --short=8 HEAD)" \
    "$(git -C "${TREE}" rev-parse --abbrev-ref HEAD)"
  printf 'GRID_REF=%s (%s)  RELEASE=%s\n' "${GRID_REF}" "${GRID_SHA}" "${RELEASE}"
  printf 'BUILD_DIR=%s\nINSTALL_PREFIX=%s\nMACHINE_ENV=%s\nJOBS=%s\n' "${BUILD_DIR}" "${INSTALL_PREFIX}" "${MACHINE_ENV}" "${JOBS}"
  check_sources
}

refuse_existing_release() {
  if [[ -e "${INSTALL_BIN}/${EXE}" ]]; then
    echo "ERROR: ${INSTALL_BIN}/${EXE} exists; a release is never overwritten." >&2
    exit 1
  fi
}

require_lq3() {
  grep -q '^VERSION_ID="9' /etc/os-release ||
    { echo "ERROR: ${ACTION} runs on an lq3 node (EL9), not $(hostname)" >&2; exit 1; }
}

prepare_lq3() {
  check_sources
  # build_grid_fork.sh prepare sources MACHINE_ENV, and the cpu target refuses the EL8 login
  # node; prepare needs only autotools, so it runs with an empty environment file.
  local empty_env=${WS}/builds/.empty_machine_env.sh
  mkdir -p "$(dirname "${empty_env}")"
  : > "${empty_env}"
  MACHINE_ENV=${empty_env} bash "${GRID_FORK}" prepare
}

configure_lq3() {
  require_lq3
  check_sources
  refuse_existing_release
  [[ -x "${TREE}/configure" ]] || { echo "ERROR: run $0 prepare first" >&2; exit 1; }
  source "${MACHINE_ENV}"
  local rpath="-Wl,-rpath,${GMP}/lib -Wl,-rpath,${MPFR}/lib -Wl,-rpath,${FFTW}/lib"
  local cmd=(
    "${TREE}/configure"
    --prefix="${INSTALL_PREFIX}"
    --enable-comms=mpi
    --enable-simd=AVX512
    --enable-shm=shmopen
    --enable-accelerator=none
    --disable-fermion-reps
    --disable-gparity
    --with-lime="${CLIME_ROOT}"
    --with-gmp="${GMP}"
    --with-mpfr="${MPFR}"
    --with-fftw="${FFTW}"
    CXX=mpicxx
    LDFLAGS="-L${GMP}/lib -L${MPFR}/lib -L${FFTW}/lib ${rpath}"
    CXXFLAGS="-std=c++17 -march=znver5 -fPIE"
  )
  if [[ ! -s "${PROVENANCE}" ]]; then
    prov "# Release ${RELEASE}: fork Grid-optim-clover ${GRID_REF} = ${GRID_SHA} (Grid + compact-Schur HMC driver), lq3 EPYC 9355"
    prov "fork:       ${REPO} HEAD $(git -C "${TREE}" rev-parse HEAD) (branch $(git -C "${TREE}" rev-parse --abbrev-ref HEAD)); Grid/driver sources = ${GRID_REF}"
  fi
  prov "configure:  $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, in ${BUILD_DIR}"
  prov "  ${cmd[*]@Q}"
  prov "os:         $(. /etc/os-release && echo "${PRETTY_NAME}")"
  prov "spack:      gcc-15-toolset, GMP=${GMP} MPFR=${MPFR} FFTW=${FFTW}"
  prov "mpi:        ${LQ_CPU_MPI_ROOT} ($(mpirun --version 2>&1 | head -1))"
  prov "mpicxx:     $(command -v mpicxx) ($(mpicxx --version | head -1))"
  printf 'configure command:\n  %s\n' "${cmd[*]@Q}"
  mkdir -p "${BUILD_DIR}"
  ( cd "${BUILD_DIR}" && "${cmd[@]}" )
  "${BUILD_DIR}/grid-config" --summary
}

driver() {
  require_lq3
  check_sources
  refuse_existing_release
  bash "${DRIVER_FORK}"
  local bin=${INSTALL_BIN}/${EXE}
  [[ -x "${bin}" ]] || { echo "ERROR: ${bin} not installed" >&2; exit 1; }
  local src=${TREE}/production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc
  prov "driver:     $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, ${DRIVER_FORK}"
  prov "  source ${src} sha256=$(sha256sum "${src}" | cut -d' ' -f1)"
  prov "exe:        ${EXE}  sha256=$(sha256sum "${bin}" | cut -d' ' -f1)  bytes=$(stat -c %s "${bin}")"
  prov "ldd:        0 unresolved on $(hostname) (no CUDA library linked)"
  prov "libGrid:    sha256=$(sha256sum "${BUILD_DIR}/Grid/libGrid.a" | cut -d' ' -f1)"
}

# The standalone helper tests (workflow/build_tests_fork.sh) into the release's bin/.
tests() {
  require_lq3
  check_sources
  TESTS=${TESTS:-"test_grid_mg_odd test_cmunu_stencil test_multishift_single_shifts"} \
    bash "${REPO}/workflow/build_tests_fork.sh"
  prov "tests:      $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, workflow/build_tests_fork.sh"
}

case "${ACTION}" in
  info)      info ;;
  prepare)   prepare_lq3 ;;
  configure) configure_lq3 ;;
  build)     require_lq3; check_sources; bash "${GRID_FORK}" build ;;
  install)   require_lq3; bash "${GRID_FORK}" install ;;
  driver)    driver ;;
  tests)     tests ;;
  *) echo "usage: $0 {info|prepare|configure|build|install|driver|tests}" >&2; exit 2 ;;
esac
