#!/usr/bin/env bash
# Build this repository's Grid and HMC driver for Perlmutter's CPU nodes (2 x EPYC 7763, Zen 3,
# AVX2) into a release
#   <WS>/installs/dev/fork-<sha8>_cpu/{bin/, PROVENANCE.txt}
# The driver and the tests build against the build tree, so a release needs no installed library;
# the install action adds lib/ and include/ (many files) for other programs.
# <sha8> is GRID_REF's commit. The release name says which Grid and driver it holds, so
# the tree's Grid/, driver sources and configure.ac must equal GRID_REF's; machine files
# (machines/, production/hasen/perlmutter_cpu/, workflow/) may differ.
#
# The AVX2 twin of ../lq/build_fork_lq3.sh. Reuses workflow/build_grid_fork.sh for prepare,
# build and install, and workflow/build_driver_fork.sh for the driver. Configure is this
# script's own: CXX=CC, --enable-simd=AVX2, -march=znver3, no accelerator, no HDF5 (the driver
# does not use it). Grid's assembly Wilson kernels exist for AVX-512 only: a run of this
# release takes --dslash-unroll or no kernel flag, never --dslash-asm (it aborts).
#
# Where each action runs:
#   info, prepare, configure        login node or compute node (both are Zen 3)
#   build, install, driver, tests   compute node (build_fork_cpu_job.sh)
#
# Env overrides: GRID_REF, JOBS (64), WS, TESTS, and the workflow/paths.sh variables.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=${REPO:-$(cd "${HERE}/../../.." && pwd)}
# The workspace is the folder that holds the main clone. This tree may be a git worktree
# elsewhere, so it is found through the clone's shared .git directory, not as REPO/.. .
export WS=${WS:-$(dirname "$(dirname "$(git -C "${REPO}" rev-parse --path-format=absolute --git-common-dir)")")}
export MACHINE_ENV=${MACHINE_ENV:-${REPO}/machines/perlmutter_cpu.sh}
source "${REPO}/workflow/paths.sh"          # TREE (= REPO) and defaults
[[ -d "${WS}/installs" && -d "${WS}/lime-install" ]] ||
  { echo "ERROR: WS=${WS} is not the workspace root (no installs/ or lime-install/)" >&2; exit 1; }

# 56726e2b = v6.0-pure-hmc + two CPU compile fixes, same values on GPU: MultiRHSBlockCGLinalg.h
# (BLAS constants in the field's scalar type) and WilsonCloverHelpers.h (modes of the fused
# kernels defined in every build). v6.0-pure-hmc alone does not compile on CPU.
GRID_REF=${GRID_REF:-56726e2b}
GRID_SHA=$(git -C "${TREE}" rev-parse --short=8 "${GRID_REF}^{commit}")
RELEASE=fork-${GRID_SHA}_cpu
export BUILD=${WS}/builds/grid-${RELEASE}
export BUILD_DIR=${BUILD}
export INSTALL_PREFIX=${WS}/installs/dev/${RELEASE}
export INSTALL_BIN=${INSTALL_PREFIX}/bin
export PROVENANCE=${INSTALL_PREFIX}/PROVENANCE.txt
export EXTRA_CONFIGURE=""
export JOBS=${JOBS:-64}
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
  printf 'WS=%s\nGRID_REF=%s (%s)  RELEASE=%s\n' "${WS}" "${GRID_REF}" "${GRID_SHA}" "${RELEASE}"
  printf 'BUILD_DIR=%s\nINSTALL_PREFIX=%s\nMACHINE_ENV=%s\nJOBS=%s\n' "${BUILD_DIR}" "${INSTALL_PREFIX}" "${MACHINE_ENV}" "${JOBS}"
  check_sources
}

refuse_existing_release() {
  if [[ -e "${INSTALL_BIN}/${EXE}" ]]; then
    echo "ERROR: ${INSTALL_BIN}/${EXE} exists; a release is never overwritten." >&2
    exit 1
  fi
}

require_job() {
  [[ -n "${SLURM_JOB_ID:-}" ]] || { echo "ERROR: ${ACTION} runs inside a Slurm job (build_fork_cpu_job.sh)" >&2; exit 1; }
}

configure_cpu() {
  check_sources
  refuse_existing_release
  [[ -x "${TREE}/configure" ]] || { echo "ERROR: run $0 prepare first" >&2; exit 1; }
  source "${MACHINE_ENV}"
  local cmd=(
    "${TREE}/configure"
    --prefix="${INSTALL_PREFIX}"
    --enable-comms=mpi
    --enable-simd=AVX2
    --enable-shm=shmopen
    --enable-accelerator=none
    --disable-fermion-reps
    --disable-gparity
    --with-lime="${CLIME_ROOT}"
    --with-mpfr="${GRID_MPFR_PREFIX}"
    --with-fftw="${GRID_FFTW_PREFIX}"
    CXX=CC
    LDFLAGS="-Wl,-rpath,${GRID_MPFR_PREFIX}/lib -Wl,-rpath,${GRID_FFTW_PREFIX}/lib"
    CXXFLAGS="-std=c++17 -march=znver3 -fPIE"
  )
  if [[ ! -s "${PROVENANCE}" ]]; then
    prov "# Release ${RELEASE}: fork Grid-optim-clover ${GRID_REF} = ${GRID_SHA} (Grid + compact-Schur HMC driver), Perlmutter CPU nodes, EPYC 7763 (AVX2)"
    prov "fork:       ${REPO} HEAD $(git -C "${TREE}" rev-parse HEAD) (branch $(git -C "${TREE}" rev-parse --abbrev-ref HEAD)); Grid/driver sources = ${GRID_REF}"
  fi
  prov "configure:  $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, in ${BUILD_DIR}"
  prov "  ${cmd[*]@Q}"
  prov "os:         $(. /etc/os-release && echo "${PRETTY_NAME}")"
  prov "compiler:   $(CC --version | head -1)"
  prov "mpi:        ${CRAY_MPICH_DIR:-unknown}"
  prov "fftw, mpfr: ${GRID_FFTW_PREFIX}, ${GRID_MPFR_PREFIX}"
  printf 'configure command:\n  %s\n' "${cmd[*]@Q}"
  mkdir -p "${BUILD_DIR}"
  ( cd "${BUILD_DIR}" && "${cmd[@]}" )
  "${BUILD_DIR}/grid-config" --summary
}

driver() {
  require_job
  check_sources
  refuse_existing_release
  bash "${DRIVER_FORK}"
  local bin=${INSTALL_BIN}/${EXE}
  [[ -x "${bin}" ]] || { echo "ERROR: ${bin} not installed" >&2; exit 1; }
  if ldd "${bin}" | grep -q -i -E 'cuda|gtl'; then
    echo "ERROR: ${bin} loads a CUDA or GPU-transport library; the environment was not the CPU one" >&2
    exit 1
  fi
  local src=${TREE}/production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc
  prov "driver:     $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, ${DRIVER_FORK}"
  prov "  source ${src} sha256=$(sha256sum "${src}" | cut -d' ' -f1)"
  prov "exe:        ${EXE}  sha256=$(sha256sum "${bin}" | cut -d' ' -f1)  bytes=$(stat -c %s "${bin}")"
  prov "ldd:        0 unresolved on $(hostname), no CUDA library"
  prov "libGrid:    sha256=$(sha256sum "${BUILD_DIR}/Grid/libGrid.a" | cut -d' ' -f1)"
}

# The standalone helper tests (workflow/build_tests_fork.sh) into the release's bin/.
tests() {
  require_job
  check_sources
  TESTS=${TESTS:-"test_grid_mg_odd test_cmunu_stencil test_multishift_single_shifts"} \
    bash "${REPO}/workflow/build_tests_fork.sh"
  prov "tests:      $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, workflow/build_tests_fork.sh"
}

case "${ACTION}" in
  info)      info ;;
  prepare)   check_sources; bash "${GRID_FORK}" prepare ;;
  configure) configure_cpu ;;
  build)     require_job; check_sources; bash "${GRID_FORK}" build ;;
  install)   require_job; bash "${GRID_FORK}" install ;;
  driver)    driver ;;
  tests)     tests ;;
  *) echo "usage: $0 {info|prepare|configure|build|install|driver|tests}" >&2; exit 2 ;;
esac
