#!/usr/bin/env bash
# Build this repository's Grid and HMC driver for lq2 (A100, sm_80) into a release
#   <WS>/installs/dev/fork-<sha8>_gpu/{bin/, PROVENANCE.txt}
# where <sha8> is GRID_REF's commit (default tag v5.3-pure-hmc). The release name says
# which Grid and driver it holds, so the tree's Grid/, driver sources and configure.ac must
# equal GRID_REF's; lq's own files (machines/lq.sh, production/hasen/lq/) may differ.
#
# Reuses workflow/build_grid_fork.sh for prepare, build and install, and
# workflow/build_driver_fork.sh for the driver. Only configure is lq's own:
# build_grid_fork.sh's configure is Perlmutter's (nvcc -ccbin CC, Cray MPFR), while lq
# compiles host code with gompi's mpicxx and finds MPFR in /usr with no flag (never
# --with-mpfr=/usr, see machines/lq.sh). No HDF5 on lq: libGrid is configured without it;
# the driver drops HDF5 from its link on every machine, so the HMC binary is unaffected.
#
# Where each action runs:
#   info                     print paths and the GRID_REF check
#   prepare, configure       lq login node (EL8, like lq1/lq2; nothing heavy)
#   build, install, driver   inside the lq1 build job (build_fork_lq_job.sh)
#   all                      prepare + configure (never builds)
#
# Env overrides: GRID_REF (v5.3-pure-hmc), JOBS (20), and the workflow/paths.sh variables.

set -euo pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
export REPO=${REPO:-$(cd "${HERE}/../../.." && pwd)}
export MACHINE_ENV=${MACHINE_ENV:-${REPO}/machines/lq.sh}
source "${REPO}/workflow/paths.sh"          # WS, TREE (= REPO) and defaults

GRID_REF=${GRID_REF:-v5.3-pure-hmc}
GRID_SHA=$(git -C "${TREE}" rev-parse --short=8 "${GRID_REF}^{commit}")
RELEASE=fork-${GRID_SHA}_gpu
export BUILD=${WS}/builds/grid-${RELEASE}
export BUILD_DIR=${BUILD}
export INSTALL_PREFIX=${WS}/installs/dev/${RELEASE}
export INSTALL_BIN=${INSTALL_PREFIX}/bin
export PROVENANCE=${INSTALL_PREFIX}/PROVENANCE.txt
export EXTRA_CONFIGURE=""                  # no HDF5 on lq (see the header)
export JOBS=${JOBS:-20}                    # lq1: 40 cores, 190 GB; nvcc takes 2-5 GB each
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

configure_lq() {
  check_sources
  refuse_existing_release
  [[ -x "${TREE}/configure" ]] || { echo "ERROR: run $0 prepare first" >&2; exit 1; }
  source "${MACHINE_ENV}"
  local cmd=(
    "${TREE}/configure"
    --prefix="${INSTALL_PREFIX}"
    --enable-comms=mpi
    --enable-simd=GPU
    --enable-shm=nvlink
    --enable-gen-simd-width=64
    --enable-accelerator=cuda
    --enable-setdevice
    --disable-fermion-reps
    --disable-unified
    --disable-gparity
    --with-lime="${CLIME_ROOT}"
    CXX=nvcc
    LDFLAGS="-cudart shared"
    CXXFLAGS="-ccbin mpicxx -gencode arch=compute_80,code=${CUDA_ARCH} -std=c++17 -cudart shared"
  )
  if [[ ! -s "${PROVENANCE}" ]]; then
    prov "# Release ${RELEASE}: fork Grid-optim-clover ${GRID_REF} = ${GRID_SHA} (Grid + compact-Schur HMC driver), lq2 A100"
    prov "fork:       ${REPO} HEAD $(git -C "${TREE}" rev-parse HEAD) (branch $(git -C "${TREE}" rev-parse --abbrev-ref HEAD)); Grid/driver sources = ${GRID_REF}"
  fi
  prov "configure:  $(now) on $(hostname), in ${BUILD_DIR}"
  prov "  ${cmd[*]@Q}"
  prov "modules:    $(set +u; module -t list 2>&1 | tr '\n' ' ')"   # Lmod reads unset variables
  prov "nvcc:       $(command -v nvcc) ($(nvcc --version | tail -1))"
  prov "mpicxx:     $(command -v mpicxx) ($(mpicxx --version | head -1))"
  printf 'configure command:\n  %s\n' "${cmd[*]@Q}"
  mkdir -p "${BUILD_DIR}"
  ( cd "${BUILD_DIR}" && "${cmd[@]}" )
  "${BUILD_DIR}/grid-config" --summary
}

driver() {
  check_sources
  refuse_existing_release
  # lq1 has no NVIDIA driver, so libcuda.so.1 cannot resolve there and the shared script's
  # ldd check (zero "not found") would stop before it installs. For that check only, a link
  # named libcuda.so.1 to CUDA 12.2.1's stub goes first on LD_LIBRARY_PATH; the binary keeps
  # no path to it. Every lq launcher repeats ldd on lq2 against the real driver before a run.
  local stub_dir=${BUILD_DIR}/.ldd_libcuda_stub
  local stub=/srv/software/el8/x86_64/hpc/cuda/12.2.1/lib64/stubs/libcuda.so
  mkdir -p "${stub_dir}"
  ln -sfn "${stub}" "${stub_dir}/libcuda.so.1"
  LD_LIBRARY_PATH="${stub_dir}:${LD_LIBRARY_PATH:-}" bash "${DRIVER_FORK}"
  local bin=${INSTALL_BIN}/${EXE}
  [[ -x "${bin}" ]] || { echo "ERROR: ${bin} not installed" >&2; exit 1; }
  local src=${TREE}/production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc
  prov "driver:     $(now) on $(hostname), job ${SLURM_JOB_ID:-none}, ${DRIVER_FORK}"
  prov "  source ${src} sha256=$(sha256sum "${src}" | cut -d' ' -f1)"
  prov "exe:        ${EXE}  sha256=$(sha256sum "${bin}" | cut -d' ' -f1)  bytes=$(stat -c %s "${bin}")"
  prov "ldd:        checked with libcuda.so.1 -> ${stub} (lq1 has no NVIDIA driver); the launchers re-check on lq2"
  prov "libGrid:    sha256=$(sha256sum "${BUILD_DIR}/Grid/libGrid.a" | cut -d' ' -f1)"
}

case "${ACTION}" in
  info)      info ;;
  prepare)   check_sources; bash "${GRID_FORK}" prepare ;;
  configure) configure_lq ;;
  build)     check_sources; bash "${GRID_FORK}" build ;;
  install)   bash "${GRID_FORK}" install ;;
  driver)    driver ;;
  all)       check_sources; bash "${GRID_FORK}" prepare; configure_lq ;;
  *) echo "usage: $0 {info|prepare|configure|build|install|driver|all}" >&2; exit 2 ;;
esac
