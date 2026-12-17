#!/usr/bin/env bash
# lq (Fermilab) -- lq2_gpu: 18 nodes x 4 A100-SXM4-80GB (sm_80), EL8, Lmod modules (EasyBuild).
#
# Sourced by the build scripts in workflow/ (MACHINE_ENV in workflow/paths.sh), by the lq
# wrappers in production/hasen/lq/, and by the run launchers (ENV_SCRIPT), at build time and
# on compute nodes. Built on lq1 (EL8, no GPU needed for nvcc), run on lq2.
#
# The GPU part of grid-lqcd-workflow's machines/lq.sh (branch lq-port), which built and ran
# mode 1 (m10_gpu). The CPU target (lq3_cpu, EL9) is added on the fork's branch lq3.
#
# One CUDA only: the cuda/12.2.1 module that ucx_cuda loads.
# MPFR and GMP: complete in /usr (EL8 packages); Grid's configure finds them with no flag.
#   Never pass --with-mpfr=/usr: it adds -I/usr/include, which breaks libstdc++'s
#   #include_next, and -L/usr/lib, the 32-bit directory on EL8.
# MPI: gompi/2023a's OpenMPI 4.1.5, built --with-cuda=internal; UCX carries GPU buffers.
#   Launch with srun --mpi=pmix (mpirun is 8x slower on lq). gompi gives Grid a node
#   communicator of size 1, so every halo goes through MPI; measured harmless at one rank per
#   GPU (mode 1, 48^3: MD +1.0% against Perlmutter).

case $- in *u*) _lq_nounset=1 ;; *) _lq_nounset=0 ;; esac
set +u
LQ_TARGET=${LQ_TARGET:-gpu}
_lq_err=""

case ${LQ_TARGET} in
gpu)
    # Lmod is not initialised in non-login shells (sbatch, scripts): run the three profile.d
    # files a login shell runs, in its order. They and Lmod's `module` read unset variables,
    # so a caller's `set -u` is paused around them and restored after.
    if ! command -v module >/dev/null 2>&1; then
        source /etc/profile.d/00-modulepath.sh
        source /etc/profile.d/modules.sh
        source /etc/profile.d/zz_lmod.sh
    fi
    module purge
    module load gompi/2023a ucx_cuda/1.14.1_cuda_12.2.1 ucc_cuda/1.2.0_cuda_12.2.1 ||
        _lq_err="module load gompi/ucx_cuda/ucc_cuda failed"
    ;;
cpu)
    _lq_err="LQ_TARGET=cpu (lq3) is set up on the fork's branch lq3, not here"
    ;;
*)
    _lq_err="LQ_TARGET=${LQ_TARGET}: gpu (cpu on branch lq3)"
    ;;
esac

if [ "${_lq_nounset}" = 1 ]; then set -u; fi
unset _lq_nounset
if [ -n "${_lq_err}" ]; then
    echo "machines/lq.sh: ${_lq_err}" >&2
    unset _lq_err
    return 1
fi
unset _lq_err

# Workspace root: WS (workflow/paths.sh, or the caller's), else the folder holding this repo.
_lq_ws=${WS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)}

# LIME (libGrid's --with-lime): the workspace's installs/external/lime (a link to the group's
# c-lime install). CLIME_ROOT set by the caller wins.
export CLIME_ROOT=${CLIME_ROOT:-${_lq_ws}/installs/external/lime}
export CUDA_ARCH=sm_80
export CUDA_CACHE_PATH=${_lq_ws}/builds/.cuda_cache
unset _lq_ws
