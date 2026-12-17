#!/usr/bin/env bash
# lq (Fermilab) environment. Two targets, chosen with LQ_TARGET:
#   gpu (default)  lq2_gpu: 18 nodes x 4 A100-SXM4-80GB (sm_80), EL8, Lmod modules (EasyBuild).
#                  Built on lq1 (EL8, no GPU needed for nvcc), run on lq2.
#   cpu            lq3_cpu: 23 nodes x 2 x 32-core EPYC 9355 (Zen 5), 1.5 TB, NDR IB (mlx5_0),
#                  EL9. Configured, built and run on lq3 only: the EL9 toolchain runs neither on
#                  the EL8 login node nor on lq1/lq2.
#
# Sourced by the build scripts in workflow/ (MACHINE_ENV in workflow/paths.sh), by the lq
# wrappers in production/hasen/lq/, and by the run launchers (ENV_SCRIPT), at build time and
# on compute nodes.
#
# Both parts are grid-lqcd-workflow's machines/lq.sh (branch lq-port), which built and ran
# mode 1 (m10_gpu, m10_cpu).
#
# GPU notes.
# One CUDA only: the cuda/12.2.1 module that ucx_cuda loads.
# MPFR and GMP: complete in /usr (EL8 packages); Grid's configure finds them with no flag.
#   Never pass --with-mpfr=/usr: it adds -I/usr/include, which breaks libstdc++'s
#   #include_next, and -L/usr/lib, the 32-bit directory on EL8.
# MPI: gompi/2023a's OpenMPI 4.1.5, built --with-cuda=internal; UCX carries GPU buffers.
#   Launch with srun --mpi=pmix (mpirun is 8x slower on lq). gompi gives Grid a node
#   communicator of size 1, so every halo goes through MPI; measured harmless at one rank per
#   GPU (mode 1, 48^3: MD +1.0% against Perlmutter).
#
# CPU notes. The toolchain of the lq3 reference Grid build (/lustre2/nplqcd/Grid-CPU): gcc 15.3
#   from the EL9 spack tree (environment gcc-15-toolset); GMP, MPFR and FFTW from the same spack
#   (--with-gmp/--with-mpfr/--with-fftw point there, never at /usr); OpenMPI 4.1.8 built by the
#   Grid-CPU project against the system UCX 1.21, the only UCX on lq3 with the mlx5 IB
#   transports. FFTW is required: Grid's CPU FFT.h does not compile without it (the GPU build
#   uses cuFFT). pml/osc ucx and the IB device are set here; forward them with -x when mpirun
#   spans nodes.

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
    if ! grep -q '^VERSION_ID="9' /etc/os-release 2>/dev/null; then
        _lq_err="LQ_TARGET=cpu needs an EL9 lq3 node; $(hostname) runs $(. /etc/os-release && echo "${PRETTY_NAME}")"
    else
        source /srv/software/el9/spack/v1.2.2/setup-env.sh &&
            spack env activate gcc-15-toolset &&
            spack load gcc@15 &&
            spack load fftw || _lq_err="spack gcc-15-toolset setup failed"
        if [ -z "${_lq_err}" ]; then
            export GMP=$(spack find --paths gmp | awk '/^gmp/ {print $2}')
            export MPFR=$(spack find --paths mpfr | awk '/^mpfr/ {print $2}')
            export FFTW=$(spack find --paths fftw | awk '/^fftw/ {print $2}')
            { [ -d "${GMP}/lib" ] && [ -d "${MPFR}/lib" ] && [ -d "${FFTW}/lib" ]; } ||
                _lq_err="spack gmp/mpfr/fftw not found (GMP='${GMP}' MPFR='${MPFR}' FFTW='${FFTW}')"
            export LQ_CPU_MPI_ROOT=/lustre2/nplqcd/install/openmpi-4.1.8-ucx-gcc15
            export PATH=${LQ_CPU_MPI_ROOT}/bin:${PATH}
            export LD_LIBRARY_PATH=${LQ_CPU_MPI_ROOT}/lib:${GMP}/lib:${MPFR}/lib:${FFTW}/lib:${LD_LIBRARY_PATH}
            export OMPI_MCA_pml=ucx OMPI_MCA_osc=ucx UCX_NET_DEVICES=mlx5_0:1
        fi
    fi
    ;;
*)
    _lq_err="LQ_TARGET=${LQ_TARGET}: gpu or cpu"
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
if [ "${LQ_TARGET}" = gpu ]; then
    export CUDA_ARCH=sm_80
    export CUDA_CACHE_PATH=${_lq_ws}/builds/.cuda_cache
fi
unset _lq_ws
