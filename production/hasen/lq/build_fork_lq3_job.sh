#!/bin/bash
#SBATCH --job-name=fork-cpu-build
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --mem=0
#SBATCH --time=02:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/build_fork_lq3_cpu_%j.log
#
# Configure, compile and install the fork's Grid and HMC driver for lq3 on an lq3 node: the
# release installs/dev/fork-<sha8>_cpu (build_fork_lq3.sh). prepare runs first on the login
# node, from the lq3 worktree:
#   bash builds/worktrees/fork-lq3-v6/production/hasen/lq/build_fork_lq3.sh prepare
# lq3 runs EL9 and its toolchain (spack gcc 15.3, Grid-CPU's OpenMPI 4.1.8) is EL9-only, so
# configure runs here too, unlike the lq2 build. 64 cores, 1.5 TB: make -j64.
# Optional: TREE_DIR (default the lq3 worktree).
set -euo pipefail
WS=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-${WS}/builds/worktrees/fork-lq3-v6}
SCRIPT=${TREE_DIR}/production/hasen/lq/build_fork_lq3.sh

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), tree ${TREE_DIR}"
# Guard: the node must give the toolchain mode 1's m10_cpu was built with. Stop in seconds if not.
LQ_TARGET=cpu WS=${WS} source "${TREE_DIR}/machines/lq.sh"
echo "mpicxx: $(command -v mpicxx) ($(mpicxx --version | head -1))"
echo "GMP=${GMP} MPFR=${MPFR} FFTW=${FFTW}"
[[ "$(command -v mpicxx)" == /lustre2/nplqcd/install/openmpi-4.1.8-ucx-gcc15/bin/mpicxx ]]
mpicxx --version | head -1 | grep -q ' 15\.'

bash "${SCRIPT}" info
bash "${SCRIPT}" configure
bash "${SCRIPT}" build
bash "${SCRIPT}" install
bash "${SCRIPT}" driver
# The driver is the release; a test that does not build is reported and does not undo it.
bash "${SCRIPT}" tests || echo "WARNING: the standalone tests did not all build"
echo "=== done $(date)"
