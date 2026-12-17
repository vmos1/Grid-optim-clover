#!/bin/bash
#SBATCH --job-name=fork-gpu-build
#SBATCH --partition=lq1_cpu
#SBATCH --account=nplqcd.lq1_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --constraint=intel6248
#SBATCH --time=02:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/build_fork_lq_gpu_%j.log
#
# Compile and install the fork's Grid and HMC driver for lq2 on an lq1 CPU node: the release
# installs/dev/fork-<sha8>_gpu (build_fork_lq.sh). prepare and configure run first on the
# login node:
#   bash production/hasen/lq/build_fork_lq.sh all
# then submit this file from the workspace root. Why lq1: nvcc needs no GPU, and lq1 runs EL8
# like the lq2 GPU nodes (lq3 runs EL9, the wrong glibc for lq2).
set -euo pipefail
WS=/lustre2/nplqcd/vayyar/grid_qcd
REPO=${WS}/Grid-optim-clover
SCRIPT=${REPO}/production/hasen/lq/build_fork_lq.sh

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date)"
# Guard: the node must give the toolchain configure saw on the login node. Stop in seconds if not.
source "${REPO}/machines/lq.sh"
echo "nvcc:   $(command -v nvcc)"
echo "mpicxx: $(command -v mpicxx)"
[[ "$(command -v nvcc)" == /srv/software/el8/x86_64/hpc/cuda/12.2.1/bin/nvcc ]]
[[ "$(command -v mpicxx)" == /srv/software/el8/x86_64/eb/OpenMPI/4.1.5-GCC-12.3.0/bin/mpicxx ]]

bash "${SCRIPT}" build
bash "${SCRIPT}" install
bash "${SCRIPT}" driver
echo "=== done $(date)"
