#!/bin/bash
#SBATCH --job-name=fork-cpu-build
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=256
#SBATCH --time=00:30:00
#
# Compile the fork's Grid library and HMC driver for Perlmutter's CPU nodes on one CPU node:
# the release installs/dev/fork-<sha8>_cpu (build_fork_cpu.sh). Run prepare and configure first,
# on the login node:
#   bash build_fork_cpu.sh prepare
#   bash build_fork_cpu.sh configure
# Submit with the account, the log file and TREE_DIR (this repository or worktree; Slurm runs a
# copy of this script from its spool, so it cannot find the tree by itself):
#   sbatch -A <account> -o <log> --export=ALL,TREE_DIR=<tree> build_fork_cpu_job.sh
# A build cut by the time limit resumes: submit again, make continues where it stopped.
set -euo pipefail
TREE_DIR=${TREE_DIR:?set TREE_DIR to the repository or worktree that holds the sources}
SCRIPT=${TREE_DIR}/production/hasen/perlmutter_cpu/build_fork_cpu.sh

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), tree ${TREE_DIR}"
lscpu | grep -E '^(Model name|Socket|Core|Thread|NUMA node\(s\))'

for step in info build driver; do
  t0=${SECONDS}
  echo "=== ${step}"
  bash "${SCRIPT}" "${step}"
  echo "=== ${step} done in $((SECONDS - t0)) s"
done
# The driver is the release; a test that does not build is reported and does not undo it.
t0=${SECONDS}
bash "${SCRIPT}" tests || echo "WARNING: the standalone tests did not all build"
echo "=== tests done in $((SECONDS - t0)) s"
echo "=== done $(date)"
