#!/bin/bash
#SBATCH --job-name=gate16-fork-gpu
#SBATCH --partition=lq2_gpu
#SBATCH --account=nplqcd.lq2_gpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/gate16_fork_gpu_%j.log
#
# The 16^3 gate of the fork's lq2 release against Perlmutter's job 63251396
# (inputs/perlmutter_ref/fork-6403988e/fb16_63251396_hmc.log): one whole lq2 node, 4 ranks, one
# per A100, srun --mpi=pmix (smoke16_puregrid_lq.sh). Every setting below is that log's ENV line:
# 2 trajectories, seed 200, --mpi 1.1.2.2, Grid MG on rungs 0,1 and their heatbaths,
# GRID_MG_BLOCK2=2.2.1.3, and the ten HASEN_GRID_* speed-ups (seven are the launcher's defaults;
# SHARE_OP_FIELDS, RELIABLE_CG and FUSED_OUTER were set by the reference job, so they are set
# here). Perlmutter took about 39 s per trajectory. The comparison runs afterwards on the login
# node (production/hasen/tools/compare_smoke_logs.py).
# Optional: BIN (default the dev release), TAG (suffix for the run name).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
LAUNCH=$ROOT/Grid-optim-clover/production/hasen/lq/smoke16_puregrid_lq.sh
BIN=${BIN:-$ROOT/installs/dev/fork-6403988e_gpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), BIN=${BIN}"
nvidia-smi -L
nvidia-smi topo -m

# No route, speed-up or MG knob may leak from the submitting shell: the case passes its own.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|CASE_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

t0=$SECONDS
env BIN="$BIN" RUN="lq_gate16_fork${TAG}" N_TRAJ=2 HMC_SEED_OFFSET=200 MPI_GEOM=1.1.2.2 CASE_MIN=10 \
  HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 \
  HASEN_GRID_SHARE_OP_FIELDS=1 HASEN_GRID_RELIABLE_CG=1 HASEN_GRID_FUSED_OUTER=1 \
  bash "$LAUNCH"
rc=$?
echo "gate16: exit=${rc}  $((SECONDS - t0)) s"
echo "=== done $(date)"
exit "$rc"
