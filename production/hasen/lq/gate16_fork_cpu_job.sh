#!/bin/bash
#SBATCH --job-name=gate16-fork-cpu
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=00:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/gate16_fork_cpu_%j.log
#
# The 16^3 gate of the fork's lq3 (CPU) release against Perlmutter's job 63251396
# (inputs/perlmutter_ref/fork-6403988e/fb16_63251396_hmc.log): one whole lq3 node (EPYC 9355,
# 64 cores), 4 ranks x 16 cores with 16 OpenMP threads, srun --mpi=pmix --cpu-bind=cores
# (smoke16_puregrid_lq3.sh). The CPU twin of gate16_fork_gpu_job.sh; the layout is mode 1's
# proven lq3 16^3 layout (grid-lqcd-workflow gate16_m10_cpu_job.sh; its multigrid case ran as job
# 1363667, 57 s per trajectory). Every physics and solver setting is the reference's ENV line:
# 2 trajectories, seed 200, --mpi 1.1.2.2 (the reference's split too), Grid MG on rungs 0,1 and
# their heatbaths, GRID_MG_BLOCK2=2.2.1.3 (the reference's; lq3's 48^3 CPU blocks 4.6.6.4 /
# 2.2.2.3 do not divide 16 and are not used here), and the ten HASEN_GRID_* speed-ups (seven are
# the launcher's defaults; SHARE_OP_FIELDS, RELIABLE_CG and FUSED_OUTER were set by the reference
# job, so they are set here).
# Machine-side difference: Grid runs --threads 16 --shm 2048 plus --dslash-asm (lq3 production's
# AVX-512 Wilson kernel, machines/lq.md), so the gate exercises the kernel production runs; it
# changes rounding only. Pass GRID_EXTRA_ARGS= (empty) at submission for the plain kernel.
# QOS normal (1 day, no per-job caps); lq3 nodes are exclusive, --mem=0 gives the whole node.
# The comparison runs afterwards on the login node (production/hasen/tools/compare_smoke_logs.py).
# Optional: BIN (default the dev release), TAG (suffix for the run name), TREE_DIR (default the
# lq3 worktree), GRID_EXTRA_ARGS (default --dslash-asm).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-$ROOT/builds/worktrees/fork-lq3}
LAUNCH=$TREE_DIR/production/hasen/lq/smoke16_puregrid_lq3.sh
BIN=${BIN:-$ROOT/installs/dev/fork-99bebeb4_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
EXTRA=${GRID_EXTRA_ARGS---dslash-asm}

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), BIN=${BIN} LAUNCH=${LAUNCH} extra='${EXTRA}'"
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node)"
numactl -H | head -3 || echo "numactl -H failed"

# No route, speed-up or MG knob may leak from the submitting shell: the case passes its own.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|CASE_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

t0=$SECONDS
env WS="$ROOT" BIN="$BIN" RUN="lq3_gate16_fork${TAG}" N_TRAJ=2 HMC_SEED_OFFSET=200 MPI_GEOM=1.1.2.2 CASE_MIN=15 \
  GRID_EXTRA_ARGS="$EXTRA" \
  HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 \
  HASEN_GRID_SHARE_OP_FIELDS=1 HASEN_GRID_RELIABLE_CG=1 HASEN_GRID_FUSED_OUTER=1 \
  bash "$LAUNCH"
rc=$?
echo "gate16: exit=${rc}  $((SECONDS - t0)) s"
echo "=== done $(date)"
exit "$rc"
