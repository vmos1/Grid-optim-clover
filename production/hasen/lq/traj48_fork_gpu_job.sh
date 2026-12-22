#!/bin/bash
#SBATCH --job-name=traj48-fork-gpu
#SBATCH --partition=lq2_gpu
#SBATCH --account=nplqcd.lq2_gpu
#SBATCH --qos=normal
#SBATCH --nodes=4
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --gpus-per-node=4
#SBATCH --mem=0
#SBATCH --time=02:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/traj48_fork_gpu_%j.log
#
# The 48^3 gate of the fork's lq2 release against Perlmutter's job 63251579
# (inputs/perlmutter_ref/fork-6403988e/gate48_63251579_hmc.log): 4 lq2 nodes, 16 A100, one rank
# each, --mpi 1.2.2.4 (traj48_puregrid_lq.sh). One trajectory from cfg_2000, seed 300, the
# baseline ladder; routes and speed-ups are the launcher's defaults, which are the reference's.
# Two cases, one after the other, each a fresh start from cfg_2000 with the same seed:
#   A  --device-mem 16000  Perlmutter's setting: physics against the reference, and the timing
#                          like for like (pass line: within 5% of its 1,679 s cycle)
#   B  --device-mem 32000  lq2 production: same physics as A (the cache changes no arithmetic),
#                          and the speed lq2 production will run at
# Perlmutter's cycle was 1,679 s; each case also reads the 6.1 GB start and writes a 7.2 GB
# checkpoint. TIMEOUT_MIN=60 per case.
# Optional: BIN (default the dev release), TAG (suffix for the run names), CASES (default "A B").
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
LAUNCH=$ROOT/Grid-optim-clover/production/hasen/lq/traj48_puregrid_lq.sh
BIN=${BIN:-$ROOT/installs/dev/fork-6403988e_gpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
CASES=${CASES:-A B}

echo "=== job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date), BIN=${BIN} CASES=${CASES}"

# No route, speed-up or MG knob may leak from the submitting shell into a case.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|RESUME_FROM$|DEVICE_MEM_MB$|TIMEOUT_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

# run_case <name> <device-mem MB>
run_case() {
  local name=$1 mem=$2
  echo
  echo "---- case ${name}: --device-mem ${mem} ($(date +%T))"
  local t0=$SECONDS
  env BIN="$BIN" RUN="lq_gate48_fork_${name}${TAG}" N_TRAJ=1 HMC_SEED_OFFSET=300 DEVICE_MEM_MB="$mem" TIMEOUT_MIN=60 \
    bash "$LAUNCH"
  local rc=$?
  echo "case ${name}: exit=${rc}  $((SECONDS - t0)) s"
}

for c in $CASES; do
  case $c in
    A) run_case A 16000 ;;
    B) run_case B 32000 ;;
    *) echo "unknown case '$c' (A B)" ;;
  esac
done
echo
echo "=== done $(date)"
