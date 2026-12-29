#!/bin/bash
#SBATCH --job-name=start16-fork-cpu
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=16
#SBATCH --mem=0
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/start16_fork_cpu_%j.log
#
# Start-field check of a release with GAUGE_START, on one whole lq3 node through
# smoke16_puregrid_lq3.sh (4 ranks x 16 cores, the layout of gate16_fork_cpu_job.sh). Three
# cases in turn, each in its own run directory:
#   gate   gate16_fork_cpu_job.sh's case, value for value (imported configuration, Grid MG on
#          rungs 0,1, 2 trajectories, seed 200): with GAUGE_START unset the release must
#          reproduce an earlier release's gate run of the same case.
#   tepid  GAUGE_START=tepid, then hot: GAUGE_START=hot. Same physics, seed 200, CG on every
#   hot    rung (no MG), N_TRAJ=1 with NO_METROP=2, i.e. 3 trajectories of which the first 2
#          skip the Metropolis test; the strange rational bounds are checked at every refresh
#          (a failure is a WARNING line, never an abort). Pass: a sane initial plaquette, finite
#          solves, forces and dH, no nan or inf.
# One more case runs only when CASES names it:
#   hot_mddouble  the hot case with HASEN_GRID_STRANGE_MD_DOUBLE=1 (the strange force multishift
#          in double precision) and N_TRAJ=2, i.e. 4 trajectories.
# A failing case does not stop the next; the job exits with the largest exit code.
# Optional: CASES (default "gate tepid hot"; any of gate, tepid, hot, hot_mddouble, in the order
# given), BIN (default the release named below), TAG (suffix for the run names), TREE_DIR (default
# this worktree), GRID_EXTRA_ARGS (default --dslash-asm).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-$ROOT/builds/worktrees/fork-lq3-v63}
LAUNCH=$TREE_DIR/production/hasen/lq/smoke16_puregrid_lq3.sh
BIN=${BIN:-$ROOT/installs/prod/fork-5a1cc172_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
EXTRA=${GRID_EXTRA_ARGS---dslash-asm}
read -r -a CASE_LIST <<< "${CASES:-gate tepid hot}"
for c in "${CASE_LIST[@]}"; do
  [[ "$c" =~ ^(gate|tepid|hot|hot_mddouble)$ ]] || { echo "ERROR: unknown case '$c' in CASES" >&2; exit 2; }
done

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), BIN=${BIN} LAUNCH=${LAUNCH} extra='${EXTRA}' cases='${CASE_LIST[*]}'"
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node)"

# No route, speed-up, MG or start knob may leak from the submitting shell: each case passes its own.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|CASE_MIN$|RUN$|GRID_EXTRA_ARGS$|GAUGE_START$|NO_METROP$|RAT_BOUNDS_CHECK_)' || true)

# Settings every case shares: the layout, seed and speed-ups of the gate.
COMMON=(WS="$ROOT" BIN="$BIN" HMC_SEED_OFFSET=200 MPI_GEOM=1.1.2.2 CASE_MIN=15
        GRID_EXTRA_ARGS="$EXTRA"
        HASEN_GRID_SHARE_OP_FIELDS=1 HASEN_GRID_RELIABLE_CG=1 HASEN_GRID_FUSED_OUTER=1)
worst=0
run_case() {
  local name=$1
  shift
  local t0=$SECONDS
  env "${COMMON[@]}" RUN="lq3_start16_${name}${TAG}" "$@" bash "$LAUNCH"
  local rc=$?
  echo "start16 ${name}: exit=${rc}  $((SECONDS - t0)) s"
  [ "$rc" -le "$worst" ] || worst=$rc
}

for c in "${CASE_LIST[@]}"; do
  case $c in
    gate)  run_case gate N_TRAJ=2 HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 ;;
    tepid) run_case tepid N_TRAJ=1 NO_METROP=2 RAT_BOUNDS_CHECK_FREQ=1 GAUGE_START=tepid ;;
    hot)   run_case hot N_TRAJ=1 NO_METROP=2 RAT_BOUNDS_CHECK_FREQ=1 GAUGE_START=hot ;;
    hot_mddouble)
           run_case hot_mddouble N_TRAJ=2 NO_METROP=2 RAT_BOUNDS_CHECK_FREQ=1 GAUGE_START=hot \
             HASEN_GRID_STRANGE_MD_DOUBLE=1 ;;
  esac
done
echo "=== done $(date)  worst exit=${worst}"
exit "$worst"
