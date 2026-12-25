#!/bin/bash
#SBATCH --job-name=gate16-fork-cpu
#SBATCH --constraint=cpu
#SBATCH --qos=debug
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=4
#SBATCH --cpus-per-task=32
#SBATCH --time=00:30:00
#
# The 16^3 gate of the fork's Perlmutter CPU release against a GPU run of the same settings: one
# CPU node, 4 ranks x 16 cores, --mpi 1.1.2.2 (the GPU runs' split), 2 trajectories, seed 200,
# Grid multigrid on rungs 0,1 and their heatbaths, GRID_MG_BLOCK2=2.2.1.3, and the HASEN_GRID_*
# speed-ups. The AVX2 twin of ../lq/gate16_fork_cpu_job.sh, through smoke16_puregrid_cpu.sh.
#
# Trajectory cases (CASES, default both) and standalone tests (TESTS, default all three):
#   mixed    the strange force by ConjugateGradientMultiShiftMixedPrec
#   single   the same with HASEN_GRID_STRANGE_SINGLE_SHIFTS=1 (the 48^3 launcher's default):
#            agrees with `mixed` to the strange force's solver tolerance, not to rounding
#   tests    test_multishift_single_shifts, test_cmunu_stencil, test_grid_mg_odd from the
#            release's bin/. Off CUDA the barriers that keep the fused and the separate kernels
#            bit-identical compile to nothing, so exact equality is reported (--require-exact 0),
#            not required.
# Cases and tests are independent: submit them as two jobs to run them at the same time,
#   CASES="mixed single" TESTS=     and     CASES= TESTS="test_... test_..."
# Compare the logs afterwards with ../tools/compare_smoke_logs.py.
#
# Submit with the account, the log file and TREE_DIR (Slurm runs a copy of this script from its
# spool, so it cannot find the tree by itself):
#   sbatch -A <account> -o <log> --export=ALL,TREE_DIR=<tree> gate16_fork_cpu_job.sh
# Optional: BIN (default the dev release), TAG (suffix for the run name), GRID_EXTRA_ARGS (default
# --dslash-unroll; it changes rounding only).
set -uo pipefail
TREE_DIR=${TREE_DIR:?set TREE_DIR to the repository or worktree that holds the launchers}
ROOT=${WS:-$(dirname "$(dirname "$(git -C "$TREE_DIR" rev-parse --path-format=absolute --git-common-dir)")")}
LAUNCH=$TREE_DIR/production/hasen/perlmutter_cpu/smoke16_puregrid_cpu.sh
BIN=${BIN:-$ROOT/installs/dev/fork-56726e2b_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
EXTRA=${GRID_EXTRA_ARGS---dslash-unroll}
CASES=${CASES-mixed single}
TESTS=${TESTS-test_multishift_single_shifts test_cmunu_stencil test_grid_mg_odd}

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), BIN=${BIN} LAUNCH=${LAUNCH} extra='${EXTRA}'"
echo "cases='${CASES}' tests='${TESTS}'"
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node\(s\))"

# No route, speed-up or MG knob may leak from the submitting shell: the case passes its own.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|CASE_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

rc_all=0
for case in $CASES; do
  case $case in
    mixed)  SS=0 ;;
    single) SS=1 ;;
    *)      echo "unknown case '$case' (mixed single)"; exit 2 ;;
  esac
  t0=$SECONDS
  env WS="$ROOT" BIN="$BIN" RUN="pmcpu_gate16_fork${TAG}_${case}" N_TRAJ=2 HMC_SEED_OFFSET=200 MPI_GEOM=1.1.2.2 CASE_MIN=13 \
    GRID_EXTRA_ARGS="$EXTRA" \
    HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 \
    HASEN_GRID_SHARE_OP_FIELDS=1 HASEN_GRID_RELIABLE_CG=1 HASEN_GRID_FUSED_OUTER=1 \
    HASEN_GRID_STRANGE_SINGLE_SHIFTS=$SS \
    bash "$LAUNCH"
  rc=$?
  echo "gate16 ${case}: exit=${rc}  $((SECONDS - t0)) s"
  [ "$rc" -eq 0 ] || rc_all=$rc
done

if [ -n "$TESTS" ]; then
  CFG=$ROOT/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime
  export WS=$ROOT
  # shellcheck source=/dev/null
  source "$TREE_DIR/machines/perlmutter_cpu.sh" || { echo "sourcing machines/perlmutter_cpu.sh failed"; exit 2; }
  THREADS=$(( SLURM_CPUS_PER_TASK / 2 ))
  export OMP_NUM_THREADS=$THREADS OMP_PLACES=cores OMP_PROC_BIND=close
  read -r -a xargs_grid <<< "$EXTRA"
  for t in $TESTS; do
    exe=$(dirname "$BIN")/$t
    [ -x "$exe" ] || { echo "TEST $t: not in the release, skipped"; rc_all=1; continue; }
    case $t in
      test_multishift_single_shifts) targs=(--cfg "$CFG" --require-exact 0) ;;
      test_grid_mg_odd)              targs=(--cfg "$CFG") ;;
      *)                             targs=() ;;
    esac
    tlog=$ROOT/logs/${t}_pmcpu_${SLURM_JOB_ID}.log
    t0=$SECONDS
    timeout -k 30s 12m srun --nodes=1 --ntasks=4 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
      "$exe" --grid 16.16.16.48 --mpi 1.1.2.2 --threads "$THREADS" --shm 2048 "${xargs_grid[@]}" "${targs[@]}" > "$tlog" 2>&1
    rc=$?
    echo "TEST $t: exit=${rc}  $((SECONDS - t0)) s  log $tlog"
    grep -a -E 'TEST RESULT|RESULT:|PASS|FAIL' "$tlog" | tail -20
    [ "$rc" -eq 0 ] || rc_all=$rc
  done
fi
echo "=== done $(date) rc=$rc_all"
exit "$rc_all"
