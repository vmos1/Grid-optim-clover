#!/bin/bash
#SBATCH --job-name=traj48-fork-cpu
#SBATCH --constraint=cpu
#SBATCH --qos=regular
#SBATCH --nodes=6
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=32
#SBATCH --time=03:30:00
#
# 48^3x96 trajectories of the fork's Perlmutter CPU release from cfg_2000, seed 300, through
# traj48_puregrid_cpu.sh: 6 nodes x 8 ranks x 16 cores (one rank per NUMA domain), --mpi 3.2.2.4
# (48 ranks, local 16.24.24.24). The AVX2 twin of ../lq/traj48_fork_cpu_job.sh.
#
# Submit with the account, the log file and TREE_DIR (Slurm runs a copy of this script from its
# spool, so it cannot find the tree by itself):
#   sbatch -A <account> -o <log> --export=ALL,TREE_DIR=<tree>,SETUP=w170l12 traj48_fork_cpu_job.sh
# Options:
#   SETUP    baseline (default): the baseline ladder. w170l12: ladder -0.2416, -0.2400, -0.2320,
#            -0.1700 / tail +0.1000, light+strange 12 / tail 24 / gauge 48.
#   ROUTES   cpu (default): the CPU multigrid blocks GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3
#            GRID_MG_SUBSPACE_MAXITER=20, and for the baseline ladder rung 3 on the multigrid too,
#            the settings of ../lq/traj48_fork_cpu_job.sh; w170l12's rung 3 is heavier and stays on
#            mixed-precision CG. gpu: the launcher's defaults, the GPU runs' routes and blocks.
#            Both keep the physics; dH agrees to solver tolerance.
#   STRANGE  single (default): the launcher's rational approximation ([7e-4, 32], degree 15 for the
#            action and the heatbath, 12 for the force) and single-shifts solver. deg20: the
#            earlier setting ([7e-4, 35], degree 20 for all, ConjugateGradientMultiShiftMixedPrec).
#   DENSE    0 (default): the multigrid's coarsest level by GCR on every rung. 1: the driver's
#            default, an exact dense solve on the two lightest rungs. Its matrix inversion runs at
#            every multigrid build and refresh, seconds on GPUs but minutes on these nodes. Changes
#            solver iterations, not the physics beyond solver tolerance.
#   MG       the multigrid's faster settings. all (default): every one, as on the GPU nodes. noeo:
#            without the level-1 even-odd solve and the 16-bit matrix and basis, as fast as all on
#            these nodes. off: the driver's defaults, slower. Same tolerances in all three.
#   KERNEL   the Wilson kernel flag, default --dslash-unroll; KERNEL= for the generic kernel.
#   NTRAJ (1), TMIN (launcher timeout in minutes, 180; keep it under --time), NAME (run name).
#            A chain: sbatch --time=24:00:00 --export=ALL,TREE_DIR=...,NTRAJ=10,TMIN=1420,NAME=...
#   FROM     run dir of an earlier run to continue from its last complete checkpoint (same SETUP
#            and STRANGE; the seed is then ignored, both RNGs come from the checkpoint).
#   FROM_RUN the same by run name, resolved at job start to the one runs/<date>_<name> folder, so
#            a chained segment can be submitted before the folder's date is known.
#   BIN      default the dev release.
set -uo pipefail
TREE_DIR=${TREE_DIR:?set TREE_DIR to the repository or worktree that holds the launchers}
ROOT=${WS:-$(dirname "$(dirname "$(git -C "$TREE_DIR" rev-parse --path-format=absolute --git-common-dir)")")}
LAUNCH=$TREE_DIR/production/hasen/perlmutter_cpu/traj48_puregrid_cpu.sh
BIN=${BIN:-$ROOT/installs/dev/fork-7a1cdf7b_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
SETUP=${SETUP:-baseline}
ROUTES=${ROUTES:-cpu}
STRANGE=${STRANGE:-single}
DENSE=${DENSE:-0}
MG=${MG:-all}
KERNEL=${KERNEL---dslash-unroll}
NTRAJ=${NTRAJ:-1}
TMIN=${TMIN:-180}
NAME=${NAME:-pmcpu_gate48_${SETUP}}
FROM=${FROM:-}
FROM_RUN=${FROM_RUN:-}
if [ -n "$FROM_RUN" ]; then
  [ -z "$FROM" ] || { echo "give FROM or FROM_RUN, not both"; exit 2; }
  mapfile -t _m < <(compgen -G "$ROOT/runs/*_${FROM_RUN}" || true)
  [ "${#_m[@]}" -eq 1 ] || { echo "FROM_RUN=$FROM_RUN matches ${#_m[@]} folders: ${_m[*]:-none}"; exit 2; }
  FROM=${_m[0]}
  echo "FROM_RUN=$FROM_RUN -> $FROM"
fi

echo "=== job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date), BIN=${BIN} LAUNCH=${LAUNCH}"
echo "SETUP=${SETUP} ROUTES=${ROUTES} STRANGE=${STRANGE} DENSE=${DENSE} MG=${MG} KERNEL='${KERNEL}' NTRAJ=${NTRAJ} NAME=${NAME}"
lscpu | grep -E "^(Model name|Socket|Core|NUMA node\(s\))"

# No route, speed-up or MG knob may leak from the submitting shell into the case.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|LADDER_PROFILE$|MG_SWITCHES$|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|RESUME_FROM$|TIMEOUT_MIN$|RUN$|GRID_EXTRA_ARGS$|RAT_DEGREE_MD$)' || true)

CASE_ENV=(GRID_EXTRA_ARGS="$KERNEL")
case $ROUTES in
  cpu) CASE_ENV+=(GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20)
       [ "$SETUP" != baseline ] || CASE_ENV+=(HASEN_GRID_MG_RUNGS=0,1,2,3 HASEN_GRID_MIXED_CG_RUNGS=) ;;
  gpu) ;;
  *)   echo "unknown ROUTES '$ROUTES' (cpu gpu)"; exit 2 ;;
esac
case $SETUP in
  baseline) ;;
  w170l12)  CASE_ENV+=(LADDER_PROFILE=custom CUSTOM_LADDER=-0.2416,-0.2400,-0.2320,-0.1700,0.1000
                       CUSTOM_MDSTEPS=12 CUSTOM_LEVEL_LIGHT=0 CUSTOM_LEVEL_STRANGE=0
                       CUSTOM_LEVEL_TAIL=1 CUSTOM_LEVEL_GAUGE=2
                       CUSTOM_LEVEL_MULT_1=1 CUSTOM_LEVEL_MULT_2=1) ;;
  *)        echo "unknown SETUP '$SETUP' (baseline w170l12)"; exit 2 ;;
esac
case $STRANGE in
  single) ;;
  deg20)  CASE_ENV+=(DIAG_RAT_HI=35.0 DIAG_RAT_DEGREE=20 RAT_DEGREE_MD=20 HASEN_GRID_STRANGE_SINGLE_SHIFTS=0) ;;
  *)      echo "unknown STRANGE '$STRANGE' (single deg20)"; exit 2 ;;
esac
case $DENSE in
  0) CASE_ENV+=(HASEN_GRID_MG_DENSE_RUNGS= HASEN_GRID_MG_DENSE_HEATBATH_RUNGS=) ;;
  1) ;;
  *) echo "DENSE must be 0 or 1, got '$DENSE'"; exit 2 ;;
esac
case $MG in
  all)  CASE_ENV+=(MG_SWITCHES=on) ;;
  noeo) CASE_ENV+=(MG_SWITCHES=on GRID_MG_COARSE_EO=0 GRID_MG_COARSE_HALF=0 GRID_MG_HALF_BASIS=0) ;;
  off)  CASE_ENV+=(MG_SWITCHES=off) ;;
  *)    echo "unknown MG '$MG' (all noeo off)"; exit 2 ;;
esac
[ "$DENSE" = 0 ] || [ "$MG" = off ] || { echo "DENSE=1 needs MG=off"; exit 2; }
[ -z "$FROM" ] || CASE_ENV+=(RESUME_FROM="$FROM")

echo
echo "---- ${CASE_ENV[*]} ($(date +%T))"
t0=$SECONDS
env WS="$ROOT" BIN="$BIN" RUN="$NAME" N_TRAJ="$NTRAJ" HMC_SEED_OFFSET=300 MPI_GEOM=3.2.2.4 TIMEOUT_MIN="$TMIN" \
  "${CASE_ENV[@]}" \
  bash "$LAUNCH"
rc=$?
echo "${NAME}: exit=${rc}  $((SECONDS - t0)) s"
# Peak resident memory per rank and node count, for sizing larger lattices.
sacct -j "$SLURM_JOB_ID" -o JobID%20,MaxRSS,AveRSS,NTasks,Elapsed 2>/dev/null | tail -4
echo "=== done $(date)"
exit "$rc"
