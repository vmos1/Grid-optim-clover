#!/bin/bash
#SBATCH --job-name=traj72-fork-cpu
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=6
#SBATCH --exclusive
#SBATCH --ntasks-per-node=12
#SBATCH --cpus-per-task=5
#SBATCH --mem=0
#SBATCH --time=1-00:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/traj72_fork_cpu_%j.log
#
# One segment of a 72^3x144 chain through traj72_puregrid_lq3.sh: 6 lq3 nodes x 12 ranks x 5 cores
# (--mpi 3.2.3.4, local 24.36.24.36), --threads 5 --shm 2048 --dslash-asm, for up to a day. Another
# node count n takes sbatch --nodes=<n> and MPI_GEOM with 12n ranks (4 nodes: 3.2.2.4). The
# run stops at TIMEOUT_MIN (default 1410, i.e. 23.5 h, leaving time for the start-up and the
# summary) or after NO_METROP + N_TRAJ trajectories, whichever comes first; every completed
# trajectory is checkpointed, so the next segment resumes from the last one.
#
# PHASE picks the algorithm (the launcher's options; anything set at submission overrides):
#   warmup (default)  from a disordered field: the first 5 trajectories without the Metropolis test
#                     (NO_METROP=5, the launcher's limit per chain) and one with it, MDSTEPS=8, CG
#                     on every rung (no multigrid), the strange force multishift in double
#                     precision (HASEN_GRID_STRANGE_MD_DOUBLE=1; the mixed-precision one can need
#                     ~500x the iterations on rough fields), the strange rational on [7e-4, 100]
#                     checked at every refresh without aborting (a disordered field's largest
#                     eigenvalue reaches ~35, the top of the 48^3 range).
#   therm             the next segments: the Metropolis test on every trajectory (NO_METROP=0),
#                     N_TRAJ=auto (a resume runs as many trajectories as the resumed run's times
#                     project to finish an hour before TIMEOUT_MIN, then exits 0; a fresh start
#                     or a changed algorithm needs N_TRAJ at submission), MDSTEPS=12, CG on every
#                     rung, strange force in double, the rational on [7e-4, 100] checked at every
#                     refresh, aborting on a failure. Chain segments with --dependency=afterok:
#                     the next starts when this one finishes its N_TRAJ, and waits on a failure.
#   late              as therm, with the fastest settings for a field past the rough stage (validated
#                     from plaquette ~0.537): the light ratio rungs on the multigrid (blocks 4.6.4.6 /
#                     3.3.3.3, which fit --mpi 3.2.3.4; 3.2.2.4 needs GRID_MG_BLOCK=4.6.6.6), the
#                     ladder -0.2423, -0.2385, -0.2320, -0.1700 with the tail +0.1000 on its own
#                     level at half the outer step,
#                     the strange force by ConjugateGradientMultiShiftSingleShifts, the bounds
#                     checked every 5th refresh. Same action as therm. The first segment after
#                     another phase or binary needs N_TRAJ: the resumed run's times do not apply.
#   none              the launcher's defaults only (Metropolis on every trajectory, MDSTEPS 16,
#                     rational [7e-4, 35] checked every 10th refresh with abort, CG on every rung);
#                     the caller sets the rest.
# A fresh chain needs GAUGE_START (default hot here); with RESUME_FROM the chain continues and
# GAUGE_START is not passed.
# Optional at submission: PHASE, RUN (default lq3_l72_<phase>), TAG (suffix for the run name),
# RESUME_FROM, RESUME_TRAJ, GAUGE_START, HMC_SEED_OFFSET, N_TRAJ, NO_METROP, MDSTEPS, TRAJL, LADDER, TAIL_LEVEL, RAT_LO, RAT_HI,
# RAT_DEGREE, RAT_BOUNDS_CHECK_FREQ, RAT_BOUNDS_CHECK_ABORT, TIMEOUT_MIN, MPI_GEOM (default
# 3.2.3.4), MG_SWITCHES (on, the default, or off), HASEN_GRID_* and
# GRID_MG_* (routes, speed-ups, multigrid blocks), BIN (default the release named below),
# TREE_DIR (default this worktree).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-$ROOT/builds/worktrees/fork-lq3-v63}
LAUNCH=$TREE_DIR/production/hasen/lq/traj72_puregrid_lq3.sh
BIN=${BIN:-$ROOT/installs/prod/fork-5a1cc172_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
PHASE=${PHASE:-warmup}
TAG=${TAG:-}
# Kept under another name: a RUN given at submission is exported, so the scrub below unsets it.
RUN_NAME=${RUN:-lq3_l72_${PHASE}${TAG}}

echo "=== job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date), BIN=${BIN} PHASE=${PHASE} RUN=${RUN_NAME} LAUNCH=${LAUNCH}"
lscpu | grep -E "^(Model name|Socket|Core|NUMA node)"

# The phase's settings first, then anything the submitter set (which wins).
case $PHASE in
  warmup) CASE_ENV=(NO_METROP=5 N_TRAJ=1 MDSTEPS=8 RAT_LO=7e-4 RAT_HI=100 RAT_BOUNDS_CHECK_FREQ=1
                    RAT_BOUNDS_CHECK_ABORT=0 HASEN_GRID_STRANGE_MD_DOUBLE=1) ;;
  therm)  CASE_ENV=(NO_METROP=0 N_TRAJ=auto MDSTEPS=12 RAT_LO=7e-4 RAT_HI=100 RAT_BOUNDS_CHECK_FREQ=1
                    RAT_BOUNDS_CHECK_ABORT=1 HASEN_GRID_STRANGE_MD_DOUBLE=1) ;;
  late)   CASE_ENV=(NO_METROP=0 N_TRAJ=auto MDSTEPS=12 RAT_LO=7e-4 RAT_HI=100 RAT_BOUNDS_CHECK_FREQ=5
                    RAT_BOUNDS_CHECK_ABORT=1 HASEN_GRID_STRANGE_MD_DOUBLE=0 HASEN_GRID_STRANGE_SINGLE_SHIFTS=1
                    LADDER=-0.2423,-0.2385,-0.2320,-0.1700,0.1000 TAIL_LEVEL=middle
                    HASEN_GRID_MG_RUNGS=0,1,2,3 HASEN_GRID_MG_HEATBATH_RUNGS=0,1
                    GRID_MG_BLOCK=4.6.4.6 GRID_MG_BLOCK2=3.3.3.3 GRID_MG_SUBSPACE_MAXITER=20) ;;
  none)   CASE_ENV=() ;;
  *)      echo "unknown PHASE '$PHASE' (warmup therm late none)"; exit 2 ;;
esac
USER_ENV=()
for v in N_TRAJ NO_METROP MDSTEPS TRAJL LADDER TAIL_LEVEL RAT_LO RAT_HI RAT_DEGREE RAT_BOUNDS_CHECK_FREQ RAT_BOUNDS_CHECK_ABORT HMC_SEED_OFFSET MG_SWITCHES; do
  [ -z "${!v+x}" ] || USER_ENV+=("$v=${!v}")
done
while read -r v; do
  USER_ENV+=("$v=${!v}")
done < <(compgen -e | grep -E '^(HASEN_GRID_|GRID_MG_)' || true)
START_ENV=()
if [ -n "${RESUME_FROM:-}" ]; then
  START_ENV=(RESUME_FROM="$RESUME_FROM")
  [ -z "${RESUME_TRAJ:-}" ] || START_ENV+=(RESUME_TRAJ="$RESUME_TRAJ")
else
  START_ENV=(GAUGE_START="${GAUGE_START:-hot}")
fi
T_MIN=${TIMEOUT_MIN:-1410}
G_MPI=${MPI_GEOM:-3.2.3.4}

# Nothing else may leak from the submitting shell: what the submitter set was captured above and
# is passed explicitly below.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|WCF_|CKPT_|RAT_|MG_SWITCHES$|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|NO_METROP$|MDSTEPS$|TRAJL$|LADDER$|TAIL_LEVEL$|RESUME_FROM$|RESUME_TRAJ$|GAUGE_START$|IMPORT_CFG$|DEVICE_MEM_MB$|TIMEOUT_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

echo "---- ${PHASE}: MPI_GEOM=${G_MPI} ${START_ENV[*]} ${CASE_ENV[*]:-} ${USER_ENV[*]:-} ($(date +%T))"
t0=$SECONDS
env WS="$ROOT" BIN="$BIN" RUN="$RUN_NAME" MPI_GEOM="$G_MPI" TIMEOUT_MIN="$T_MIN" \
  GRID_EXTRA_ARGS=--dslash-asm "${START_ENV[@]}" "${CASE_ENV[@]}" "${USER_ENV[@]}" \
  bash "$LAUNCH"
rc=$?
echo "${PHASE}: exit=${rc}  $((SECONDS - t0)) s"
echo "=== done $(date)"
exit "$rc"
