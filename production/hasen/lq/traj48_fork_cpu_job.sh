#!/bin/bash
#SBATCH --job-name=traj48-fork-cpu
#SBATCH --partition=lq3_cpu
#SBATCH --account=nplqcd.lq3_cpu
#SBATCH --qos=normal
#SBATCH --nodes=6
#SBATCH --exclusive
#SBATCH --ntasks-per-node=8
#SBATCH --cpus-per-task=8
#SBATCH --mem=0
#SBATCH --time=03:30:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/traj48_fork_cpu_%j.log
#
# The 48^3 gate of the fork's lq3 (CPU) release: one trajectory from cfg_2000, seed 300, the
# baseline ladder, against a Perlmutter GPU run of the same settings (the reference). The CPU twin
# of traj48_fork_gpu_job.sh, through traj48_puregrid_lq3.sh, in lq3's production layout: 6 nodes x
# 8 ranks x 8 cores, --mpi 3.2.2.4 (48 ranks, local 16.24.24.24; Perlmutter ran 1.2.2.4 on 16
# GPUs), --threads 8 --shm 2048.
#
# One case. ROUTES picks the solver settings (both keep the physics; dH agrees to solver
# tolerance):
#   lq3 (default)  lq3 production: --dslash-asm (AVX-512 kernel),
#                  rung PF3 on the shared multigrid (HASEN_GRID_MG_RUNGS=0,1,2,3, no mixed-
#                  precision CG rung), and lq3's CPU multigrid blocks GRID_MG_BLOCK=4.6.6.4
#                  GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20 instead of the driver's
#                  GPU-tuned 4.4.4.4 / 2.3.3.3 / 30 that Perlmutter ran. Heatbath routes stay
#                  Perlmutter's (multigrid 0,1, mixed-precision CG 2,3). The blocks change
#                  solver iterations, not physics beyond solver tolerance.
#   perlmutter     the launcher's defaults = Perlmutter's routes and multigrid tunables
#                  (multigrid 0,1,2, mixed-precision CG 3, blocks 4.4.4.4 / 2.3.3.3, plain
#                  kernel): the closest run to the reference; expect it slower than lq3.
# Routes and the ten HASEN_GRID_* speed-ups are otherwise the launcher's defaults, which are the
# reference's. MG and DENSE (below) pick the multigrid's other settings, for either ROUTES.
# Time: up to ~5,400 s (90 min) per trajectory, plus reading the 6.1 GB start and writing a
# 7.2 GB checkpoint (~1-2 min each on Lustre) and the binding probe. TIMEOUT_MIN=180 is twice
# that, the job 3.5 h.
# Optional: BIN (default the production release), TAG (suffix for the run name), ROUTES (lq3 | perlmutter),
# TREE_DIR (default the lq3 worktree).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-$ROOT/builds/worktrees/fork-lq3-v63}
LAUNCH=$TREE_DIR/production/hasen/lq/traj48_puregrid_lq3.sh
BIN=${BIN:-$ROOT/installs/prod/fork-5a1cc172_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
ROUTES=${ROUTES:-lq3}
# NTRAJ (default 1), TMIN (launcher timeout in minutes, default 180; keep it under --time) and
# NAME (run name, default lq3_gate48_fork${TAG}) turn the gate into a chain from cfg_2000, e.g.
#   sbatch --time=13:00:00 --export=ALL,NTRAJ=10,TMIN=750,NAME=lq3_chain48_fork <this file>
NTRAJ=${NTRAJ:-1}
TMIN=${TMIN:-180}
NAME=${NAME:-lq3_gate48_fork${TAG}}
# SETUP: baseline (default, the baseline ladder) or w170l12 (the 48^3 production setup: ladder
# -0.2416, -0.2400, -0.2320, -0.1700 / tail +0.1000, light+strange 12 / tail 24 / gauge 48).
# w170l12 keeps the launcher's routes (multigrid on rungs 0-2, below -0.226; mixed-precision CG
# on rung 3), with lq3's CPU multigrid blocks and --dslash-asm.
# Other layouts: override on the sbatch line, e.g. 4 nodes as
#   sbatch --nodes=4 --ntasks-per-node=12 --cpus-per-task=5 ...  (still --mpi 3.2.2.4, 48 ranks)
SETUP=${SETUP:-baseline}
# STRANGE: the strange quark's rational approximation and force solver.
#   single (default)  the launcher's: [7e-4, 32], degree 15 for the action and the heatbath, 12
#                     for the force, ConjugateGradientMultiShiftSingleShifts.
#   deg20             the earlier setting: [7e-4, 35], degree 20 for all,
#                     ConjugateGradientMultiShiftMixedPrec. Continues a chain started with it, and
#                     compares two binaries at equal settings.
STRANGE=${STRANGE:-single}
# MG: the multigrid's faster settings. Same tolerances in all three.
#   noeo (default)  the launcher's: without the level-1 even-odd solve and the 16-bit matrix and
#                   basis, the fastest on these nodes.
#   all             every one, as on the GPU nodes.
#   off             the driver's defaults.
MG=${MG:-noeo}
# DENSE: 0 (default) the multigrid's coarsest level by GCR on every rung. 1 the driver's default,
# an exact dense solve on the two lightest rungs, whose matrix inversion runs at every multigrid
# build and refresh. Changes solver iterations, not the physics beyond solver tolerance.
DENSE=${DENSE:-0}
# FROM: run dir of an earlier run of this file to continue from its last complete checkpoint
# (the launcher's RESUME_FROM; same SETUP and the same 48 ranks; the seed is then ignored, both
# RNGs come from the checkpoint). Default: a fresh start from cfg_2000.
FROM=${FROM:-}
# FROM_RUN: the same by run name (NAME of the earlier run), resolved at job start to the one
# runs/<date>_<name> folder, so a chained segment can be submitted before the folder's date is
# known. Refused if no folder or more than one matches.
FROM_RUN=${FROM_RUN:-}
if [ -n "$FROM_RUN" ]; then
  [ -z "$FROM" ] || { echo "give FROM or FROM_RUN, not both"; exit 2; }
  mapfile -t _m < <(compgen -G "$ROOT/runs/*_${FROM_RUN}" || true)
  [ "${#_m[@]}" -eq 1 ] || { echo "FROM_RUN=$FROM_RUN matches ${#_m[@]} folders: ${_m[*]:-none}"; exit 2; }
  FROM=${_m[0]}
  echo "FROM_RUN=$FROM_RUN -> $FROM"
fi

echo "=== job ${SLURM_JOB_ID} on ${SLURM_JOB_NODELIST}, $(date), BIN=${BIN} ROUTES=${ROUTES} LAUNCH=${LAUNCH}"
echo "SETUP=${SETUP} STRANGE=${STRANGE} MG=${MG} DENSE=${DENSE} NTRAJ=${NTRAJ} NAME=${NAME}"
lscpu | grep -E "^(Model name|Socket|Core|NUMA node)"

# No route, speed-up or MG knob may leak from the submitting shell into the case.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|LADDER_PROFILE$|MG_SWITCHES$|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|RESUME_FROM$|DEVICE_MEM_MB$|TIMEOUT_MIN$|RUN$|GRID_EXTRA_ARGS$|RAT_DEGREE_MD$)' || true)

case $ROUTES in
  lq3)        CASE_ENV=(GRID_EXTRA_ARGS=--dslash-asm HASEN_GRID_MG_RUNGS=0,1,2,3 HASEN_GRID_MIXED_CG_RUNGS=
                        GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20) ;;
  perlmutter) CASE_ENV=() ;;
  *)          echo "unknown ROUTES '$ROUTES' (lq3 perlmutter)"; exit 2 ;;
esac
case $SETUP in
  baseline) ;;
  w170l12)  [ "$ROUTES" = lq3 ] || { echo "SETUP=w170l12 needs ROUTES=lq3"; exit 2; }
            CASE_ENV=(GRID_EXTRA_ARGS=--dslash-asm
                      GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3 GRID_MG_SUBSPACE_MAXITER=20
                      LADDER_PROFILE=custom CUSTOM_LADDER=-0.2416,-0.2400,-0.2320,-0.1700,0.1000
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
  1) [ "$MG" = off ] || { echo "DENSE=1 needs MG=off"; exit 2; } ;;
  *) echo "DENSE must be 0 or 1, got '$DENSE'"; exit 2 ;;
esac
case $MG in
  noeo) CASE_ENV+=(MG_SWITCHES=on GRID_MG_COARSE_EO=0 GRID_MG_COARSE_HALF=0 GRID_MG_HALF_BASIS=0) ;;
  all)  CASE_ENV+=(MG_SWITCHES=on GRID_MG_COARSE_EO=1 GRID_MG_COARSE_HALF=1 GRID_MG_HALF_BASIS=1) ;;
  off)  CASE_ENV+=(MG_SWITCHES=off) ;;
  *)    echo "unknown MG '$MG' (noeo all off)"; exit 2 ;;
esac

echo
echo "---- case ${ROUTES}: ${CASE_ENV[*]:-launcher defaults} ($(date +%T))"
t0=$SECONDS
RESUME_ENV=()
[ -z "$FROM" ] || RESUME_ENV=(RESUME_FROM="$FROM")
env WS="$ROOT" BIN="$BIN" RUN="$NAME" N_TRAJ="$NTRAJ" HMC_SEED_OFFSET=300 MPI_GEOM=3.2.2.4 TIMEOUT_MIN="$TMIN" \
  "${RESUME_ENV[@]}" "${CASE_ENV[@]}" \
  bash "$LAUNCH"
rc=$?
echo "case ${ROUTES}: exit=${rc}  $((SECONDS - t0)) s"
echo
echo "=== done $(date)"
exit "$rc"
