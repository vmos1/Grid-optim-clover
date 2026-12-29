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
#SBATCH --time=01:00:00
#SBATCH --output=/lustre2/nplqcd/vayyar/grid_qcd/logs/gate16_fork_cpu_%j.log
#
# The 16^3 gate of the fork's lq3 (CPU) release against a Perlmutter GPU run of the same settings
# (the reference): one whole lq3 node (EPYC 9355, 64 cores), 4 ranks x 16 cores with 16 OpenMP
# threads, srun --mpi=pmix --cpu-bind=cores (smoke16_puregrid_lq3.sh). The CPU twin of
# gate16_fork_gpu_job.sh. Every physics and solver setting is the reference's ENV line:
# 2 trajectories, seed 200, --mpi 1.1.2.2 (the reference's split too), Grid MG on rungs 0,1 and
# their heatbaths, GRID_MG_BLOCK2=2.2.1.3 (the reference's; lq3's 48^3 CPU blocks 4.6.6.4 /
# 2.2.2.3 do not divide 16 and are not used here), and the ten HASEN_GRID_* speed-ups (seven are
# the launcher's defaults; SHARE_OP_FIELDS, RELIABLE_CG and FUSED_OUTER were set by the reference
# job, so they are set here).
# Machine-side difference: Grid runs --threads 16 --shm 2048 plus --dslash-asm (lq3 production's
# AVX-512 Wilson kernel), so the gate exercises the kernel production runs; it
# changes rounding only. Pass GRID_EXTRA_ARGS= (empty) at submission for the plain kernel.
# QOS normal (1 day, no per-job caps); lq3 nodes are exclusive, --mem=0 gives the whole node.
# Trajectory cases (CASES, default all four) and standalone tests (TESTS, default all):
#   mixed    the reference's settings: the strange force by ConjugateGradientMultiShiftMixedPrec.
#   single   the same with HASEN_GRID_STRANGE_SINGLE_SHIFTS=1 (the 48^3 launcher's default):
#            agrees with `mixed` to the strange force's solver tolerance, not to rounding.
#   mg       single with the multigrid's faster settings (the 48^3 launcher's MG_SWITCHES=on):
#            agrees with `single` to the light solves' tolerance, not to rounding.
#   mgall    mg with the three settings the lq3 launchers leave off as well (the level-1 even-odd
#            solve, the 16-bit level-1 matrix and basis): the GPU nodes' set. Agrees as mg.
#   tests    test_multishift_single_shifts, test_cmunu_stencil, test_half_basis and
#            test_grid_mg_odd from the release's bin/; NAME:mg runs NAME with mgall's
#            settings. Off CUDA the barriers that keep the fused and the separate kernels
#            bit-identical compile to nothing, so exact equality is reported (--require-exact 0,
#            the STOUTSTAGE lines), not required.
# CASES= or TESTS= (empty) skips that part.
# The comparison runs afterwards on the login node (production/hasen/tools/compare_smoke_logs.py).
# Optional: BIN (default the production release), TAG (suffix for the run name), TREE_DIR (default the
# lq3 worktree), GRID_EXTRA_ARGS (default --dslash-asm).
set -uo pipefail
ROOT=/lustre2/nplqcd/vayyar/grid_qcd
TREE_DIR=${TREE_DIR:-$ROOT/builds/worktrees/fork-lq3-v63}
LAUNCH=$TREE_DIR/production/hasen/lq/smoke16_puregrid_lq3.sh
BIN=${BIN:-$ROOT/installs/prod/fork-5a1cc172_cpu/bin/gen_qcd_hasenbusch_tune_compact_schur_fork}
TAG=${TAG:-}
EXTRA=${GRID_EXTRA_ARGS---dslash-asm}
CASES=${CASES-mixed single mg mgall}
TESTS=${TESTS-test_multishift_single_shifts test_cmunu_stencil test_half_basis test_grid_mg_odd test_grid_mg_odd:mg}

echo "=== job ${SLURM_JOB_ID} on $(hostname), $(date), BIN=${BIN} LAUNCH=${LAUNCH} extra='${EXTRA}'"
echo "cases='${CASES}' tests='${TESTS}'"
lscpu | grep -E "^(Model name|Socket|Core|Thread|NUMA node)"
numactl -H | head -3 || echo "numactl -H failed"

# No route, speed-up or MG knob may leak from the submitting shell: the case passes its own.
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(FORCES_|HASEN_|GRID_MG_|CUSTOM_|DIAG_|MPI_GEOM$|HMC_SEED_OFFSET$|N_TRAJ$|CASE_MIN$|RUN$|GRID_EXTRA_ARGS$)' || true)

# The multigrid's faster settings, those the 48^3 launcher turns on. 16^3 has two multigrid rungs:
# the lighter one takes the even-odd coarsest level, and none needs the stronger smoother.
MG_FAST=(GRID_MG_GCR_REDUCE=fused GRID_MG_COARSE_EO=0 GRID_MG_COARSE2_CA=1 GRID_MG_COARSE_HALF=0
         GRID_MG_HALF_BASIS=0 GRID_MG_OUTER_FP32=1 HASEN_GRID_REUSE_SOLUTION=1
         HASEN_GRID_MG_COARSE2_EO_RUNGS=0 HASEN_GRID_MG_SMOOTHER_FULL_RUNGS=
         HASEN_GRID_MG_DENSE_RUNGS= HASEN_GRID_MG_DENSE_HEATBATH_RUNGS=)
MG_ALL=("${MG_FAST[@]}" GRID_MG_COARSE_EO=1 GRID_MG_COARSE_HALF=1 GRID_MG_HALF_BASIS=1)  # the later value wins

rc_all=0
for case in $CASES; do
  case $case in
    mixed)  SS=0 FAST=() ;;
    single) SS=1 FAST=() ;;
    mg)     SS=1 FAST=("${MG_FAST[@]}") ;;
    mgall)  SS=1 FAST=("${MG_ALL[@]}") ;;
    *)      echo "unknown case '$case' (mixed single mg mgall)"; exit 2 ;;
  esac
  t0=$SECONDS
  env WS="$ROOT" BIN="$BIN" RUN="lq3_gate16_fork${TAG}_${case}" N_TRAJ=2 HMC_SEED_OFFSET=200 MPI_GEOM=1.1.2.2 CASE_MIN=15 \
    GRID_EXTRA_ARGS="$EXTRA" \
    HASEN_GRID_MG_RUNGS=0,1 HASEN_GRID_MG_HEATBATH_RUNGS=0,1 GRID_MG_BLOCK2=2.2.1.3 \
    HASEN_GRID_SHARE_OP_FIELDS=1 HASEN_GRID_RELIABLE_CG=1 HASEN_GRID_FUSED_OUTER=1 \
    HASEN_GRID_STRANGE_SINGLE_SHIFTS=$SS "${FAST[@]}" \
    bash "$LAUNCH"
  rc=$?
  echo "gate16 ${case}: exit=${rc}  $((SECONDS - t0)) s"
  [ "$rc" -eq 0 ] || rc_all=$rc
done

CFG=$ROOT/inputs/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime
export LQ_TARGET=cpu WS=$ROOT
# shellcheck source=/dev/null
source "$TREE_DIR/machines/lq.sh" || { echo "sourcing machines/lq.sh failed"; exit 2; }
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK} OMP_PLACES=cores OMP_PROC_BIND=close
for t in $TESTS; do
  name=${t%:mg}
  exe=$(dirname "$BIN")/$name
  [ "$t" = "$name" ] && FAST=() || FAST=("${MG_ALL[@]}")
  [ -x "$exe" ] || { echo "TEST $t: not in the release, skipped"; rc_all=1; continue; }
  case $name in
    test_multishift_single_shifts) targs=(--cfg "$CFG" --require-exact 0) ;;
    test_grid_mg_odd)              targs=(--cfg "$CFG") ;;
    *)                             targs=() ;;
  esac
  read -r -a xargs_grid <<< "$EXTRA"
  tlog=$ROOT/logs/${t/:/_}_lq3_${SLURM_JOB_ID}.log
  t0=$SECONDS
  env "${FAST[@]}" timeout -k 30s 12m srun --mpi=pmix --nodes=1 --ntasks=4 --cpus-per-task="$SLURM_CPUS_PER_TASK" --cpu-bind=cores \
    "$exe" --grid 16.16.16.48 --mpi 1.1.2.2 --threads "$SLURM_CPUS_PER_TASK" --shm 2048 "${xargs_grid[@]}" "${targs[@]}" > "$tlog" 2>&1
  rc=$?
  echo "TEST $t: exit=${rc}  $((SECONDS - t0)) s  log $tlog"
  grep -a -E 'TEST RESULT|RESULT:|PASS|FAIL' "$tlog" | tail -20
  [ "$rc" -eq 0 ] || rc_all=$rc
done
rc=$rc_all
echo "=== done $(date)"
exit "$rc"
