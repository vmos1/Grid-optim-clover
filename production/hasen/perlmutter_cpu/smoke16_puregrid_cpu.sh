#!/bin/bash
# =============================================================================
# smoke16_puregrid_cpu.sh -- 16^3x48 HMC trajectories of the compact-Schur driver
# (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc) on one Perlmutter CPU node (2 x
# 64-core EPYC 7763): 4 ranks x 16 cores, one rank per NUMA domain, run INSIDE a Slurm job. Never
# allocates or submits; the job script is gate16_fork_cpu_job.sh.
#
# The AVX2 twin of ../lq/smoke16_puregrid_lq3.sh and so of ../perlmutter/smoke16_puregrid.sh:
# physics, ladder, integrator, seed, tolerances, default speed-ups, ENV line and summary are those
# launchers', value for value. Only the machine layer differs: machines/perlmutter_cpu.sh,
# srun --cpu-bind=cores with two hardware threads per core, and the AVX2 SIMD layout in the
# multigrid geometry check. Nothing GPU-side.
#
# Usage (inside a job; one line):
#   BIN=<binary> RUN=<name> bash smoke16_puregrid_cpu.sh
# Caller options, read before the scrub (everything else is fixed):
#   N_TRAJ              trajectories, default 1
#   MPI_GEOM            default 1.1.1.4; the Grid-MG route needs 1.1.2.2 (at 1.1.1.4 the level-1
#                       coarse T extent is 3, which the fp32 SIMD layout cannot split). Checked
#                       below before anything is launched.
#   HMC_SEED_OFFSET     default 200 (the reference seed)
#   HASEN_GRID_*, GRID_MG_*   routes, speed-ups and MG tunables, passed through unscrubbed and
#                       recorded in the ENV line's GRID_MG_ENV
#   GRID_EXTRA_ARGS     Grid flags appended verbatim (e.g. --dslash-unroll), recorded in GRID_FLAGS
#   CASE_MIN            timeout in minutes, default 10
#   WS                  workspace root (data/, runs/), default the folder that holds the main clone
#
# Checks before anything runs: ldd (nothing unresolved, no GPU library, Cray MPICH); the binary's
# sha256 equals its release's PROVENANCE.txt exe line; the multigrid's levels fit the decomposition
# (when HASEN_GRID_MG_RUNGS is set); every rank starts and holds its own cores (a probe step
# through the same srun line).
#
# Output: runs/<YYYY_M_D>_<RUN>/ with hmc.log and numa_binding.txt. Line 1 of hmc.log is the ENV
# line in the SMOKE16_PUREGRID format (same keys, same order as ../perlmutter; MPICH_IPC and
# MPICH_RDMA read "na"), then GRID_HASH, BIN_PATH, NUMA, CMD, and one LAUNCH line with this
# machine's facts. Refuses to overwrite.
# =============================================================================
set -o pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
# The workspace (data/, runs/) is the folder that holds the main clone. This repository may be a git
# worktree elsewhere, so it is found through the clone's shared .git directory, not as REPO/.. .
ROOT=${WS:-$(dirname "$(dirname "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)")")}

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
USAGE="usage: BIN=<binary> RUN=<name> [N_TRAJ=n] bash $0 (inside a Slurm job)"

# ---- 1. Inputs ----------------------------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "not inside a Slurm job (SLURM_JOB_ID unset). $USAGE"
[ -n "${BIN:-}" ] || die "BIN is not set. $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set. $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
{ [ -d "$ROOT/data" ] && [ -d "$ROOT/runs" ]; } || die "workspace root $ROOT has no data/ or runs/ (set WS)"
G_NTRAJ=${N_TRAJ:-1}
G_MPI=${MPI_GEOM:-1.1.1.4}
G_SEED=${HMC_SEED_OFFSET:-200}
G_MIN=${CASE_MIN:-10}
case " ${GRID_EXTRA_ARGS:-} " in
  *" --dslash-asm "*) die "--dslash-asm needs AVX-512; this machine has AVX2: use --dslash-unroll or no kernel flag" ;;
esac
[[ "$G_NTRAJ" =~ ^[1-9][0-9]*$ ]] || die "N_TRAJ must be a positive integer, got '$G_NTRAJ'"
[[ "$G_MPI" =~ ^[1-9]\.[1-9]\.[1-9]\.[1-9]$ ]] || die "MPI_GEOM must look like 1.1.1.4, got '$G_MPI'"
[[ "$G_SEED" =~ ^[0-9]+$ ]] || die "HMC_SEED_OFFSET must be a non-negative integer, got '$G_SEED'"
[[ "$G_MIN" =~ ^[1-9][0-9]*$ ]] || die "CASE_MIN must be a positive integer, got '$G_MIN'"
NTASKS=4
IFS=. read -r M1 M2 M3 M4 <<< "$G_MPI"
[ $((M1 * M2 * M3 * M4)) -eq "$NTASKS" ] || die "MPI_GEOM=$G_MPI needs $((M1 * M2 * M3 * M4)) ranks; this launcher runs $NTASKS"
[ "${SLURM_JOB_NUM_NODES:-1}" -eq 1 ] || die "this launcher runs on one node; the job has $SLURM_JOB_NUM_NODES"
# Slurm counts hardware threads here, two per core; Grid runs one OpenMP thread per core.
HWT=${SLURM_CPUS_PER_TASK:-32}
{ [[ "$HWT" =~ ^[1-9][0-9]*$ ]] && [ $(( HWT % 2 )) -eq 0 ]; } || die "SLURM_CPUS_PER_TASK must be even (2 x cores per rank), got '$HWT'"
CPT=$(( HWT / 2 ))

# ---- 2. Environment, loader and release checks ---------------------------------------------------
export WS=$ROOT
# shellcheck source=/dev/null
source "$REPO/machines/perlmutter_cpu.sh" || die "sourcing $REPO/machines/perlmutter_cpu.sh failed"
set -u
LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
if printf '%s\n' "$LDD_OUT" | grep -q 'not found'; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "ldd reports unresolved libraries for $BIN on $(hostname)"
fi
# A binary linked to CUDA or to Cray's GPU transport layer is a GPU build.
if printf '%s\n' "$LDD_OUT" | grep -q -i -E 'cuda|mpi_gtl'; then
  die "$BIN loads GPU libraries: not a CPU build"
fi
LIBMPI=$(printf '%s\n' "$LDD_OUT" | grep -o -m1 '/[^ ]*libmpi_gnu[^ ]*' || true)
[ -n "$LIBMPI" ] || die "$BIN does not load Cray MPICH (libmpi_gnu*)"
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
PROV=$(dirname "$(dirname "$BIN")")/PROVENANCE.txt
if [ -f "$PROV" ]; then
  WANT=$(grep -m1 '^exe:' "$PROV" | grep -o 'sha256=[0-9a-f]*' | cut -d= -f2)
  [ "$WANT" = "$BIN_SHA256" ] || die "sha256 of $BIN is $BIN_SHA256, its release record $PROV says '${WANT}'"
fi
command -v numactl >/dev/null 2>&1 || die "numactl not found on $(hostname)"

# ---- 3. Clear every knob this run does not set ----------------------------------------------------
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|NO_METROP$|IMPORT_CFG$|N_TRAJ$)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')
# Production speed-ups ON unless the caller sets VAR=0. Each has a CPU code path; the names are
# the GPU launcher's, unchanged.
for v in HASEN_GRID_FUSED_CLOVER_FORCE HASEN_GRID_DEVICE_CB HASEN_GRID_BATCH_SMEAR HASEN_GRID_IMPORT_SKIP HASEN_GRID_SHARE_FIELDSTRENGTH HASEN_GRID_GPU_CLOVER_INV HASEN_GRID_CLOVER_STENCIL; do
  if [ -z "${!v:-}" ]; then
    if [ "$(grep -c -a -F "$v" "$BIN" || true)" -gt 0 ]; then
      export "$v=1"
    else
      echo "WARNING: $BIN predates $v: running without it" >&2
    fi
  fi
done
# Every HASEN_GRID_* the caller set to anything but 0 must be named in the binary: an unknown
# name would be ignored silently and the run would not be what its ENV line says.
while read -r v; do
  [ -n "$v" ] || continue
  [ "${!v}" = 0 ] || grep -q -a -F "$v" "$BIN" || die "$v is set but $BIN does not contain that name"
done < <(compgen -e | grep '^HASEN_GRID_')

# ---- 4. Physics: the 16^3x48 cl3 recipe ---------------------------------------------------------
export LATT=16.16.16.48
export IMPORT_CFG=$ROOT/data/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime
[ -f "$IMPORT_CFG" ] || die "starting configuration not found: $IMPORT_CFG"
export BETA=6.1
export CSW=1.24930970916466
export U0=0.832605301399891          # the driver's own default 1.0 is tree level, wrong here
export MASS_LIGHT=-0.245
export MASS_STRANGE=-0.2050
export STOUT_RHO=0.125 STOUT_NSMEAR=1
export RAT_LO=1e-4 RAT_HI=100 RAT_DEGREE=20

# ---- 5. Ladder and integrator --------------------------------------------------------------------
export HASEN_LADDER=-0.245,-0.20,-0.10
export INTEGRATOR=ForceGradient
export HASEN_TAIL_LEVEL=outer
export GAUGE_INNER_MULT=2
export TRAJL=0.35355339059327379
export MDSTEPS=4
export N_TRAJ=$G_NTRAJ

# ---- 6. Seed and tolerances -----------------------------------------------------------------------
export HMC_SEED_OFFSET=$G_SEED
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=1e-9

# ---- 7. MG geometry check -------------------------------------------------------------------------
# The multigrid's levels are the lattice / GRID_MG_BLOCK (driver default 4.4.4.4) and that /
# GRID_MG_BLOCK2 (default 2.3.3.3). On every level each rank's extent must be whole, divisible by
# the fp32 SIMD layout in z and t (1.1.2.2 for AVX2; AVX-512 and GPU builds have 1.2.2.2), and the
# red-black half of x must split evenly over the x ranks. A bad layout otherwise dies minutes into
# the run.
if [ -n "${HASEN_GRID_MG_RUNGS:-}" ]; then
  IFS=. read -r -a L <<< "$LATT"
  IFS=. read -r -a P <<< "$G_MPI"
  IFS=. read -r -a B1 <<< "${GRID_MG_BLOCK:-4.4.4.4}"
  IFS=. read -r -a B2 <<< "${GRID_MG_BLOCK2:-2.3.3.3}"
  S=(1 1 2 2)
  for d in 0 1 2 3; do
    for lvl in 0 1 2; do
      case $lvl in
        0) g=${L[$d]} ;;
        1) [ $(( L[d] % B1[d] )) -eq 0 ] || die "MG geometry: dim $d lattice ${L[$d]} not divisible by GRID_MG_BLOCK ${B1[$d]}"
           g=$(( L[d] / B1[d] )) ;;
        2) [ $(( g % B2[d] )) -eq 0 ] || die "MG geometry: dim $d level-1 extent $g not divisible by GRID_MG_BLOCK2 ${B2[$d]}"
           g=$(( g / B2[d] )) ;;
      esac
      [ $(( g % P[d] )) -eq 0 ] || die "MG geometry: dim $d level-$lvl extent $g not divisible by $G_MPI's ${P[$d]} ranks"
      [ $(( (g / P[d]) % S[d] )) -eq 0 ] || die "MG geometry: dim $d level-$lvl local extent $(( g / P[d] )) not divisible by the fp32 SIMD layout ${S[$d]} (change MPI_GEOM)"
      if [ "$d" = 0 ]; then
        { [ $(( g % 2 )) -eq 0 ] && [ $(( (g / 2) % P[0] )) -eq 0 ]; } || die "MG geometry: x level-$lvl extent $g: its red-black half does not split over ${P[0]} x ranks"
      fi
    done
  done
fi

# ---- 8. Threads and Grid flags --------------------------------------------------------------------
export OMP_NUM_THREADS=$CPT OMP_PLACES=cores OMP_PROC_BIND=close
GRID_ARGS=(--grid "$LATT" --mpi "$G_MPI" --threads "$CPT" --shm 2048)
read -r -a GRID_EXTRA_WORDS <<< "${GRID_EXTRA_ARGS:-}"
GRID_ARGS+=("${GRID_EXTRA_WORDS[@]}")

# ---- 9. Run directory (refuse to overwrite) --------------------------------------------------------
DATE_TAG=$(date +%Y_%-m_%-d)
RUN_DIR=$ROOT/runs/${DATE_TAG}_${RUN}
[ -e "$RUN_DIR" ] && die "run directory already exists, refusing to overwrite: $RUN_DIR"
mkdir "$RUN_DIR" || die "cannot create $RUN_DIR"
LOG=$RUN_DIR/hmc.log

# ---- 10. Binding: srun places each rank on CPT cores; memory is first-touch local --------------------
# srun does not inherit the job's --cpus-per-task, so it is passed again.
SRUN=(srun --nodes=1 --ntasks="$NTASKS" --cpus-per-task="$HWT" --cpu-bind=cores --chdir="$RUN_DIR")
PROBE='echo "cpus=$(taskset -cp $$ | cut -d: -f2 | tr -d " ") $(numactl --show 2>/dev/null | grep -E "^(nodebind|membind)" | tr "\n" " ")"'
# Gate: every rank reports its cores and NUMA binding; a failure stops here.
if ! timeout -k 10s 3m "${SRUN[@]}" --label bash -c "$PROBE" > "$RUN_DIR/numa_binding.raw" 2>&1; then
  cat "$RUN_DIR/numa_binding.raw" >&2
  die "binding probe failed: srun could not start every rank. Nothing was run (rundir $RUN_DIR)."
fi
sed -n -E 's/^ *([0-9]+): /\1: /p' "$RUN_DIR/numa_binding.raw" | sort -n > "$RUN_DIR/numa_binding.txt"
[ "$(wc -l < "$RUN_DIR/numa_binding.txt")" -eq "$NTASKS" ] || die "binding probe returned $(wc -l < "$RUN_DIR/numa_binding.txt") of $NTASKS ranks (see $RUN_DIR/numa_binding.raw)"
# No two ranks of a node may hold the same cores.
DUP=$(grep -o 'cpus=[^ ]*' "$RUN_DIR/numa_binding.txt" | sort | uniq -d | head -3)
[ -z "$DUP" ] || die "ranks share cores: $DUP (see $RUN_DIR/numa_binding.txt)"

# ---- 11. Provenance: ENV line = line 1 of the log --------------------------------------------------
GRID_HASH_LINE=$(strings -a "$BIN" | grep -m1 -E '^[0-9a-f]{40}: ' || true)
GRID_SHA=${GRID_HASH_LINE:0:40}
GRID_SHA=${GRID_SHA:-unknown}
case "$GRID_HASH_LINE" in *uncommit*) GRID_DIRTY=yes ;; *) GRID_DIRTY=no ;; esac
MG_ENV=$(compgen -e | grep -E '^(GRID_MG_|HASEN_GRID_|STRANGE_EVEN$)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)
printf 'ENV SMOKE16_PUREGRID RUN=%s JOBID=%s BIN=%s BIN_SHA256=%s GRID_SHA=%s GRID_DIRTY=%s LATT=%s MPI=%s NTASKS=%s IMPORT_CFG=%s SEED=%s N_TRAJ=%s MDSTEPS=%s TRAJL=%s INTEGRATOR=%s GAUGE_INNER_MULT=%s LADDER=%s TAIL_LEVEL=%s MASS_LIGHT=%s MASS_STRANGE=%s CSW=%s BETA=%s U0=%s STOUT_RHO=%s STOUT_NSMEAR=%s RAT=%s/%s/%s TOL_DRV=%s TOL_ACT=%s TOL_STRANGE=%s METROP=on MPICH_IPC=%s MPICH_RDMA=%s GRID_MG_RUNGS=%s GRID_MG_HB=%s GRID_MIXED=%s GRID_MIXED_HB=%s GRID_MG_ENV="%s" GRID_FLAGS="%s" STRANGE_LEVEL=%s STRANGE_INNER_MULT=%s STRANGE_RUNGS=%s LEVEL_LIGHT=%s LEVEL_STRANGE=%s LEVEL_TAIL=%s LEVEL_GAUGE=%s LEVEL_MULT=%s CKPT_DIR=%s CKPT_RESUME_TRAJ=%s\n' \
  "$RUN" "$SLURM_JOB_ID" "$(basename "$BIN")" "$BIN_SHA256" "$GRID_SHA" "$GRID_DIRTY" \
  "$LATT" "$G_MPI" "$NTASKS" "$(basename "$IMPORT_CFG")" "$HMC_SEED_OFFSET" "$N_TRAJ" \
  "$MDSTEPS" "$TRAJL" "$INTEGRATOR" "$GAUGE_INNER_MULT" "$HASEN_LADDER" "$HASEN_TAIL_LEVEL" \
  "$MASS_LIGHT" "$MASS_STRANGE" "$CSW" "$BETA" "$U0" "$STOUT_RHO" "$STOUT_NSMEAR" \
  "$RAT_LO" "$RAT_HI" "$RAT_DEGREE" "$TUNE_CG_TOL_DERIV" "$TUNE_CG_TOL_ACTION" \
  "$TUNE_CG_TOL_STRANGE" na na \
  "${HASEN_GRID_MG_RUNGS:-none}" "${HASEN_GRID_MG_HEATBATH_RUNGS:-none}" \
  "${HASEN_GRID_MIXED_CG_RUNGS:-none}" "${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}" \
  "$MG_ENV" "${GRID_ARGS[*]}" default default none none none none none none none none > "$LOG"
{
  printf 'GRID_HASH %s\n' "${GRID_HASH_LINE:-unknown}"
  printf 'BIN_PATH %s\n' "$BIN"
  sed 's/^/NUMA /' "$RUN_DIR/numa_binding.txt"
  printf 'CMD '
  printf '%q ' timeout -k 60s "${G_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}"
  printf '\n'
  printf 'LAUNCH host=%s target=perlmutter-cpu launcher=srun libmpi=%s cray_mpich=%s cores_per_task=%s cxx="%s" cpu="%s" numa_nodes=%s omp="OMP_NUM_THREADS=%s OMP_PLACES=%s OMP_PROC_BIND=%s" mpi_env="%s"\n' \
    "$(hostname)" "$LIBMPI" "${CRAY_MPICH_VERSION:-?}" "$CPT" \
    "$(CC --version 2>&1 | head -1)" "$(lscpu | sed -n 's/^Model name: *//p' | head -1)" "$(lscpu | sed -n 's/^NUMA node(s): *//p')" \
    "$OMP_NUM_THREADS" "$OMP_PLACES" "$OMP_PROC_BIND" \
    "$(compgen -e | grep -E '^(MPICH_|FI_)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)"
} >> "$LOG"

# ---- 12. Launch -------------------------------------------------------------------------------------
echo "running $(basename "$BIN") N_TRAJ=$N_TRAJ MPI=$G_MPI threads=$CPT -> $LOG"
timeout -k 60s "${G_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 13. Summary ----------------------------------------------------------------------------------
echo "==== $RUN: exit=$rc  log: $LOG"
grep -a -E '^(ENV|NUMA|LAUNCH) ' "$LOG"
grep -a -E 'communicator of size|Current Grid git commit hash|Initial plaquette|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|Integrator: ' "$LOG" | grep -a -v -E '^(ENV|CMD|LAUNCH) '
grep -a -E '\[0\]\[[0-9]+\] Force average' "$LOG" | head -6
grep -a -E 'Total H before trajectory|Total H after trajectory|exp\(-dH\)|Metropolis_test|Total time for trajectory|Plaquette: \[|FORCES traj=' "$LOG"
echo "log: $LOG"
exit "$rc"
