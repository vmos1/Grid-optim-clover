#!/bin/bash
# =============================================================================
# smoke16_puregrid_lq.sh -- 16^3x48 HMC trajectories of the compact-Schur driver
# (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc) on ONE whole lq2 node: 4 ranks, one
# per A100, launched with srun --mpi=pmix, run INSIDE a Slurm job. Never allocates or submits;
# the job script is gate16_fork_gpu_job.sh.
#
# The lq twin of ../perlmutter/smoke16_puregrid.sh: physics, ladder, integrator, seed,
# tolerances, default speed-ups and Grid flags are that launcher's, value for value (its sections
# 3-7). Only the machine layer differs, as in grid-lqcd-workflow's gate16_puregrid.sh (mode 1,
# release m10_gpu): machines/lq.sh (gompi OpenMPI + UCX, not Cray MPICH), srun --mpi=pmix with
# --cpu-bind=none, and a select_gpu wrapper that binds each rank to its GPU and to that GPU's NUMA
# domain as read from sysfs (--gpu-bind and --cpu-bind=cores are Perlmutter's recipe, not lq's).
#
# Usage (inside a job; one line):
#   BIN=<binary> RUN=<name> bash smoke16_puregrid_lq.sh
# Caller options, read before the scrub (everything else is fixed):
#   N_TRAJ              trajectories, default 1 (Perlmutter's SMOKE_N_TRAJ)
#   MPI_GEOM            default 1.1.1.4; the Grid-MG route needs 1.1.2.2 (at 1.1.1.4 the level-1
#                       coarse T extent is 3, which the fp32 SIMD layout cannot split)
#   HMC_SEED_OFFSET     default 200 (the reference seed)
#   HASEN_GRID_*, GRID_MG_*   routes, speed-ups and MG tunables, passed through unscrubbed and
#                       recorded in the ENV line's GRID_MG_ENV, as on Perlmutter
#   GRID_EXTRA_ARGS     Grid flags appended verbatim (e.g. --log ...), recorded in GRID_FLAGS
#   CASE_MIN            timeout in minutes, default 10
#
# Checks before anything runs: ldd (0 unresolved, libmpi from gompi's OpenMPI) with machines/lq.sh
# loaded, on this node against the real NVIDIA driver (the build on lq1 checked against a stub);
# the binary's sha256 equals its release's PROVENANCE.txt exe line; one GPU per rank; every rank
# binds its GPU and that GPU's NUMA domain (a probe step through the same wrapper).
#
# Output: runs/<YYYY_M_D>_<RUN>/ with hmc.log, select_gpu, numa_binding.txt. Line 1 of hmc.log is
# the ENV line in the fork's SMOKE16_PUREGRID format (same keys, same order as the Perlmutter
# reference; MPICH_IPC and MPICH_RDMA read "na"), then GRID_HASH, BIN_PATH, NUMA, CMD, and one
# LAUNCH line with the lq facts. Refuses to overwrite.
# =============================================================================
set -o pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
ROOT=$(cd "$REPO/.." && pwd)
GOMPI_DIR=/srv/software/el8/x86_64/eb/OpenMPI/

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
USAGE="usage: BIN=<binary> RUN=<name> [N_TRAJ=n] bash $0 (inside a Slurm job)"

# ---- 1. Inputs ----------------------------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "not inside a Slurm job (SLURM_JOB_ID unset). $USAGE"
[ -n "${BIN:-}" ] || die "BIN is not set. $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set. $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
G_NTRAJ=${N_TRAJ:-1}
G_MPI=${MPI_GEOM:-1.1.1.4}
G_SEED=${HMC_SEED_OFFSET:-200}
G_MIN=${CASE_MIN:-10}
[[ "$G_NTRAJ" =~ ^[1-9][0-9]*$ ]] || die "N_TRAJ must be a positive integer, got '$G_NTRAJ'"
[[ "$G_MPI" =~ ^[1-9]\.[1-9]\.[1-9]\.[1-9]$ ]] || die "MPI_GEOM must look like 1.1.1.4, got '$G_MPI'"
[[ "$G_SEED" =~ ^[0-9]+$ ]] || die "HMC_SEED_OFFSET must be a non-negative integer, got '$G_SEED'"
[[ "$G_MIN" =~ ^[1-9][0-9]*$ ]] || die "CASE_MIN must be a positive integer, got '$G_MIN'"
NTASKS=4
IFS=. read -r M1 M2 M3 M4 <<< "$G_MPI"
[ $((M1 * M2 * M3 * M4)) -eq "$NTASKS" ] || die "MPI_GEOM=$G_MPI needs $((M1 * M2 * M3 * M4)) ranks; this launcher runs $NTASKS"
[ "${SLURM_JOB_NUM_NODES:-1}" -eq 1 ] || die "this launcher runs on one node; the job has $SLURM_JOB_NUM_NODES"
CPT=${SLURM_CPUS_PER_TASK:-16}
[[ "$CPT" =~ ^[1-9][0-9]*$ ]] || die "SLURM_CPUS_PER_TASK must be a positive integer, got '$CPT'"

# ---- 2. Environment, loader and release checks ---------------------------------------------------
export LQ_TARGET=gpu
# shellcheck source=/dev/null
source "$REPO/machines/lq.sh" || die "sourcing $REPO/machines/lq.sh failed"
set -u
LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
N_NOTFOUND=$(printf '%s\n' "$LDD_OUT" | grep -c 'not found' || true)
if [ "$N_NOTFOUND" -ne 0 ]; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "ldd reports $N_NOTFOUND unresolved librar(y/ies) for $BIN on $(hostname)"
fi
LIBMPI=$(printf '%s\n' "$LDD_OUT" | grep -o -m1 '/[^ ]*libmpi\.so[^ ]*' || true)
[[ "$LIBMPI" == "$GOMPI_DIR"* ]] || die "$BIN loads libmpi from '$LIBMPI', not gompi's OpenMPI ($GOMPI_DIR)"
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
PROV=$(dirname "$(dirname "$BIN")")/PROVENANCE.txt
if [ -f "$PROV" ]; then
  WANT=$(grep -m1 '^exe:' "$PROV" | grep -o 'sha256=[0-9a-f]*' | cut -d= -f2)
  [ "$WANT" = "$BIN_SHA256" ] || die "sha256 of $BIN is $BIN_SHA256, its release record $PROV says '${WANT}'"
fi
command -v nvidia-smi >/dev/null 2>&1 || die "nvidia-smi not found: not a GPU node ($(hostname))"
command -v numactl >/dev/null 2>&1 || die "numactl not found on $(hostname)"

# ---- 3. Clear every knob this run does not set (smoke16_puregrid.sh section 3) -------------------
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|NO_METROP$|IMPORT_CFG$|N_TRAJ$)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')
# Production speed-ups ON unless the caller sets VAR=0 (smoke16_puregrid.sh section 3).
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

# ---- 4. Physics: the 16^3x48 cl3 recipe (smoke16_puregrid.sh section 4) --------------------------
export LATT=16.16.16.48
export IMPORT_CFG=$ROOT/inputs/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime   # sha256 62c5c61e...
[ -f "$IMPORT_CFG" ] || die "starting configuration not found: $IMPORT_CFG"
export BETA=6.1
export CSW=1.24930970916466
export U0=0.832605301399891          # the driver's own default 1.0 is tree level, wrong here
export MASS_LIGHT=-0.245
export MASS_STRANGE=-0.2050
export STOUT_RHO=0.125 STOUT_NSMEAR=1
export RAT_LO=1e-4 RAT_HI=100 RAT_DEGREE=20

# ---- 5. Ladder and integrator (section 5, no layout override) -------------------------------------
export HASEN_LADDER=-0.245,-0.20,-0.10
export INTEGRATOR=ForceGradient
export HASEN_TAIL_LEVEL=outer
export GAUGE_INNER_MULT=2
export TRAJL=0.35355339059327379
export MDSTEPS=4
export N_TRAJ=$G_NTRAJ

# ---- 6. Seed and tolerances (section 6) -----------------------------------------------------------
export HMC_SEED_OFFSET=$G_SEED
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=1e-9

# ---- 7. Threads and Grid flags (section 7; no MPICH_* on lq) ---------------------------------------
export OMP_NUM_THREADS=8
GRID_ARGS=(--grid "$LATT" --mpi "$G_MPI" --accelerator-threads 8 --shm 2048 --shm-mpi 0 --comms-overlap)
read -r -a GRID_EXTRA_WORDS <<< "${GRID_EXTRA_ARGS:-}"
GRID_ARGS+=("${GRID_EXTRA_WORDS[@]}")

# ---- 8. Run directory (refuse to overwrite) --------------------------------------------------------
DATE_TAG=$(date +%Y_%-m_%-d)
RUN_DIR=$ROOT/runs/${DATE_TAG}_${RUN}
[ -e "$RUN_DIR" ] && die "run directory already exists, refusing to overwrite: $RUN_DIR"
mkdir "$RUN_DIR" || die "cannot create $RUN_DIR"
LOG=$RUN_DIR/hmc.log

# ---- 9. Binding: local rank L -> GPU L and that GPU's NUMA domain (sysfs) ---------------------------
# CUDA_DEVICE_ORDER=PCI_BUS_ID makes the CUDA index equal the nvidia-smi index used here.
IFS=, read -ra GPUS <<< "${CUDA_VISIBLE_DEVICES:-$(nvidia-smi --query-gpu=index --format=csv,noheader | paste -sd,)}"
[ "${#GPUS[@]}" -eq "$NTASKS" ] || die "one rank per GPU: $NTASKS ranks but ${#GPUS[@]} GPUs ('${CUDA_VISIBLE_DEVICES:-}')"
NUMAS=() BUSES=()
for g in "${GPUS[@]}"; do
  bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i "$g" | tr 'A-F' 'a-f')
  BUSES+=("$bus")
  NUMAS+=("$(cat "/sys/bus/pci/devices/${bus#0000}/numa_node")")
done
SELECT_GPU=$RUN_DIR/select_gpu
printf '%s\n' \
  '#!/bin/bash' \
  '# srun local rank -> GPU + the NUMA domain of that GPU (written by smoke16_puregrid_lq.sh)' \
  "RANK_GPU=(${GPUS[*]})" \
  "RANK_NUMA=(${NUMAS[*]})" \
  'L=${SLURM_LOCALID:?select_gpu: not started by srun}' \
  'export CUDA_DEVICE_ORDER=PCI_BUS_ID' \
  'export CUDA_VISIBLE_DEVICES=${RANK_GPU[$L]}' \
  'exec numactl -m "${RANK_NUMA[$L]}" -N "${RANK_NUMA[$L]}" "$@"' > "$SELECT_GPU"
chmod +x "$SELECT_GPU"
# srun does not inherit the job's --cpus-per-task (Slurm >= 22.05), so it is passed again.
SRUN=(srun --mpi=pmix --nodes=1 --ntasks="$NTASKS" --cpus-per-task="$CPT" --cpu-bind=none --chdir="$RUN_DIR")
PROBE='echo "gpu=$CUDA_VISIBLE_DEVICES bus=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader -i $CUDA_VISIBLE_DEVICES) $(numactl --show | grep -E "^(nodebind|membind)" | tr "\n" " ")"'
# Gate: every rank reports its GPU and NUMA binding; a failure stops here.
if ! timeout -k 10s 3m "${SRUN[@]}" --label "$SELECT_GPU" bash -c "$PROBE" > "$RUN_DIR/numa_binding.raw" 2>&1; then
  cat "$RUN_DIR/numa_binding.raw" >&2
  die "binding probe failed: srun could not start every rank. Nothing was run (rundir $RUN_DIR)."
fi
sed -n -E 's/^ *([0-9]+): /\1: /p' "$RUN_DIR/numa_binding.raw" | sort -n > "$RUN_DIR/numa_binding.txt"
[ "$(wc -l < "$RUN_DIR/numa_binding.txt")" -eq "$NTASKS" ] || die "binding probe returned $(wc -l < "$RUN_DIR/numa_binding.txt") of $NTASKS ranks (see $RUN_DIR/numa_binding.raw)"

# ---- 10. Provenance: ENV line = line 1 of the log (the fork's SMOKE16_PUREGRID format) -------------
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
  printf '%q ' timeout -k 60s "${G_MIN}m" "${SRUN[@]}" "$SELECT_GPU" "$BIN" "${GRID_ARGS[@]}"
  printf '\n'
  printf 'LAUNCH host=%s target=gpu launcher=srun mpi_stack=gompi libmpi=%s ompi="%s" modules="%s" cpus_per_task=%s gpus=%s buses=%s gpu_numa=%s gpu="%s" mca="%s" ucx="%s"\n' \
    "$(hostname)" "$LIBMPI" "$(mpirun --version 2>&1 | head -1)" "$(set +u; module -t list 2>&1 | tr '\n' ' ')" "$CPT" \
    "$(IFS=,; echo "${GPUS[*]}")" "$(IFS=,; echo "${BUSES[*]}")" "$(IFS=,; echo "${NUMAS[*]}")" \
    "$(nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader -i "${GPUS[0]}")" \
    "$(compgen -e | grep '^OMPI_MCA_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)" \
    "$(compgen -e | grep '^UCX_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)"
} >> "$LOG"

# ---- 11. Launch -------------------------------------------------------------------------------------
echo "running $(basename "$BIN") N_TRAJ=$N_TRAJ MPI=$G_MPI -> $LOG"
timeout -k 60s "${G_MIN}m" "${SRUN[@]}" "$SELECT_GPU" "$BIN" "${GRID_ARGS[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 12. Summary (smoke16_puregrid.sh section 13) ---------------------------------------------------
echo "==== $RUN: exit=$rc  log: $LOG"
grep -a -E '^(ENV|NUMA|LAUNCH) ' "$LOG"
grep -a -E 'communicator of size|Current Grid git commit hash|Initial plaquette|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|Integrator: ' "$LOG" | grep -a -v -E '^(ENV|CMD|LAUNCH) '
grep -a -E '\[0\]\[[0-9]+\] Force average' "$LOG" | head -6
grep -a -E 'Total H before trajectory|Total H after trajectory|exp\(-dH\)|Metropolis_test|Total time for trajectory|Plaquette: \[|FORCES traj=' "$LOG"
echo "log: $LOG"
exit "$rc"
