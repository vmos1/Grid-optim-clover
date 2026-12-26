#!/bin/bash
# =============================================================================
# traj48_puregrid_cpu.sh -- full HMC trajectories of the compact-Schur driver at 48^3x96 on
# Perlmutter CPU nodes (2 x 64-core EPYC 7763), run INSIDE a Slurm job (never submits). Default
# layout: 6 nodes x 8 ranks x 16 cores, one rank per NUMA domain, --mpi 3.2.2.4 (48 ranks, local
# 16.24.24.24), one srun step over all nodes.
#
# The AVX2 twin of ../lq/traj48_puregrid_lq3.sh and so of ../perlmutter/traj48_puregrid.sh:
# physics, ladder, integrator, tolerances, strange bounds check, default solver routes, speed-up
# switches, ENV line and summary are those launchers', value for value. Only the machine layer
# differs: machines/perlmutter_cpu.sh, srun --cpu-bind=cores with two hardware threads per core,
# the AVX2 SIMD layout in the multigrid geometry check, and checkpoints on $PSCRATCH.
# The CPU multigrid blocks (GRID_MG_BLOCK=4.6.6.4 GRID_MG_BLOCK2=2.2.2.3
# GRID_MG_SUBSPACE_MAXITER=20) and the kernel flag are NOT defaults here: the job script
# traj48_fork_cpu_job.sh passes them, so this launcher alone runs exactly the GPU routes.
# A gauge + RNG checkpoint is written after every trajectory; RESUME_FROM continues the chain of an
# earlier run with the same physics line.
#
# Usage (inside a job; one line; job script traj48_fork_cpu_job.sh):
#   BIN=<binary> RUN=<name> [N_TRAJ=n] [HMC_SEED_OFFSET=k] [RESUME_FROM=<run dir>] bash traj48_puregrid_cpu.sh
# Options (everything else is fixed):
#   N_TRAJ           default 1
#   HMC_SEED_OFFSET  default 0; fresh start only, a resume restores the RNGs
#   RESUME_FROM      run dir of an earlier 48^3 trajectory run with the same physics: continue its
#                    chain from its last complete checkpoint
#   MPI_GEOM         default 3.2.2.4; the product must equal the job's ranks. With the multigrid
#                    on, its levels must fit the decomposition (checked below)
#   TIMEOUT_MIN      default 210
#   CHECKPOINT_ROOT  default $PSCRATCH/grid_pure_hmc/ckpt; an absolute path
#   DIAG_RAT_LO, DIAG_RAT_HI, DIAG_RAT_DEGREE  the strange approximation's interval and action
#                    degree, defaults 7e-4, 32, 15
#   RAT_DEGREE_MD    degree of the strange force's approximation, default 12. A chain made with
#                    the earlier setting ([7e-4, 35], degree 20 for all) resumes with
#                    DIAG_RAT_HI=35.0 DIAG_RAT_DEGREE=20 RAT_DEGREE_MD=20
#   GRID_EXTRA_ARGS  appended verbatim to the Grid flags (e.g. --dslash-unroll), recorded in GRID_FLAGS
#   MG_SWITCHES      on (default) or off: the multigrid's faster settings (section 7). off = the
#                    driver's own defaults. One set by the caller keeps its value.
#   HASEN_GRID_*, GRID_MG_*  pass through (recorded in the ENV line)
#   WS               workspace root (data/, runs/), default the folder that holds the main clone
#
# Output: runs/<YYYY_M_D>_<RUN>/ with hmc.log, numa_binding.txt, CKPT_LOCATION.txt and the link
# ckpt -> $CHECKPOINT_ROOT/<YYYY_M_D>_<RUN> (7.2 GB per trajectory). Line 1 of hmc.log is the ENV
# line in the TRAJ48_PUREGRID format (same keys, same order as ../perlmutter; the GPU keys read
# "na"), then GRID_HASH, BIN_PATH, NUMA, CMD and one LAUNCH line with this machine's facts.
# Refuses to overwrite.
# =============================================================================
set -o pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
# The workspace (data/, runs/) is the folder that holds the main clone. This repository may be a git
# worktree elsewhere, so it is found through the clone's shared .git directory, not as REPO/.. .
ROOT=${WS:-$(dirname "$(dirname "$(git -C "$REPO" rev-parse --path-format=absolute --git-common-dir)")")}
SELF=$(readlink -f "${BASH_SOURCE[0]:-$0}")

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
USAGE="usage: BIN=<binary> RUN=<name> [N_TRAJ=n] [RESUME_FROM=<run dir>] bash $0 (inside a Slurm job)"

# Trajectory numbers whose checkpoint is complete in a log of this driver (both "Written" lines).
complete_ckpts() {
  awk '/Written BINARY RNG / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_rng\.[0-9]+$/) { sub(/.*ckpoint_rng\./, "", f); r[f] = 1 } }
       /Written ILDG Configuration on / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_lat\.[0-9]+$/) { sub(/.*ckpoint_lat\./, "", f); l[f] = 1 } }
       END { for (n in l) if (n in r) print n }' "$1" | sort -n
}

# Per-trajectory table: wall_s = MD only (H before ->
# H after, the primary timing), cycle_s = Grid's "Total time for trajectory".
traj_table() {
  awk -v lo="$2" -v hi="$3" '
    function after(key,   i) { for (i = 1; i < NF; i++) if ($i == key) return $(i + 1); return "" }
    /-- # Trajectory = /              { n = $NF + 1; if (!(n in seen)) { seen[n] = 1; ord[++cnt] = n } }
    /Total H before trajectory = /    { hb[n] = $NF; tb[n] = $5 }
    /Total H after trajectory /       { ha[n] = after("="); dh[n] = $NF; ta[n] = $5 }
    /exp\(-dH\) = /                   { ex[n] = after("=") }
    /Metropolis_test -- ACCEPTED/     { ac[n] = "ACC" }
    /Metropolis_test -- REJECTED/     { ac[n] = "REJ" }
    /Total time for trajectory \(s\): / { cy[n] = $NF }
    /Plaquette: \[ /                  { k = after("["); if (!(k in pu)) pu[k] = $NF; else if (!(k in ps)) ps[k] = $NF }
    END {
      printf "%-6s %-3s %-20s %-20s %-20s %-10s %-8s %-8s %-18s %-18s\n", "traj", "M", "H_before", "H_after", "dH", "exp(-dH)", "wall_s", "cycle_s", "plaq_thin", "plaq_smeared"
      na = 0; nd = 0
      for (j = 1; j <= cnt; j++) {
        n = ord[j]; if (n + 0 < lo + 0 || n + 0 > hi + 0) continue
        w = ((n in tb) && (n in ta)) ? sprintf("%.1f", ta[n] - tb[n]) : "-"
        printf "%-6s %-3s %-20s %-20s %-20s %-10s %-8s %-8s %-18s %-18s\n", n, (n in ac) ? ac[n] : "-", (n in hb) ? hb[n] : "-", (n in ha) ? ha[n] : "-", (n in dh) ? dh[n] : "-", (n in ex) ? ex[n] : "-", w, (n in cy) ? cy[n] : "-", (n in pu) ? pu[n] : "-", (n in ps) ? ps[n] : "-"
        if (n in ac) { nd++; if (ac[n] == "ACC") na++ }
      }
      printf "Metropolis: %d accepted of %d decided\n", na, nd
    }' "$1"
}

# ---- 1. Inputs -------------------------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "not inside a Slurm job (SLURM_JOB_ID unset). $USAGE"
[ -n "${BIN:-}" ] || die "BIN is not set. $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set. $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
{ [ -d "$ROOT/data" ] && [ -d "$ROOT/runs" ]; } || die "workspace root $ROOT has no data/ or runs/ (set WS)"
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
DATE_TAG=$(date +%Y_%-m_%-d)
G_NTRAJ=${N_TRAJ:-1}
SEED_REQ=${HMC_SEED_OFFSET:-}
RESUME_FROM=${RESUME_FROM:-}
G_MPI=${MPI_GEOM:-3.2.2.4}
TIMEOUT_MIN=${TIMEOUT_MIN:-210}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-${PSCRATCH:+$PSCRATCH/grid_pure_hmc/ckpt}}
[[ "$CHECKPOINT_ROOT" = /* ]] || die "CHECKPOINT_ROOT must be an absolute path (PSCRATCH unset?), got '$CHECKPOINT_ROOT'"
case " ${GRID_EXTRA_ARGS:-} " in
  *" --dslash-asm "*) die "--dslash-asm needs AVX-512; this machine has AVX2: use --dslash-unroll or no kernel flag" ;;
esac
MG_SWITCHES=${MG_SWITCHES:-on}
[[ "$MG_SWITCHES" =~ ^(on|off)$ ]] || die "MG_SWITCHES must be on or off, got '$MG_SWITCHES'"
RAT_MD_REQ=${RAT_DEGREE_MD:-}        # read before section 3 clears it
[ -z "$RAT_MD_REQ" ] || [[ "$RAT_MD_REQ" =~ ^[1-9][0-9]*$ ]] || die "RAT_DEGREE_MD must be a positive integer, got '$RAT_MD_REQ'"
[[ "$G_NTRAJ" =~ ^[1-9][0-9]*$ ]] || die "N_TRAJ must be a positive integer, got '$G_NTRAJ'"
[ -z "$SEED_REQ" ] || [[ "$SEED_REQ" =~ ^[0-9]+$ ]] || die "HMC_SEED_OFFSET must be a non-negative integer, got '$SEED_REQ'"
[[ "$G_MPI" =~ ^[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*$ ]] || die "MPI_GEOM must look like 3.2.2.4, got '$G_MPI'"
[[ "$TIMEOUT_MIN" =~ ^[1-9][0-9]*$ ]] || die "TIMEOUT_MIN must be a positive integer (minutes), got '$TIMEOUT_MIN'"
# Ranks = the job's tasks; the decomposition must use all of them.
NODES=${SLURM_JOB_NUM_NODES:?SLURM_JOB_NUM_NODES unset}
NTASKS=${SLURM_NTASKS:?SLURM_NTASKS unset (give the job --ntasks-per-node)}
PER_NODE=$(( NTASKS / NODES ))
[ $(( PER_NODE * NODES )) -eq "$NTASKS" ] || die "$NTASKS tasks do not split evenly over $NODES nodes"
IFS=. read -r M1 M2 M3 M4 <<< "$G_MPI"
[ $(( M1 * M2 * M3 * M4 )) -eq "$NTASKS" ] || die "MPI_GEOM=$G_MPI needs $(( M1 * M2 * M3 * M4 )) ranks, the job has $NTASKS"
# Slurm counts hardware threads here, two per core; Grid runs one OpenMP thread per core.
HWT=${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK unset (give the job --cpus-per-task)}
{ [[ "$HWT" =~ ^[1-9][0-9]*$ ]] && [ $(( HWT % 2 )) -eq 0 ]; } || die "SLURM_CPUS_PER_TASK must be even (2 x cores per rank), got '$HWT'"
CPT=$(( HWT / 2 ))

# ---- 2. Environment, loader and release checks -------------------------------------------------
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
PROV=$(dirname "$(dirname "$BIN")")/PROVENANCE.txt
if [ -f "$PROV" ]; then
  WANT=$(grep -m1 '^exe:' "$PROV" | grep -o 'sha256=[0-9a-f]*' | cut -d= -f2)
  [ "$WANT" = "$BIN_SHA256" ] || die "sha256 of $BIN is $BIN_SHA256, its release record $PROV says '${WANT}'"
fi
command -v numactl >/dev/null 2>&1 || die "numactl not found on $(hostname)"

# ---- 3. Clear every knob this run does not set -------------------------------------------------
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|STRANGE_EVEN$|NO_METROP$|IMPORT_CFG$|N_TRAJ$|HMC_SEED_OFFSET$|RAT_DEGREE_MD$|TUNE_CG_TOL_STRANGE_MD$|RAT_BOUNDS_CHECK_)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')

# ---- 4. Physics (../perlmutter/traj48_puregrid.sh, value for value) ------------------------------
export LATT=48.48.48.96
START_CFG=$ROOT/data/cl21_48_96_b6p3_m0p2416_m0p2050-djm-3_cfg_2000.lime   # ILDG, 6.1 GB
START_TRAJ=2000
export BETA=6.3
export U0=0.84570646270714           # the driver's own default 1.0 is tree level, wrong here
export CSW=1.20536588031793
export MASS_LIGHT=-0.2416            # must equal HASEN_LADDER[0]
export MASS_STRANGE=-0.2050
export STOUT_RHO=0.125 STOUT_NSMEAR=1
# The ensemble's own strange rational approximation: interval [7e-4, 32],
# degree 15 for the action and the heatbath, degree 12 for the force. DIAG_RAT_*, RAT_DEGREE_MD:
# header.
export RAT_LO=${DIAG_RAT_LO:-7e-4} RAT_HI=${DIAG_RAT_HI:-32} RAT_DEGREE=${DIAG_RAT_DEGREE:-15}
export RAT_DEGREE_MD=${RAT_MD_REQ:-12}
export RAT_BOUNDS_CHECK_FREQ=10 RAT_BOUNDS_CHECK_TOL=1e-6 RAT_BOUNDS_CHECK_ABORT=1
RAT_BC_TAG=$RAT_BOUNDS_CHECK_FREQ/$RAT_BOUNDS_CHECK_TOL/$RAT_BOUNDS_CHECK_ABORT
grep -q -a -F RAT_BOUNDS_CHECK_FREQ "$BIN" || die "$BIN predates the strange bounds check"

# ---- 5. Ladder and integrator -------------------------------------------------------------------
# LADDER_PROFILE=baseG (default): the production baseline. LADDER_PROFILE=custom: the
# CUSTOM_LEVEL_* family of ../perlmutter/traj48_puregrid.sh only (CUSTOM_LADDER, CUSTOM_MDSTEPS,
# CUSTOM_LEVEL_LIGHT/STRANGE/TAIL/GAUGE, optional CUSTOM_LEVEL_MULT_1/2/3), e.g. W170L12:
#   CUSTOM_LADDER=-0.2416,-0.2400,-0.2320,-0.1700,0.1000 CUSTOM_MDSTEPS=12 CUSTOM_LEVEL_LIGHT=0
#   CUSTOM_LEVEL_STRANGE=0 CUSTOM_LEVEL_TAIL=1 CUSTOM_LEVEL_GAUGE=2 CUSTOM_LEVEL_MULT_1=1
#   CUSTOM_LEVEL_MULT_2=1
# The legacy custom knobs (CUSTOM_TAIL_LEVEL, CUSTOM_STRANGE_*) are not ported. baseG's PHYS
# fingerprint is unchanged, so baseG chains stay resumable.
LADDER_PROFILE=${LADDER_PROFILE:-baseG}
export INTEGRATOR=ForceGradient
export TRAJL=1.0
case "$LADDER_PROFILE" in
  baseG)
    [ -z "${CUSTOM_LADDER:-}${CUSTOM_MDSTEPS:-}${CUSTOM_LEVEL_LIGHT:-}${CUSTOM_LEVEL_STRANGE:-}${CUSTOM_LEVEL_TAIL:-}${CUSTOM_LEVEL_GAUGE:-}" ] || die "CUSTOM_* needs LADDER_PROFILE=custom"
    export HASEN_LADDER=-0.2416,-0.2400,-0.2320,-0.2180,-0.1870
    export HASEN_TAIL_LEVEL=inner
    export MDSTEPS=12
    export GAUGE_INNER_MULT=2
    LEVEL_MULT_TAG=none
    LEVEL_PHYS=
    ;;
  custom)
    [ -z "${CUSTOM_TAIL_LEVEL:-}${CUSTOM_STRANGE_LEVEL:-}${CUSTOM_STRANGE_INNER_MULT:-}${CUSTOM_STRANGE_RUNGS:-}" ] || die "only the CUSTOM_LEVEL_* family is ported, not CUSTOM_TAIL_LEVEL / CUSTOM_STRANGE_*"
    [ -n "${CUSTOM_LADDER:-}" ] || die "LADDER_PROFILE=custom needs CUSTOM_LADDER (masses light->heavy, the last is the tail)"
    [[ "${CUSTOM_MDSTEPS:-}" =~ ^[1-9][0-9]*$ ]] || die "LADDER_PROFILE=custom needs CUSTOM_MDSTEPS (positive integer), got '${CUSTOM_MDSTEPS:-}'"
    grep -q -a -F HASEN_LEVEL_LIGHT "$BIN" || die "$BIN does not contain HASEN_LEVEL_LIGHT: it would silently ignore CUSTOM_LEVEL_*"
    export HASEN_LADDER=$CUSTOM_LADDER MDSTEPS=$CUSTOM_MDSTEPS
    for g in LIGHT STRANGE TAIL GAUGE; do
      v=CUSTOM_LEVEL_$g
      [[ "${!v:-}" =~ ^[0-3]$ ]] || die "$v must be 0..3 (all four of CUSTOM_LEVEL_LIGHT/STRANGE/TAIL/GAUGE are required), got '${!v:-}'"
      export "HASEN_LEVEL_$g=${!v}"
    done
    for l in 1 2 3; do
      v=CUSTOM_LEVEL_MULT_$l
      [ -z "${!v:-}" ] || [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, got '${!v}'"
      [ -z "${!v:-}" ] || export "HASEN_LEVEL_MULT_$l=${!v}"
    done
    unset HASEN_TAIL_LEVEL GAUGE_INNER_MULT
    LEVEL_MULT_TAG=${HASEN_LEVEL_MULT_1:-1},${HASEN_LEVEL_MULT_2:-1},${HASEN_LEVEL_MULT_3:-1}
    LEVEL_PHYS=:LVL=$HASEN_LEVEL_LIGHT/$HASEN_LEVEL_STRANGE/$HASEN_LEVEL_TAIL/$HASEN_LEVEL_GAUGE/$LEVEL_MULT_TAG
    ;;
  *) die "LADDER_PROFILE must be baseG or custom, got $LADDER_PROFILE" ;;
esac

# ---- 6. Trajectories and tolerances -------------------------------------------------------------
export N_TRAJ=$G_NTRAJ
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=1e-9

# ---- 7. Rung solver routes and production speed-ups --------------------------------------------
# Routes default as on the GPU nodes; a caller may set one EMPTY to switch it off. Every non-empty
# route must be named in $BIN (an older binary would silently run CG).
if [ -z "${HASEN_GRID_MG_RUNGS+x}" ]; then HASEN_GRID_MG_RUNGS=0,1,2; fi
if [ -z "${HASEN_GRID_MG_HEATBATH_RUNGS+x}" ]; then HASEN_GRID_MG_HEATBATH_RUNGS=0,1; fi
if [ -z "${HASEN_GRID_MIXED_CG_RUNGS+x}" ]; then HASEN_GRID_MIXED_CG_RUNGS=3; fi
if [ -z "${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS+x}" ]; then HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=2,3; fi
for v in HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS HASEN_GRID_MIXED_CG_HEATBATH_RUNGS; do
  if [ -n "${!v}" ]; then
    [[ "${!v}" =~ ^[0-3](,[0-3])*$ ]] || die "$v must list ratio rungs 0..3 of the baseline ladder, got '${!v}'"
    grep -q -a -F "$v" "$BIN" || die "$BIN has no $v support"
    export "$v"
  else
    unset "$v"
  fi
done
# The seven validated speed-ups, ON unless the caller sets VAR=0; each has a CPU code path.
for v in HASEN_GRID_FUSED_CLOVER_FORCE HASEN_GRID_DEVICE_CB HASEN_GRID_BATCH_SMEAR HASEN_GRID_IMPORT_SKIP HASEN_GRID_SHARE_FIELDSTRENGTH HASEN_GRID_GPU_CLOVER_INV HASEN_GRID_CLOVER_STENCIL; do
  if [ -z "${!v:-}" ]; then
    grep -q -a -F "$v" "$BIN" || die "$BIN predates $v"
    export "$v=1"
  fi
done
# The later ones: ON when the binary has the name and the caller did not set it.
# SHARE_OP_FIELDS and FUSED_OUTER change rounding only;
# RELIABLE_CG agrees to solver tolerance.
# STRANGE_SINGLE_SHIFTS: the strange force's multishift with single-precision shift fields
# (ConjugateGradientMultiShiftSingleShifts); agrees to solver tolerance.
for v in HASEN_GRID_SHARE_OP_FIELDS HASEN_GRID_RELIABLE_CG HASEN_GRID_FUSED_OUTER HASEN_GRID_STRANGE_SINGLE_SHIFTS; do
  if [ -z "${!v:-}" ] && grep -q -a -F "$v" "$BIN"; then
    export "$v=1"
  fi
done
# The multigrid's faster settings (MG_SWITCHES=on), those of ../perlmutter/traj48_puregrid.sh with
# its rules for the rung lists: the even-odd coarsest level on the rungs within 0.005 of the
# hierarchy's mass, in place of the dense level; the stronger fine smoother on the rungs above it by
# at most 0.025. They change the path of a multigrid solve, never its tolerance.
# GRID_INNER_PRODUCT_LANES is left out: it selects a GPU kernel and does nothing here.
mg_rungs_near() {  # rungs of HASEN_GRID_MG_RUNGS whose mass is above the lowest one's by <= $1; $2 = 1 with that one
  awk -v ladder="$HASEN_LADDER" -v rungs="$HASEN_GRID_MG_RUNGS" -v width="$1" -v self="$2" 'BEGIN {
    split(ladder, m, ","); n = split(rungs, r, ","); lo = r[1]
    for (i = 2; i <= n; i++) if (r[i] < lo) lo = r[i]
    for (i = 1; i <= n; i++) { d = m[r[i] + 1] - m[lo + 1]
      if (r[i] == lo ? self : (d <= width + 1e-9)) out = out (out == "" ? "" : ",") r[i] }
    print out }'
}
MG_ON=none
if [ -n "${HASEN_GRID_MG_RUNGS:-}" ]; then
  MG_ON=$MG_SWITCHES
  if [ "$MG_ON" = on ] && ! grep -q -a -F HASEN_GRID_MG_SMOOTHER_FULL_GROWTH "$BIN"; then
    warn "$BIN predates the multigrid's faster settings: running without them"
    MG_ON=no-binary
  fi
fi
if [ "$MG_ON" = on ]; then
  for kv in GRID_MG_GCR_REDUCE=fused GRID_MG_COARSE_EO=1 GRID_MG_COARSE2_CA=1 GRID_MG_COARSE_HALF=1 \
            GRID_MG_HALF_BASIS=1 GRID_MG_OUTER_FP32=1 HASEN_GRID_REUSE_SOLUTION=1 \
            HASEN_GRID_MG_COARSE2_EO_RUNGS="$(mg_rungs_near 0.005 1)" \
            HASEN_GRID_MG_SMOOTHER_FULL_RUNGS="$(mg_rungs_near 0.025 0)" \
            HASEN_GRID_MG_DENSE_RUNGS= HASEN_GRID_MG_DENSE_HEATBATH_RUNGS=; do
    v=${kv%%=*}
    [ -n "${!v+x}" ] || export "$kv"      # the caller's value stands, an empty one included
  done
fi
HASEN_GRID_EXTRA=
while read -r v; do
  [ -n "$v" ] || continue
  HASEN_GRID_EXTRA="$HASEN_GRID_EXTRA$v=${!v} "
  [ "${!v}" = 0 ] || grep -q -a -F "$v" "$BIN" || die "$v is set but $BIN does not contain that name"
done < <(compgen -e | grep '^HASEN_GRID_' | grep -v -x -E 'HASEN_GRID_(MG_RUNGS|MG_HEATBATH_RUNGS|MIXED_CG_RUNGS|MIXED_CG_HEATBATH_RUNGS)')
GRID_MG_ENV=$(compgen -e | grep -E '^(GRID_MG_|HASEN_GRID_FUSED)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)

# ---- 8. MG geometry check ------------------------------------------------------------------------
# The multigrid's levels are the lattice / GRID_MG_BLOCK (driver default 4.4.4.4) and that /
# GRID_MG_BLOCK2 (default 2.3.3.3). On every level each rank's extent must be whole, divisible by
# the fp32 SIMD layout in z and t (1.1.2.2 for AVX2; AVX-512 and GPU builds have 1.2.2.2), and the
# red-black half of x must split evenly over the x ranks. A bad layout otherwise dies minutes into
# the run.
# With the CPU blocks 4.6.6.4 / 2.2.2.3 the levels are 12.8.8.24 and 6.4.4.8: 3.2.2.4 passes.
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

# ---- 9. Threads and Grid flags -------------------------------------------------------------------
read -r -a EXTRA <<< "${GRID_EXTRA_ARGS:-}"
export OMP_NUM_THREADS=$CPT OMP_PLACES=cores OMP_PROC_BIND=close
GRID_ARGS=(--grid "$LATT" --mpi "$G_MPI" --threads "$CPT" --shm 2048 "${EXTRA[@]}")

# ---- 10. Start: fresh from cfg_2000, or resume --------------------------------------------------
V=1
for x in ${LATT//./ }; do V=$(( V * x )); done
LAT_MIN=$(( V * 4 * 9 * 16 ))        # ILDG payload, IEEE64BIG
RNG_MIN=$(( 104 * (V + 1) ))         # RNG_SITMO state + the serial RNG
# The force degree appears (RATMD) only when it differs from the action degree, so a chain made
# with one degree for both keeps the fingerprint it was started with.
RATMD_PHYS=
[ "$RAT_DEGREE_MD" = "$RAT_DEGREE" ] || RATMD_PHYS=:RATMD=$RAT_DEGREE_MD
PHYS="$LATT:$HASEN_LADDER:$MASS_LIGHT:$MASS_STRANGE:$CSW:$BETA:$U0:$STOUT_RHO/$STOUT_NSMEAR:$RAT_LO/$RAT_HI/$RAT_DEGREE:$INTEGRATOR:$MDSTEPS:${GAUGE_INNER_MULT:-none}:$TRAJL:default/default/${HASEN_TAIL_LEVEL:-none}:$TUNE_CG_TOL_DERIV/$TUNE_CG_TOL_ACTION/$TUNE_CG_TOL_STRANGE$RATMD_PHYS$LEVEL_PHYS"
PREV= PREV_ENV= PREV_LAT= PREV_RNG= PREV_RNG_CSUM= PREV_PLAQ= RESUME_N=
prev_field() { printf '%s\n' "$PREV_ENV" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -1; }
if [ -z "$RESUME_FROM" ]; then
  MODE=fresh
  [ -f "$START_CFG" ] || die "starting configuration not found: $START_CFG"
  export IMPORT_CFG=$START_CFG CKPT_START_TRAJ=$START_TRAJ HMC_SEED_OFFSET=${SEED_REQ:-0}
  SEED_TAG=$HMC_SEED_OFFSET START_TAG=$(basename "$START_CFG") IMPORT_TAG=$(basename "$START_CFG")
  CHAIN=${DATE_TAG}_${RUN} SEGMENT=1
else
  MODE=resume
  PREV=$(readlink -f "$RESUME_FROM") || die "RESUME_FROM does not resolve: $RESUME_FROM"
  [ -f "$PREV/hmc.log" ] || die "no hmc.log in $PREV"
  PREV_ENV=$(head -1 "$PREV/hmc.log")
  case "$PREV_ENV" in "ENV TRAJ48_PUREGRID "*) ;; *) die "$PREV is not a 48^3 trajectory run (line 1 is not 'ENV TRAJ48_PUREGRID ...')" ;; esac
  [ "$(prev_field PHYS)" = "$PHYS" ] || die "physics of $PREV differs: theirs '$(prev_field PHYS)', ours '$PHYS'"
  [ -d "$PREV/ckpt" ] || die "no ckpt directory in $PREV"
  RESUME_N=$(complete_ckpts "$PREV/hmc.log" | tail -1)
  [ -n "$RESUME_N" ] || die "$PREV wrote no complete checkpoint"
  PREV_LAT=$PREV/ckpt/ckpoint_lat.$RESUME_N
  PREV_RNG=$PREV/ckpt/ckpoint_rng.$RESUME_N
  { [ -f "$PREV_LAT" ] && [ -f "$PREV_RNG" ]; } || die "checkpoint $RESUME_N of $PREV is logged but a file is missing"
  [ "$(stat -L -c %s "$PREV_LAT")" -ge "$LAT_MIN" ] || die "$PREV_LAT is truncated"
  [ "$(stat -L -c %s "$PREV_RNG")" -ge "$RNG_MIN" ] || die "$PREV_RNG is truncated"
  PREV_RNG_CSUM=$(grep -a -F 'Written BINARY RNG ' "$PREV/hmc.log" | grep -a -F "/ckpoint_rng.$RESUME_N checksum " | tail -1 | awk '{print $NF}')
  PREV_PLAQ=$(grep -a -F "Plaquette: [ $RESUME_N ] " "$PREV/hmc.log" | head -1 | awk '{print $NF}')
  [ "$(prev_field BIN_SHA256)" = "$BIN_SHA256" ] || warn "binary differs from the run being resumed"
  [ -z "$SEED_REQ" ] || warn "HMC_SEED_OFFSET is ignored on a resume: both RNGs come from ckpoint_rng.$RESUME_N"
  export CKPT_RESUME_TRAJ=$RESUME_N HMC_SEED_OFFSET=0
  SEED_TAG=restored START_TAG=ckpt:$RESUME_N IMPORT_TAG=none
  CHAIN=$(prev_field CHAIN)
  SEGMENT=$(( $(prev_field SEGMENT) + 1 ))
fi

# ---- 11. Run directory (runs/) and checkpoints ($PSCRATCH, linked as <rundir>/ckpt) --------------
RUN_DIR=$ROOT/runs/${DATE_TAG}_${RUN}
CKPT_PHYS=$CHECKPOINT_ROOT/${DATE_TAG}_${RUN}
[ -e "$RUN_DIR" ] && die "run directory already exists, refusing to overwrite: $RUN_DIR"
[ -e "$CKPT_PHYS" ] && die "checkpoint directory already exists, refusing to overwrite: $CKPT_PHYS"
case "$CKPT_PHYS" in
  /pscratch/*)   CKPT_FS=pscratch ;;
  /global/cfs/*) CKPT_FS=cfs ;;
  *)             CKPT_FS=other ;;
esac
mkdir "$RUN_DIR" || die "cannot create $RUN_DIR"
mkdir -p "$CHECKPOINT_ROOT" || die "cannot create $CHECKPOINT_ROOT"
mkdir "$CKPT_PHYS" || die "cannot create $CKPT_PHYS"
ln -s "$CKPT_PHYS" "$RUN_DIR/ckpt" || die "cannot link $RUN_DIR/ckpt -> $CKPT_PHYS"
printf 'Run directory: %s\n' "$RUN_DIR" > "$CKPT_PHYS/RUN_DIR.txt"
LOG=$RUN_DIR/hmc.log
# A resumed run reads its start through links in its own checkpoint directory, so nothing is ever
# written into another run's.
if [ "$MODE" = resume ]; then
  RESUME_LAT=$(readlink -f "$PREV_LAT")
  ln -s "$RESUME_LAT" "$CKPT_PHYS/ckpoint_lat.$RESUME_N" || die "cannot link the resume gauge file"
  ln -s "$(readlink -f "$PREV_RNG")" "$CKPT_PHYS/ckpoint_rng.$RESUME_N" || die "cannot link the resume RNG file"
else
  RESUME_LAT=none
fi
export CKPT_DIR=$CKPT_PHYS CKPT_INTERVAL=1
{
  printf 'Checkpoints of this run: %s (filesystem: %s)\n' "$CKPT_PHYS" "$CKPT_FS"
  printf 'After every trajectory: ckpoint_lat.<n> (ILDG IEEE64BIG, 6.1 GB) and ckpoint_rng.<n> (serial + parallel RNG, 1.1 GB).\n'
  printf 'A checkpoint is complete when hmc.log has both its "Written BINARY RNG" and "Written ILDG Configuration on" lines.\n'
  [ "$CKPT_FS" != pscratch ] || printf '$PSCRATCH is not backed up and purges idle files: copy any configuration that must be kept to CFS or HPSS.\n'
} > "$RUN_DIR/CKPT_LOCATION.txt"

# ---- 12. Binding and the srun step --------------------------------------------------------------
# srun binds each rank to CPT cores; memory is first-touch local.
# srun does not inherit the job's --cpus-per-task, so it is passed again.
SRUN=(srun --nodes="$NODES" --ntasks="$NTASKS" --ntasks-per-node="$PER_NODE" --cpus-per-task="$HWT" --cpu-bind=cores --chdir="$RUN_DIR")
PROBE='echo "host=$(hostname -s) cpus=$(taskset -cp $$ | cut -d: -f2 | tr -d " ") $(numactl --show 2>/dev/null | grep -E "^(nodebind|membind)" | tr "\n" " ")"'
# Gate: every rank reports its host, cores and NUMA binding; a failure stops here.
if ! timeout -k 10s 5m "${SRUN[@]}" --label bash -c "$PROBE" > "$RUN_DIR/numa_binding.raw" 2>&1; then
  cat "$RUN_DIR/numa_binding.raw" >&2
  die "binding probe failed: srun could not start every rank. Nothing was run (rundir $RUN_DIR)."
fi
sed -n -E 's/^ *([0-9]+): /\1: /p' "$RUN_DIR/numa_binding.raw" | sort -n > "$RUN_DIR/numa_binding.txt"
[ "$(wc -l < "$RUN_DIR/numa_binding.txt")" -eq "$NTASKS" ] || die "binding probe returned $(wc -l < "$RUN_DIR/numa_binding.txt") of $NTASKS ranks"
# No two ranks of a node may hold the same cores.
DUP=$(grep -o 'host=[^ ]* cpus=[^ ]*' "$RUN_DIR/numa_binding.txt" | sort | uniq -d | head -3)
[ -z "$DUP" ] || die "ranks share cores: $DUP (see $RUN_DIR/numa_binding.txt)"

# ---- 13. Provenance: ENV line in the TRAJ48_PUREGRID format, then the LAUNCH line ----------------
GRID_HASH_LINE=$(strings -a "$BIN" | grep -m1 -E '^[0-9a-f]{40}: ' || true)
GRID_SHA=${GRID_HASH_LINE:0:40}
GRID_SHA=${GRID_SHA:-unknown}
case "$GRID_HASH_LINE" in *uncommit*) GRID_DIRTY=yes ;; *) GRID_DIRTY=no ;; esac
ENV_KV=(
  "RUN=$RUN" "JOBID=$SLURM_JOB_ID" "MODE=$MODE" "CHAIN=$CHAIN" "SEGMENT=$SEGMENT"
  "START=$START_TAG" "N_TRAJ=$N_TRAJ" "SEED=$SEED_TAG" "METROP=on"
  "BIN=$(basename "$BIN")" "BIN_SHA256=$BIN_SHA256" "GRID_SHA=$GRID_SHA" "GRID_DIRTY=$GRID_DIRTY"
  "IMPORT_CFG=$IMPORT_TAG" "CKPT_START_TRAJ=${CKPT_START_TRAJ:-none}"
  "CKPT_RESUME_TRAJ=${CKPT_RESUME_TRAJ:-none}" "RESUME_FROM=${PREV:-none}" "RESUME_LAT=$RESUME_LAT"
  "RESUME_RNG_CSUM=${PREV_RNG_CSUM:-none}" "RESUME_PLAQ=${PREV_PLAQ:-none}"
  "CKPT_DIR=$CKPT_DIR" "CKPT_FS=$CKPT_FS" "CKPT_INTERVAL=$CKPT_INTERVAL" "SMEARED_CKPT=no"
  "LATT=$LATT" "MPI=$G_MPI" "NODES=$NODES" "NTASKS=$NTASKS"
  "LADDER=$HASEN_LADDER" "STRANGE_LEVEL=default" "STRANGE_INNER_MULT=default"
  "TAIL_LEVEL=${HASEN_TAIL_LEVEL:-none}" "STRANGE_RUNGS=none" "LADDER_PROFILE=$LADDER_PROFILE"
  "INTEGRATOR=$INTEGRATOR" "MDSTEPS=$MDSTEPS" "GAUGE_INNER_MULT=${GAUGE_INNER_MULT:-none}"
  "LEVEL_LIGHT=${HASEN_LEVEL_LIGHT:-none}" "LEVEL_STRANGE=${HASEN_LEVEL_STRANGE:-none}" "LEVEL_TAIL=${HASEN_LEVEL_TAIL:-none}" "LEVEL_GAUGE=${HASEN_LEVEL_GAUGE:-none}" "LEVEL_MULT=$LEVEL_MULT_TAG"
  "TRAJL=$TRAJL" "MASS_LIGHT=$MASS_LIGHT" "MASS_STRANGE=$MASS_STRANGE" "CSW=$CSW" "BETA=$BETA" "U0=$U0"
  "STOUT_RHO=$STOUT_RHO" "STOUT_NSMEAR=$STOUT_NSMEAR" "RAT=$RAT_LO/$RAT_HI/$RAT_DEGREE"
  "RAT_DEGREE_MD=$RAT_DEGREE_MD" "TOL_STRANGE_MD=$TUNE_CG_TOL_STRANGE" "RAT_BOUNDS_CHECK=$RAT_BC_TAG"
  "TOL_DRV=$TUNE_CG_TOL_DERIV" "TOL_ACT=$TUNE_CG_TOL_ACTION" "TOL_STRANGE=$TUNE_CG_TOL_STRANGE"
  "GRID_MG_RUNGS=${HASEN_GRID_MG_RUNGS:-none}" "GRID_MG_HEATBATH_RUNGS=${HASEN_GRID_MG_HEATBATH_RUNGS:-none}"
  "GRID_MIXED_CG_RUNGS=${HASEN_GRID_MIXED_CG_RUNGS:-none}" "GRID_MIXED_CG_HEATBATH_RUNGS=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}"
  "MG_SWITCHES=$MG_ON" "MPICH_IPC=na" "MPICH_RDMA=na"
  "MPICH_NIC=na" "OMP=$OMP_NUM_THREADS" "DEVICE_MEM_MB=na"
  "VERBOSE_MEM=off" "GPU_MON_MS=na" "TIMEOUT_MIN=$TIMEOUT_MIN" "ALLOC_LEFT_MIN=unknown"
  "PHYS=$PHYS"
  "HASEN_GRID_EXTRA=\"$HASEN_GRID_EXTRA\"" "GRID_MG_ENV=\"$GRID_MG_ENV\"" "GRID_FLAGS=\"${GRID_ARGS[*]}\""
)
printf 'ENV TRAJ48_PUREGRID %s\n' "${ENV_KV[*]}" > "$LOG"
{
  printf 'GRID_HASH %s\n' "${GRID_HASH_LINE:-unknown}"
  printf 'BIN_PATH %s\n' "$BIN"
  sed 's/^/NUMA /' "$RUN_DIR/numa_binding.txt"
  printf 'CMD '
  printf '%q ' timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}"
  printf '\n'
  printf 'LAUNCH host=%s target=perlmutter-cpu launcher=srun libmpi=%s cray_mpich=%s nodes=%s ranks_per_node=%s cores_per_task=%s nodelist=%s cxx="%s" cpu="%s" numa_nodes=%s omp="OMP_NUM_THREADS=%s OMP_PLACES=%s OMP_PROC_BIND=%s" mpi_env="%s"\n' \
    "$(hostname)" "$LIBMPI" "${CRAY_MPICH_VERSION:-?}" "$NODES" "$PER_NODE" "$CPT" "${SLURM_JOB_NODELIST:-?}" \
    "$(CC --version 2>&1 | head -1)" "$(lscpu | sed -n 's/^Model name: *//p' | head -1)" "$(lscpu | sed -n 's/^NUMA node(s): *//p')" \
    "$OMP_NUM_THREADS" "$OMP_PLACES" "$OMP_PROC_BIND" \
    "$(compgen -e | grep -E '^(MPICH_|FI_)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)"
} >> "$LOG"

# ---- 14. Launch -----------------------------------------------------------------------------------
echo "running $(basename "$BIN") $MODE start=$START_TAG N_TRAJ=$N_TRAJ on $NODES node(s) x $PER_NODE ranks x $CPT threads -> $LOG"
timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 15. Summary ----------------------------------------------------------------------------------
echo "==== $RUN: exit=$rc  log: $LOG"
[ "$rc" -eq 124 ] && echo "exit 124 = TIMEOUT_MIN ($TIMEOUT_MIN min) reached: the trajectory in flight is lost, completed ones are checkpointed"
grep -a -E '^(ENV|LAUNCH) ' "$LOG"
grep -a -E 'communicator of size|Current Grid git commit hash|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|HMC_SEED_OFFSET=|IMPORT_CFG=|\[Ckpt\]|Initial plaquette' "$LOG" | grep -a -v -E '^(ENV|CMD|LAUNCH) '
if [ "$MODE" = resume ]; then
  INIT_PLAQ=$(grep -a -F 'Initial plaquette = ' "$LOG" | head -1 | awk '{print $NF}')
  printf 'continuity: previous Plaquette:[ %s ] %s, this run initial plaquette %s\n' "$RESUME_N" "${PREV_PLAQ:-n/a}" "${INIT_PLAQ:-n/a}"
fi
echo "---- per trajectory (wall = MD only, PRIMARY; cycle = Grid Total time) ----"
traj_table "$LOG" 0 999999999
echo "---- FORCES traj= (per-monomial force averages over each trajectory) ----"
grep -a -E 'FORCES traj=' "$LOG"
echo "---- checkpoints written by this run ----"
complete_ckpts "$LOG" | while read -r n; do
  printf 'traj %s: ckpoint_lat %s B, ckpoint_rng %s B\n' "$n" "$(stat -L -c %s "$CKPT_DIR/ckpoint_lat.$n" 2>/dev/null || echo 0)" "$(stat -L -c %s "$CKPT_DIR/ckpoint_rng.$n" 2>/dev/null || echo 0)"
done
echo "---- failures (assert / OOM / abort) ----"
grep -a -i -E 'assert|abort|out of memory|oom[-_ ]?kill|segmentation fault|bus error|floating point exception|FATAL|Grid : Error|srun: error' "$LOG" | head -60
echo "---- next segment ----"
echo "BIN=$BIN RUN=<next name> RESUME_FROM=$RUN_DIR bash $SELF   (inside a job of the same shape)"
exit "$rc"
