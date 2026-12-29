#!/bin/bash
# =============================================================================
# traj72_puregrid_lq3.sh -- HMC trajectories of the compact-Schur driver at 72^3x144 on lq3 (CPU),
# run INSIDE a Slurm job (never submits). The physical-pion-mass point of the cl21 action:
# beta 6.3, u0 0.84570646270714, c_sw 1.20536588031793, stout rho 0.125 x 1, light -0.2423,
# strange -0.2050. Default layout --mpi 3.2.2.4 (48 ranks; 4 nodes x 12 ranks x 5 cores gives a
# local volume of 24.36.36.36), srun --mpi=pmix --cpu-bind=cores in one step over all nodes.
#
# Built on traj48_puregrid_lq3.sh (same machine layer, checks, checkpoints, resume and summary),
# with two differences:
#   - the start is a generated field (GAUGE_START cold, tepid or hot) or a checkpoint of an earlier
#     run of THIS launcher (RESUME_FROM); there is no imported configuration;
#   - only the action is fixed. The algorithm (ladder, steps, rational, solver routes, Metropolis
#     warm-up) is the caller's, so it can change from one segment of a chain to the next while the
#     field thermalizes. A resume refuses a different action (PHYS) and reports a different
#     algorithm (ALGO).
# A gauge + RNG checkpoint (31 GB + 5.6 GB at this volume) is written after every trajectory.
#
# Usage (inside a job; one line):
#   BIN=<binary> RUN=<name> GAUGE_START=hot [options] bash traj72_puregrid_lq3.sh
#   BIN=<binary> RUN=<name> RESUME_FROM=<run dir> [options] bash traj72_puregrid_lq3.sh
# Options, read before the scrub:
#   N_TRAJ           trajectories WITH the Metropolis test, default 1. Or auto (resume only, with
#                    NO_METROP=0 and the algorithm of the run being resumed): as many as that
#                    run's trajectory times project to finish within TIMEOUT_MIN less 1 h, so the
#                    run ends on its own instead of losing a trajectory to the time limit (9b)
#   NO_METROP        trajectories WITHOUT the test, run first and in addition to N_TRAJ, default 0.
#                    Grid's NoMetropolisUntil: they are always accepted. At most 5 per chain:
#                    a fresh start may skip the test for up to 5, a resume from checkpoint n for
#                    up to 5 - n (trajectories count from 0 at the fresh start)
#   GAUGE_START      cold, tepid or hot: the start of a fresh chain (required without RESUME_FROM,
#                    refused with it)
#   HMC_SEED_OFFSET  default 0; fresh start only, a resume restores both RNGs
#   RESUME_FROM      run dir of an earlier traj72_puregrid_lq3.sh run with the same action: continue
#                    its chain from its last complete checkpoint
#   RESUME_TRAJ      with RESUME_FROM: continue from this complete checkpoint instead of the last;
#                    the earlier run's later trajectories are not part of the new chain
#   LADDER           Hasenbusch masses, light first, tail last, default
#                    -0.2423,-0.2385,-0.2320,-0.2180,-0.1870 (ratio rungs 0..3, tail -0.1870)
#   TAIL_LEVEL       where the tail integrates (the gauge stays at a quarter of the outer step):
#                    inner (default) = with the gauge, a quarter of the outer step (the Chroma
#                    placement of the 48^3 baseline); middle = a level of its own at half the
#                    outer step (the 48^3 W170L12 layout 12/12/24/48, through the driver's
#                    HASEN_LEVEL_* family); outer = with the ladder at the outer step
#   MDSTEPS          outer force-gradient steps per trajectory, default 16
#   TRAJL            trajectory length in MD time, default 1.0; the outer step is TRAJL / MDSTEPS,
#                    so scale MDSTEPS with TRAJL to keep the step size (and dH) unchanged
#   RAT_LO, RAT_HI, RAT_DEGREE   the strange rational, default 7e-4, 35.0, 20
#   RAT_BOUNDS_CHECK_FREQ   check the strange bounds every n-th refresh, default 10 (0 = off)
#   RAT_BOUNDS_CHECK_ABORT  1 = abort on a failure (default), 0 = WARNING line and continue
#   MPI_GEOM         default 3.2.2.4; the product must equal the job's ranks
#   TIMEOUT_MIN      default 210; the trajectory in flight at the limit is lost
#   GRID_EXTRA_ARGS  appended verbatim to the Grid flags (e.g. --dslash-asm)
#   FORCES_ONLY      1 = the driver's force-evaluation mode at the start field instead of
#                    trajectories (each level's heatbath and force, timed; no checkpoint), with
#                    FORCES_SAMPLES and FORCES_SKIP_* passed through and recorded (FORCES= in the
#                    ENV line). Unset or 0 = trajectories, and every FORCES_* variable is dropped
#   MG_SWITCHES      on (default) or off: the multigrid's faster settings when a rung is on the
#                    multigrid (section 6). off = the driver's own defaults. One set by the caller
#                    keeps its value. Not part of ALGO: the solves end on the same tolerance
#   HASEN_GRID_*, GRID_MG_*   routes, speed-ups and multigrid tunables, passed through and recorded.
#                    The four rung routes (HASEN_GRID_MG_RUNGS, HASEN_GRID_MG_HEATBATH_RUNGS,
#                    HASEN_GRID_MIXED_CG_RUNGS, HASEN_GRID_MIXED_CG_HEATBATH_RUNGS) default to none,
#                    i.e. CG on every rung. With the multigrid on, give GRID_MG_BLOCK and
#                    GRID_MG_BLOCK2 that fit 72^3x144 (e.g. 4.6.6.6 and 3.3.3.3 at 3.2.2.4; the
#                    geometry check below refuses the driver's defaults)
#   WS               workspace root (inputs/, runs/), default /lustre2/nplqcd/vayyar/grid_qcd
#
# Output: runs/<YYYY_M_D>_<RUN>/ with hmc.log, ckpt/ and numa_binding.txt; when that name is taken
# (another run of the same RUN started that day), the first free of _b, _c, ... _h is appended.
# Line 1 of hmc.log is the ENV line (TRAJ72_PUREGRID), then GRID_HASH, BIN_PATH, NUMA, CMD and
# LAUNCH. Never overwrites.
# =============================================================================
set -o pipefail

HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
ROOT=${WS:-/lustre2/nplqcd/vayyar/grid_qcd}
SELF=$(readlink -f "${BASH_SOURCE[0]:-$0}")
LQ3_MPI_DIR=/lustre2/nplqcd/install/openmpi-4.1.8-ucx-gcc15

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
USAGE="usage: BIN=<binary> RUN=<name> {GAUGE_START=cold|tepid|hot | RESUME_FROM=<run dir>} bash $0 (inside a Slurm job)"
NUM_RE='^-?[0-9]*\.?[0-9]+([eE][-+]?[0-9]+)?$'

# Trajectory numbers whose checkpoint is complete in a log of this driver (both "Written" lines).
complete_ckpts() {
  awk '/Written BINARY RNG / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_rng\.[0-9]+$/) { sub(/.*ckpoint_rng\./, "", f); r[f] = 1 } }
       /Written ILDG Configuration on / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_lat\.[0-9]+$/) { sub(/.*ckpoint_lat\./, "", f); l[f] = 1 } }
       END { for (n in l) if (n in r) print n }' "$1" | sort -n
}

# Per-trajectory table: wall_s = MD only (H before -> H after), cycle_s = Grid's "Total time for
# trajectory". M is ACC/REJ for a tested trajectory and "-" for one run without the test.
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

# ---- 1. Inputs (all read before the scrub in section 3) ------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "not inside a Slurm job (SLURM_JOB_ID unset). $USAGE"
[ -n "${BIN:-}" ] || die "BIN is not set. $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set. $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
[ -d "$ROOT/inputs" ] && [ -d "$ROOT/runs" ] || die "workspace root $ROOT has no inputs/ or runs/ (set WS)"
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
DATE_TAG=$(date +%Y_%-m_%-d)
G_NTRAJ=${N_TRAJ:-1}
G_NOMET=${NO_METROP:-0}
G_START=${GAUGE_START:-}
SEED_REQ=${HMC_SEED_OFFSET:-}
RESUME_FROM=${RESUME_FROM:-}
RESUME_TRAJ_REQ=${RESUME_TRAJ:-}
G_LADDER=${LADDER:--0.2423,-0.2385,-0.2320,-0.2180,-0.1870}
G_TAIL_LEVEL=${TAIL_LEVEL:-inner}
G_MDSTEPS=${MDSTEPS:-16}
G_TRAJL=${TRAJL:-1.0}
G_RAT_LO=${RAT_LO:-7e-4}
G_RAT_HI=${RAT_HI:-35.0}
G_RAT_DEG=${RAT_DEGREE:-20}
G_RBC_FREQ=${RAT_BOUNDS_CHECK_FREQ:-10}
G_RBC_ABORT=${RAT_BOUNDS_CHECK_ABORT:-1}
G_MPI=${MPI_GEOM:-3.2.2.4}
TIMEOUT_MIN=${TIMEOUT_MIN:-210}
MG_SWITCHES=${MG_SWITCHES:-on}
[[ "$MG_SWITCHES" =~ ^(on|off)$ ]] || die "MG_SWITCHES must be on or off, got '$MG_SWITCHES'"
FO_ENV=()
case ${FORCES_ONLY:-0} in
  0) ;;
  1) while read -r v; do FO_ENV+=("$v=${!v}"); done < <(compgen -e | grep '^FORCES_') ;;
  *) die "FORCES_ONLY must be 0 or 1, got '$FORCES_ONLY'" ;;
esac
[[ "$G_NTRAJ" =~ ^([1-9][0-9]*|auto)$ ]] || die "N_TRAJ must be a positive integer or auto, got '$G_NTRAJ'"
[[ "$G_NOMET" =~ ^[0-9]+$ ]] || die "NO_METROP must be a non-negative integer, got '$G_NOMET'"
[ -z "$SEED_REQ" ] || [[ "$SEED_REQ" =~ ^[0-9]+$ ]] || die "HMC_SEED_OFFSET must be a non-negative integer, got '$SEED_REQ'"
[ -z "$RESUME_TRAJ_REQ" ] || [[ "$RESUME_TRAJ_REQ" =~ ^[0-9]+$ ]] || die "RESUME_TRAJ must be a non-negative integer, got '$RESUME_TRAJ_REQ'"
if [ -z "$RESUME_FROM" ]; then
  [[ "$G_START" =~ ^(cold|tepid|hot)$ ]] || die "a fresh chain needs GAUGE_START=cold, tepid or hot, got '$G_START'. $USAGE"
  [ -z "$RESUME_TRAJ_REQ" ] || die "RESUME_TRAJ=$RESUME_TRAJ_REQ needs RESUME_FROM"
else
  [ -z "$G_START" ] || die "GAUGE_START=$G_START is for a fresh chain; unset it to resume from $RESUME_FROM"
fi
[[ "$G_LADDER" =~ ^-?[0-9]*\.?[0-9]+(,-?[0-9]*\.?[0-9]+)+$ ]] || die "LADDER must be a comma list of at least two masses, got '$G_LADDER'"
[[ "$G_TAIL_LEVEL" =~ ^(inner|middle|outer)$ ]] || die "TAIL_LEVEL must be inner, middle or outer, got '$G_TAIL_LEVEL'"
[[ "$G_MDSTEPS" =~ ^[1-9][0-9]*$ ]] || die "MDSTEPS must be a positive integer, got '$G_MDSTEPS'"
[[ "$G_TRAJL" =~ $NUM_RE ]] && awk -v t="$G_TRAJL" 'BEGIN { exit !(t + 0 > 0) }' || die "TRAJL must be a positive number, got '$G_TRAJL'"
[[ "$G_RAT_LO" =~ $NUM_RE && "$G_RAT_HI" =~ $NUM_RE ]] || die "RAT_LO and RAT_HI must be numbers, got '$G_RAT_LO' and '$G_RAT_HI'"
awk -v a="$G_RAT_LO" -v b="$G_RAT_HI" 'BEGIN { exit !(a + 0 > 0 && b + 0 > a + 0) }' || die "need 0 < RAT_LO < RAT_HI, got $G_RAT_LO and $G_RAT_HI"
[[ "$G_RAT_DEG" =~ ^[1-9][0-9]*$ ]] || die "RAT_DEGREE must be a positive integer, got '$G_RAT_DEG'"
[[ "$G_RBC_FREQ" =~ ^[0-9]+$ ]] || die "RAT_BOUNDS_CHECK_FREQ must be a non-negative integer, got '$G_RBC_FREQ'"
[[ "$G_RBC_ABORT" =~ ^[01]$ ]] || die "RAT_BOUNDS_CHECK_ABORT must be 0 or 1, got '$G_RBC_ABORT'"
[[ "$G_MPI" =~ ^[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*\.[1-9][0-9]*$ ]] || die "MPI_GEOM must look like 3.2.2.4, got '$G_MPI'"
[[ "$TIMEOUT_MIN" =~ ^[1-9][0-9]*$ ]] || die "TIMEOUT_MIN must be a positive integer (minutes), got '$TIMEOUT_MIN'"
# Ranks = the job's tasks; the decomposition must use all of them.
NODES=${SLURM_JOB_NUM_NODES:?SLURM_JOB_NUM_NODES unset}
NTASKS=${SLURM_NTASKS:?SLURM_NTASKS unset (give the job --ntasks-per-node)}
PER_NODE=$(( NTASKS / NODES ))
[ $(( PER_NODE * NODES )) -eq "$NTASKS" ] || die "$NTASKS tasks do not split evenly over $NODES nodes"
IFS=. read -r M1 M2 M3 M4 <<< "$G_MPI"
[ $(( M1 * M2 * M3 * M4 )) -eq "$NTASKS" ] || die "MPI_GEOM=$G_MPI needs $(( M1 * M2 * M3 * M4 )) ranks, the job has $NTASKS"
CPT=${SLURM_CPUS_PER_TASK:?SLURM_CPUS_PER_TASK unset (give the job --cpus-per-task)}
[[ "$CPT" =~ ^[1-9][0-9]*$ ]] || die "SLURM_CPUS_PER_TASK must be a positive integer, got '$CPT'"

# ---- 2. Environment, loader and release checks -------------------------------------------------
export LQ_TARGET=cpu WS=$ROOT
# shellcheck source=/dev/null
source "$REPO/machines/lq.sh" || die "sourcing $REPO/machines/lq.sh failed (LQ_TARGET=cpu needs an EL9 lq3 node)"
set -u
[ "${LQ_CPU_MPI_ROOT:-}" = "$LQ3_MPI_DIR" ] || die "machines/lq.sh set LQ_CPU_MPI_ROOT='${LQ_CPU_MPI_ROOT:-}', expected $LQ3_MPI_DIR"
LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
if printf '%s\n' "$LDD_OUT" | grep -q 'not found'; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "ldd reports unresolved libraries for $BIN on $(hostname)"
fi
LIBMPI=$(printf '%s\n' "$LDD_OUT" | grep -o -m1 '/[^ ]*libmpi\.so[^ ]*' || true)
[[ "$LIBMPI" == "$LQ3_MPI_DIR/"* ]] || die "$BIN loads libmpi from '$LIBMPI', not Grid-CPU's OpenMPI 4.1.8 ($LQ3_MPI_DIR)"
PROV=$(dirname "$(dirname "$BIN")")/PROVENANCE.txt
if [ -f "$PROV" ]; then
  WANT=$(grep -m1 '^exe:' "$PROV" | grep -o 'sha256=[0-9a-f]*' | cut -d= -f2)
  [ "$WANT" = "$BIN_SHA256" ] || die "sha256 of $BIN is $BIN_SHA256, its release record $PROV says '${WANT}'"
fi
for name in GAUGE_START RAT_BOUNDS_CHECK_FREQ; do
  grep -q -a -F "$name" "$BIN" || die "$BIN predates $name"
done
command -v numactl >/dev/null 2>&1 || die "numactl not found on $(hostname)"

# ---- 3. Clear every knob this run does not set --------------------------------------------------
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|STRANGE_EVEN$|NO_METROP$|IMPORT_CFG$|N_TRAJ$|HMC_SEED_OFFSET$|GAUGE_START$|RAT_DEGREE_MD$|TUNE_CG_TOL_STRANGE_MD$|RAT_BOUNDS_CHECK_)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')
# FORCES_ONLY=1 (section 1) puts its FORCES_* variables back.
[ ${#FO_ENV[@]} -eq 0 ] || export "${FO_ENV[@]}"
FO_TAG=none
[ ${#FO_ENV[@]} -eq 0 ] || FO_TAG=$(IFS=';'; printf '%s' "${FO_ENV[*]}")

# ---- 4. The action (fixed; a resume must match it) ------------------------------------------------
export LATT=72.72.72.144
export BETA=6.3
export U0=0.84570646270714           # the driver's own default 1.0 is tree level, wrong here
export CSW=1.20536588031793
export MASS_LIGHT=-0.2423            # must equal the first LADDER entry
export MASS_STRANGE=-0.2050
export STOUT_RHO=0.125 STOUT_NSMEAR=1
PHYS="$LATT:$MASS_LIGHT:$MASS_STRANGE:$CSW:$BETA:$U0:$STOUT_RHO/$STOUT_NSMEAR"

# ---- 5. The algorithm (the caller's; may change between segments) ---------------------------------
IFS=, read -r -a LAD <<< "$G_LADDER"
awk -v a="${LAD[0]}" -v b="$MASS_LIGHT" 'BEGIN { exit !(a + 0 == b + 0) }' || die "LADDER must start at the light mass $MASS_LIGHT, got ${LAD[0]}"
NRUNG=$(( ${#LAD[@]} - 1 ))          # ratio rungs 0..NRUNG-1; the last entry is the tail
export HASEN_LADDER=$G_LADDER
export INTEGRATOR=ForceGradient
# The level layout. The driver takes exactly one of two knob families (both set = exit 1): inner
# and outer are its legacy 2-level layouts (gauge level multiplier 2, so the gauge, and an inner
# tail, step at a quarter of the outer step); middle is its general family: light and strange on
# level 0, the tail alone on level 1 (half the outer step), the gauge on level 2 (a quarter), both
# multipliers 1. LAYOUT_TAIL and LAYOUT_GAUGE go into ALGO and the ENV line; for inner they are the
# strings this launcher always wrote ("inner", "2"), so ALGO and N_TRAJ=auto carry on unchanged.
case $G_TAIL_LEVEL in
  inner|outer)
    export HASEN_TAIL_LEVEL=$G_TAIL_LEVEL GAUGE_INNER_MULT=2
    LAYOUT_TAIL=$G_TAIL_LEVEL LAYOUT_GAUGE=2 ;;
  middle)
    grep -q -a -F HASEN_LEVEL_TAIL "$BIN" || die "$BIN has no HASEN_LEVEL_* support (TAIL_LEVEL=middle)"
    unset HASEN_TAIL_LEVEL GAUGE_INNER_MULT
    export HASEN_LEVEL_LIGHT=0 HASEN_LEVEL_STRANGE=0 HASEN_LEVEL_TAIL=1 HASEN_LEVEL_GAUGE=2
    export HASEN_LEVEL_MULT_1=1 HASEN_LEVEL_MULT_2=1
    LAYOUT_TAIL=middle LAYOUT_GAUGE=1,1 ;;
  *) die "TAIL_LEVEL '$G_TAIL_LEVEL' has no layout" ;;
esac
export TRAJL=$G_TRAJL
export MDSTEPS=$G_MDSTEPS
export RAT_LO=$G_RAT_LO RAT_HI=$G_RAT_HI RAT_DEGREE=$G_RAT_DEG
export RAT_BOUNDS_CHECK_FREQ=$G_RBC_FREQ RAT_BOUNDS_CHECK_TOL=1e-6 RAT_BOUNDS_CHECK_ABORT=$G_RBC_ABORT
RAT_BC_TAG=$RAT_BOUNDS_CHECK_FREQ/$RAT_BOUNDS_CHECK_TOL/$RAT_BOUNDS_CHECK_ABORT
export NO_METROP=$G_NOMET
METROP_TAG=on
[ "$G_NOMET" -eq 0 ] || METROP_TAG=off_first_$G_NOMET
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=1e-9

# ---- 6. Rung solver routes and production speed-ups ----------------------------------------------
# Routes default to none (CG on every rung). A non-empty route must list ratio rungs of this ladder
# and be named in $BIN (an older binary would silently run CG).
for v in HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS HASEN_GRID_MIXED_CG_HEATBATH_RUNGS; do
  if [ -n "${!v:-}" ]; then
    [[ "${!v}" =~ ^[0-9]+(,[0-9]+)*$ ]] || die "$v must be a comma list of ratio rungs, got '${!v}'"
    IFS=, read -r -a RR <<< "${!v}"
    for r in "${RR[@]}"; do
      [ "$r" -lt "$NRUNG" ] || die "$v lists rung $r, but the ladder has ratio rungs 0..$(( NRUNG - 1 ))"
    done
    grep -q -a -F "$v" "$BIN" || die "$BIN has no $v support"
    export "$v"
  else
    unset "$v"
  fi
done
# The seven validated speed-ups, ON unless the caller sets VAR=0 (each has a CPU code path).
for v in HASEN_GRID_FUSED_CLOVER_FORCE HASEN_GRID_DEVICE_CB HASEN_GRID_BATCH_SMEAR HASEN_GRID_IMPORT_SKIP HASEN_GRID_SHARE_FIELDSTRENGTH HASEN_GRID_GPU_CLOVER_INV HASEN_GRID_CLOVER_STENCIL; do
  if [ -z "${!v:-}" ]; then
    grep -q -a -F "$v" "$BIN" || die "$BIN predates $v"
    export "$v=1"
  fi
done
# Three later ones, ON when the binary has the name and the caller did not set it.
for v in HASEN_GRID_SHARE_OP_FIELDS HASEN_GRID_RELIABLE_CG HASEN_GRID_FUSED_OUTER; do
  if [ -z "${!v:-}" ] && grep -q -a -F "$v" "$BIN"; then
    export "$v=1"
  fi
done
# The multigrid's faster settings (MG_SWITCHES=on), those of ../perlmutter/traj48_puregrid.sh with
# its rules for the rung lists: the even-odd coarsest level on the rungs within 0.005 of the
# hierarchy's mass, in place of the dense level; the stronger fine smoother on the rungs above it by
# at most 0.025. They change the path of a multigrid solve, never its tolerance.
# Three of the GPU nodes' settings are off here: the level-1 even-odd solve (GRID_MG_COARSE_EO) and
# the 16-bit level-1 matrix and basis (GRID_MG_COARSE_HALF, GRID_MG_HALF_BASIS). Their kernels are
# not vectorised for a CPU: without the three a light solve takes 23% less time on these nodes, at
# 48^3x96 and at 72^3x144, and 15% less than with the driver's defaults. The caller can set them to 1.
# GRID_INNER_PRODUCT_LANES is left out: it selects a GPU kernel and does nothing here.
# HASEN_GRID_STRANGE_SINGLE_SHIFTS is not a default here either: the strange force's solver is the
# caller's choice (HASEN_GRID_STRANGE_MD_DOUBLE=1 for rough fields), and the driver refuses both.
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
  for kv in GRID_MG_GCR_REDUCE=fused GRID_MG_COARSE_EO=0 GRID_MG_COARSE2_CA=1 GRID_MG_COARSE_HALF=0 \
            GRID_MG_HALF_BASIS=0 GRID_MG_OUTER_FP32=1 HASEN_GRID_REUSE_SOLUTION=1 \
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
GRID_MG_ENV=$(compgen -e | grep -E '^GRID_MG_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)
ROUTES_TAG="mg=${HASEN_GRID_MG_RUNGS:-none}/mghb=${HASEN_GRID_MG_HEATBATH_RUNGS:-none}/mixed=${HASEN_GRID_MIXED_CG_RUNGS:-none}/mixedhb=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}"
ALGO="$HASEN_LADDER:$LAYOUT_TAIL:$INTEGRATOR:$MDSTEPS:$LAYOUT_GAUGE:$TRAJL:$RAT_LO/$RAT_HI/$RAT_DEGREE:$TUNE_CG_TOL_DERIV/$TUNE_CG_TOL_ACTION/$TUNE_CG_TOL_STRANGE:$ROUTES_TAG:md_double=${HASEN_GRID_STRANGE_MD_DOUBLE:-0}"

# ---- 7. MG geometry check ------------------------------------------------------------------------
# The multigrid's levels are the lattice / GRID_MG_BLOCK (driver default 4.4.4.4) and that /
# GRID_MG_BLOCK2 (default 2.3.3.3). On every level each rank's extent must be whole, divisible by
# the fp32 SIMD layout 1.2.2.2 in y, z, t, and the red-black half of x must split evenly over the
# x ranks; a bad layout otherwise dies minutes into the run. At 3.2.2.4, blocks 4.6.6.6 / 3.3.3.3
# give levels 18.12.12.24 and 6.4.4.8 and pass.
if [ -n "${HASEN_GRID_MG_RUNGS:-}${HASEN_GRID_MG_HEATBATH_RUNGS:-}" ]; then
  IFS=. read -r -a L <<< "$LATT"
  IFS=. read -r -a P <<< "$G_MPI"
  IFS=. read -r -a B1 <<< "${GRID_MG_BLOCK:-4.4.4.4}"
  IFS=. read -r -a B2 <<< "${GRID_MG_BLOCK2:-2.3.3.3}"
  S=(1 2 2 2)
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
      [ $(( (g / P[d]) % S[d] )) -eq 0 ] || die "MG geometry: dim $d level-$lvl local extent $(( g / P[d] )) not divisible by the fp32 SIMD layout ${S[$d]} (change MPI_GEOM or the blocks)"
      if [ "$d" = 0 ]; then
        { [ $(( g % 2 )) -eq 0 ] && [ $(( (g / 2) % P[0] )) -eq 0 ]; } || die "MG geometry: x level-$lvl extent $g: its red-black half does not split over ${P[0]} x ranks"
      fi
    done
  done
fi

# ---- 8. Threads and Grid flags ---------------------------------------------------------------------
read -r -a EXTRA <<< "${GRID_EXTRA_ARGS:-}"
export OMP_NUM_THREADS=$CPT OMP_PLACES=cores OMP_PROC_BIND=close
GRID_ARGS=(--grid "$LATT" --mpi "$G_MPI" --threads "$CPT" --shm 2048 "${EXTRA[@]}")

# ---- 9. Start: a generated field, or resume ---------------------------------------------------------
V=1
for x in ${LATT//./ }; do V=$(( V * x )); done
LAT_MIN=$(( V * 4 * 9 * 16 ))        # ILDG payload, IEEE64BIG
RNG_MIN=$(( 104 * (V + 1) ))         # RNG_SITMO state + the serial RNG
PREV= PREV_ENV= PREV_LAT= PREV_RNG= PREV_RNG_CSUM= PREV_PLAQ= RESUME_N= ALGO_PREV=
prev_field() { printf '%s\n' "$PREV_ENV" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -1; }
if [ -z "$RESUME_FROM" ]; then
  MODE=fresh
  export GAUGE_START=$G_START HMC_SEED_OFFSET=${SEED_REQ:-0}
  SEED_TAG=$HMC_SEED_OFFSET START_TAG=gauge_$G_START
  CHAIN=${DATE_TAG}_${RUN} SEGMENT=1
else
  MODE=resume
  PREV=$(readlink -f "$RESUME_FROM") || die "RESUME_FROM does not resolve: $RESUME_FROM"
  [ -f "$PREV/hmc.log" ] || die "no hmc.log in $PREV"
  PREV_ENV=$(head -1 "$PREV/hmc.log")
  case "$PREV_ENV" in "ENV TRAJ72_PUREGRID "*) ;; *) die "$PREV is not a run of this launcher (line 1 is not 'ENV TRAJ72_PUREGRID ...')" ;; esac
  [ "$(prev_field PHYS)" = "$PHYS" ] || die "action of $PREV differs: theirs '$(prev_field PHYS)', ours '$PHYS'"
  ALGO_PREV=$(prev_field ALGO)
  [ -d "$PREV/ckpt" ] || die "no ckpt directory in $PREV"
  LAST_N=$(complete_ckpts "$PREV/hmc.log" | tail -1)
  [ -n "$LAST_N" ] || die "$PREV wrote no complete checkpoint"
  RESUME_N=$LAST_N
  if [ -n "$RESUME_TRAJ_REQ" ]; then
    complete_ckpts "$PREV/hmc.log" | grep -qx "$((10#$RESUME_TRAJ_REQ))" \
      || die "checkpoint $RESUME_TRAJ_REQ of $PREV is not complete (complete: $(complete_ckpts "$PREV/hmc.log" | tr '\n' ' '))"
    RESUME_N=$((10#$RESUME_TRAJ_REQ))
    [ "$RESUME_N" -eq "$LAST_N" ] || echo "NOTE: resuming from checkpoint $RESUME_N of $PREV, whose last complete checkpoint is $LAST_N: its trajectories $RESUME_N..$((LAST_N - 1)) are not part of this chain"
  fi
  PREV_LAT=$PREV/ckpt/ckpoint_lat.$RESUME_N
  PREV_RNG=$PREV/ckpt/ckpoint_rng.$RESUME_N
  { [ -f "$PREV_LAT" ] && [ -f "$PREV_RNG" ]; } || die "checkpoint $RESUME_N of $PREV is logged but a file is missing"
  [ "$(stat -L -c %s "$PREV_LAT")" -ge "$LAT_MIN" ] || die "$PREV_LAT is truncated"
  [ "$(stat -L -c %s "$PREV_RNG")" -ge "$RNG_MIN" ] || die "$PREV_RNG is truncated"
  PREV_RNG_CSUM=$(grep -a -F 'Written BINARY RNG ' "$PREV/hmc.log" | grep -a -F "/ckpoint_rng.$RESUME_N checksum " | tail -1 | awk '{print $NF}')
  PREV_PLAQ=$(grep -a -F "Plaquette: [ $RESUME_N ] " "$PREV/hmc.log" | head -1 | awk '{print $NF}')
  [ "$(prev_field BIN_SHA256)" = "$BIN_SHA256" ] || warn "binary differs from the run being resumed"
  [ "$ALGO_PREV" = "$ALGO" ] || echo "NOTE: algorithm changes at this segment: theirs '$ALGO_PREV', ours '$ALGO'"
  [ -z "$SEED_REQ" ] || warn "HMC_SEED_OFFSET is ignored on a resume: both RNGs come from ckpoint_rng.$RESUME_N"
  export CKPT_RESUME_TRAJ=$RESUME_N HMC_SEED_OFFSET=0
  SEED_TAG=restored START_TAG=ckpt:$RESUME_N
  CHAIN=$(prev_field CHAIN)
  SEGMENT=$(( $(prev_field SEGMENT) + 1 ))
fi
# At most MAX_NO_METROP trajectories of a chain may skip the Metropolis test. Trajectories count
# from 0 at the fresh start, so checkpoint n follows n trajectories and a resume from it may skip
# at most MAX_NO_METROP - n more.
MAX_NO_METROP=5
NOMET_LEFT=$(( MAX_NO_METROP - ${RESUME_N:-0} ))
[ "$NOMET_LEFT" -ge 0 ] || NOMET_LEFT=0
[ "$G_NOMET" -le "$NOMET_LEFT" ] || die "NO_METROP=$G_NOMET: at most $MAX_NO_METROP trajectories of a chain may skip the Metropolis test, $NOMET_LEFT left from ${START_TAG:-this start}"

# ---- 9b. N_TRAJ=auto: as many trajectories as fit in TIMEOUT_MIN ---------------------------------
# Sized from the log of the run being resumed: its start-up (binary start to the first trajectory),
# its last trajectory's cycle time, the largest rise between consecutive cycles among its last four
# (cycles grow while the field thermalizes; a rejection repeats the same field and cost), and the
# mean gap between cycles (plaquette and checkpoint). Trajectory j of this run is projected at
# last + j * rise + gap; N is the largest count whose projected total leaves AUTO_MARGIN_S unused.
AUTO_MARGIN_S=3600
NTRAJ_PLAN=fixed
if [ "$G_NTRAJ" = auto ]; then
  [ "$MODE" = resume ] || die "N_TRAJ=auto sizes the run from the one it resumes: give N_TRAJ for a fresh start"
  [ "$G_NOMET" -eq 0 ] || die "N_TRAJ=auto counts tested trajectories only: give N_TRAJ with NO_METROP=$G_NOMET"
  [ "$ALGO_PREV" = "$ALGO" ] || die "N_TRAJ=auto: the algorithm changes at this segment, so the trajectory times of $PREV do not apply: give N_TRAJ"
  AUTO_BUDGET=$(( TIMEOUT_MIN * 60 - AUTO_MARGIN_S ))
  PLAN=$(awk -v budget="$AUTO_BUDGET" '
    /Total time for trajectory \(s\): / { n++; t[n] = $5; c[n] = $NF }
    END {
      if (n < 1) exit 1
      start = t[1] - c[1]
      gap = 60
      if (n >= 2) { s = 0; for (k = 2; k <= n; k++) s += t[k] - t[k - 1] - c[k]; gap = s / (n - 1) }
      rise = 0
      k0 = n - 2; if (k0 < 2) k0 = 2
      for (k = k0; k <= n; k++) if (c[k] - c[k - 1] > rise) rise = c[k] - c[k - 1]
      tot = start; N = 0
      while (tot + c[n] + (N + 1) * rise + gap <= budget) { N++; tot += c[n] + N * rise + gap }
      printf "%d %.0f %.0f %.0f %.0f %.0f %d\n", N, tot, start, c[n], rise, gap, n
    }' "$PREV/hmc.log") || die "N_TRAJ=auto: $PREV/hmc.log has no completed trajectory"
  read -r G_NTRAJ AUTO_TOT AUTO_START AUTO_LAST AUTO_RISE AUTO_GAP AUTO_N <<< "$PLAN"
  [ "$G_NTRAJ" -ge 1 ] || die "N_TRAJ=auto: one trajectory (~$(( AUTO_LAST + AUTO_RISE + AUTO_GAP )) s after a $AUTO_START s start-up) does not fit in TIMEOUT_MIN=$TIMEOUT_MIN less the $AUTO_MARGIN_S s margin"
  NTRAJ_PLAN=auto:${AUTO_TOT}s/$(( TIMEOUT_MIN * 60 ))s
  echo "N_TRAJ=auto -> $G_NTRAJ, from the $AUTO_N trajectories of $PREV: start-up $AUTO_START s, last cycle $AUTO_LAST s, rise $AUTO_RISE s per trajectory, gap $AUTO_GAP s; projected $AUTO_TOT s of $(( TIMEOUT_MIN * 60 )) s (margin $AUTO_MARGIN_S s)"
fi
export N_TRAJ=$G_NTRAJ

# ---- 10. Run directory and checkpoints (on Lustre, inside the run dir) --------------------------
# The first free name of runs/<date>_<RUN>, then _b to _h appended. mkdir claims a name atomically,
# so two jobs starting at once cannot take the same one; a failure on a name that does not exist
# (permissions, filesystem) stops here.
RUN_BASE=$ROOT/runs/${DATE_TAG}_${RUN}
RUN_DIR=
for sfx in "" _b _c _d _e _f _g _h; do
  if mkdir "$RUN_BASE$sfx" 2>/dev/null; then
    RUN_DIR=$RUN_BASE$sfx
    break
  fi
  [ -e "$RUN_BASE$sfx" ] || die "cannot create $RUN_BASE$sfx"
done
[ -n "$RUN_DIR" ] || die "$RUN_BASE and $RUN_BASE with _b to _h appended all exist"
[ "$RUN_DIR" = "$RUN_BASE" ] || echo "$RUN_BASE exists; this run is $RUN_DIR"
# A fresh chain is named after its first run directory; a resumed one keeps its name.
[ "$MODE" = resume ] || CHAIN=${RUN_DIR##*/}
mkdir "$RUN_DIR/ckpt" || die "cannot create $RUN_DIR/ckpt"
LOG=$RUN_DIR/hmc.log
if [ "$MODE" = resume ]; then
  RESUME_LAT=$(readlink -f "$PREV_LAT")
  ln -s "$RESUME_LAT" "$RUN_DIR/ckpt/ckpoint_lat.$RESUME_N" || die "cannot link the resume gauge file"
  ln -s "$(readlink -f "$PREV_RNG")" "$RUN_DIR/ckpt/ckpoint_rng.$RESUME_N" || die "cannot link the resume RNG file"
else
  RESUME_LAT=none
fi
export CKPT_DIR=$RUN_DIR/ckpt CKPT_INTERVAL=1

# ---- 11. Binding and the srun step --------------------------------------------------------------
# srun binds each rank to CPT cores; memory is first-touch local. srun does not inherit the job's
# --cpus-per-task (Slurm >= 22.05), so it is passed again.
SRUN=(srun --mpi=pmix --nodes="$NODES" --ntasks="$NTASKS" --ntasks-per-node="$PER_NODE" --cpus-per-task="$CPT" --cpu-bind=cores --chdir="$RUN_DIR")
PROBE='echo "host=$(hostname -s) cpus=$(taskset -cp $$ | cut -d: -f2 | tr -d " ") $(numactl --show 2>/dev/null | grep -E "^(nodebind|membind)" | tr "\n" " ")"'
# Gate: every rank reports its host, cores and NUMA binding. A step Slurm has not started within
# 5 minutes is cancelled and requested again, up to PROBE_TRIES tries a minute apart. srun -v logs
# why a step waits; after each failed try Slurm's view of the job and its nodes goes to stderr.
# PROBE_TRIES failures stop here.
PROBE_TRIES=3
probe_ok=0
for ((try = 1; try <= PROBE_TRIES; try++)); do
  if timeout -k 10s 5m "${SRUN[@]}" -v --label bash -c "$PROBE" > "$RUN_DIR/numa_binding.raw" 2>&1; then
    probe_ok=1
    break
  fi
  warn "binding probe try $try of $PROBE_TRIES failed at $(date +%T); srun output, then Slurm's view:"
  cat "$RUN_DIR/numa_binding.raw" >&2
  timeout 30s squeue --steps -j "$SLURM_JOB_ID" >&2
  timeout 30s scontrol show job -d "$SLURM_JOB_ID" >&2
  timeout 30s sinfo -N -n "${SLURM_JOB_NODELIST:-}" -o "%N %T %E" >&2
  [ "$try" -eq "$PROBE_TRIES" ] || sleep 60
done
[ "$probe_ok" -eq 1 ] || die "binding probe failed $PROBE_TRIES times: srun could not start every rank. Nothing was run (rundir $RUN_DIR)."
sed -n -E 's/^ *([0-9]+): /\1: /p' "$RUN_DIR/numa_binding.raw" | sort -n > "$RUN_DIR/numa_binding.txt"
[ "$(wc -l < "$RUN_DIR/numa_binding.txt")" -eq "$NTASKS" ] || die "binding probe returned $(wc -l < "$RUN_DIR/numa_binding.txt") of $NTASKS ranks"

# ---- 12. Provenance: the ENV line, then the lq3 LAUNCH line ------------------------------------------
GRID_HASH_LINE=$(strings -a "$BIN" | grep -m1 -E '^[0-9a-f]{40}: ' || true)
GRID_SHA=${GRID_HASH_LINE:0:40}
GRID_SHA=${GRID_SHA:-unknown}
case "$GRID_HASH_LINE" in *uncommit*) GRID_DIRTY=yes ;; *) GRID_DIRTY=no ;; esac
ENV_KV=(
  "RUN=$RUN" "JOBID=$SLURM_JOB_ID" "MODE=$MODE" "CHAIN=$CHAIN" "SEGMENT=$SEGMENT"
  "START=$START_TAG" "N_TRAJ=$N_TRAJ" "N_TRAJ_PLAN=$NTRAJ_PLAN" "NO_METROP=$NO_METROP" "SEED=$SEED_TAG" "METROP=$METROP_TAG"
  "BIN=$(basename "$BIN")" "BIN_SHA256=$BIN_SHA256" "GRID_SHA=$GRID_SHA" "GRID_DIRTY=$GRID_DIRTY"
  "CKPT_RESUME_TRAJ=${CKPT_RESUME_TRAJ:-none}" "RESUME_FROM=${PREV:-none}" "RESUME_LAT=$RESUME_LAT"
  "RESUME_RNG_CSUM=${PREV_RNG_CSUM:-none}" "RESUME_PLAQ=${PREV_PLAQ:-none}"
  "CKPT_DIR=$CKPT_DIR" "CKPT_FS=lustre2" "CKPT_INTERVAL=$CKPT_INTERVAL"
  "LATT=$LATT" "MPI=$G_MPI" "NODES=$NODES" "NTASKS=$NTASKS"
  "LADDER=$HASEN_LADDER" "TAIL_LEVEL=$LAYOUT_TAIL"
  "INTEGRATOR=$INTEGRATOR" "MDSTEPS=$MDSTEPS" "GAUGE_INNER_MULT=$LAYOUT_GAUGE" "TRAJL=$TRAJL"
  "MASS_LIGHT=$MASS_LIGHT" "MASS_STRANGE=$MASS_STRANGE" "CSW=$CSW" "BETA=$BETA" "U0=$U0"
  "STOUT_RHO=$STOUT_RHO" "STOUT_NSMEAR=$STOUT_NSMEAR" "RAT=$RAT_LO/$RAT_HI/$RAT_DEGREE"
  "RAT_BOUNDS_CHECK=$RAT_BC_TAG"
  "TOL_DRV=$TUNE_CG_TOL_DERIV" "TOL_ACT=$TUNE_CG_TOL_ACTION" "TOL_STRANGE=$TUNE_CG_TOL_STRANGE"
  "GRID_MG_RUNGS=${HASEN_GRID_MG_RUNGS:-none}" "GRID_MG_HEATBATH_RUNGS=${HASEN_GRID_MG_HEATBATH_RUNGS:-none}"
  "GRID_MIXED_CG_RUNGS=${HASEN_GRID_MIXED_CG_RUNGS:-none}" "GRID_MIXED_CG_HEATBATH_RUNGS=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}"
  "STRANGE_MD_DOUBLE=${HASEN_GRID_STRANGE_MD_DOUBLE:-0}" "MG_SWITCHES=$MG_ON"
  "OMP=$OMP_NUM_THREADS" "TIMEOUT_MIN=$TIMEOUT_MIN" "FORCES=$FO_TAG"
  "PHYS=$PHYS" "ALGO=$ALGO" "ALGO_PREV=${ALGO_PREV:-none}"
  "HASEN_GRID_EXTRA=\"$HASEN_GRID_EXTRA\"" "GRID_MG_ENV=\"$GRID_MG_ENV\"" "GRID_FLAGS=\"${GRID_ARGS[*]}\""
)
printf 'ENV TRAJ72_PUREGRID %s\n' "${ENV_KV[*]}" > "$LOG"
{
  printf 'GRID_HASH %s\n' "${GRID_HASH_LINE:-unknown}"
  printf 'BIN_PATH %s\n' "$BIN"
  sed 's/^/NUMA /' "$RUN_DIR/numa_binding.txt"
  printf 'CMD '
  printf '%q ' timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}"
  printf '\n'
  printf 'LAUNCH host=%s target=cpu launcher=srun mpi_stack=lq3-ompi418 libmpi=%s ompi="%s" nodes=%s ranks_per_node=%s cpus_per_task=%s nodelist=%s cxx="%s" cpu="%s" omp="OMP_NUM_THREADS=%s OMP_PLACES=%s OMP_PROC_BIND=%s" mca="%s" ucx="%s"\n' \
    "$(hostname)" "$LIBMPI" "$(mpirun --version 2>&1 | head -1)" "$NODES" "$PER_NODE" "$CPT" "${SLURM_JOB_NODELIST:-?}" \
    "$(mpicxx --version 2>&1 | head -1)" "$(lscpu | sed -n 's/^Model name: *//p' | head -1)" \
    "$OMP_NUM_THREADS" "$OMP_PLACES" "$OMP_PROC_BIND" \
    "$(compgen -e | grep '^OMPI_MCA_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)" \
    "$(compgen -e | grep '^UCX_' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)"
} >> "$LOG"

# ---- 13. Launch -----------------------------------------------------------------------------------
echo "running $(basename "$BIN") $MODE start=$START_TAG NO_METROP=$NO_METROP N_TRAJ=$N_TRAJ on $NODES node(s) x $PER_NODE ranks x $CPT threads -> $LOG"
timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "$BIN" "${GRID_ARGS[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 14. Summary ----------------------------------------------------------------------------------
echo "==== $RUN: exit=$rc  log: $LOG"
[ "$rc" -eq 124 ] && echo "exit 124 = TIMEOUT_MIN ($TIMEOUT_MIN min) reached: the trajectory in flight is lost, completed ones are checkpointed"
grep -a -E '^(ENV|LAUNCH) ' "$LOG"
grep -a -E 'communicator of size|Current Grid git commit hash|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|HMC_SEED_OFFSET=|No IMPORT_CFG|GAUGE_START|NoMetropolisUntil|STRANGE_MD_DOUBLE|\[Ckpt\]|Initial plaquette' "$LOG" | grep -a -v -E '^(ENV|CMD|LAUNCH) '
if [ "$MODE" = resume ]; then
  INIT_PLAQ=$(grep -a -F 'Initial plaquette = ' "$LOG" | head -1 | awk '{print $NF}')
  printf 'continuity: previous Plaquette:[ %s ] %s, this run initial plaquette %s\n' "$RESUME_N" "${PREV_PLAQ:-n/a}" "${INIT_PLAQ:-n/a}"
fi
echo "---- per trajectory (wall = MD only, PRIMARY; cycle = Grid Total time) ----"
traj_table "$LOG" 0 999999999
echo "---- FORCES traj= (per-monomial force averages over each trajectory) ----"
grep -a -E 'FORCES traj=' "$LOG"
if [ "$FO_TAG" != none ]; then
  echo "---- FORCES_ONLY (per level: force norms, heatbath and force times in s) ----"
  grep -a -E 'FORCES_ONLY (level|samples=)' "$LOG"
fi
echo "---- strange bounds checks, unconverged multishifts, nan or inf ----"
printf 'bounds checks: %s, failed: %s; unconverged multishift solves: %s; lines with nan or inf: %s\n' \
  "$(grep -a -c -F '[RationalBoundsCheck] action=' "$LOG" || true)" "$(grep -a -c -F 'status=FAIL' "$LOG" || true)" \
  "$(grep -a -c -F 'Not all shifts have converged' "$LOG" || true)" "$(grep -a -c -i -w -E 'nan|inf' "$LOG" || true)"
echo "---- checkpoints written by this run ----"
complete_ckpts "$LOG" | while read -r n; do
  printf 'traj %s: ckpoint_lat %s B, ckpoint_rng %s B\n' "$n" "$(stat -L -c %s "$CKPT_DIR/ckpoint_lat.$n" 2>/dev/null || echo 0)" "$(stat -L -c %s "$CKPT_DIR/ckpoint_rng.$n" 2>/dev/null || echo 0)"
done
echo "---- failures (assert / OOM / abort) ----"
grep -a -i -E 'assert|abort|out of memory|oom[-_ ]?kill|segmentation fault|bus error|floating point exception|FATAL|Grid : Error|srun: error' "$LOG" | grep -a -v -E '^(ENV|CMD|LAUNCH) |bounds_check_abort=' | head -60
echo "---- next segment ----"
echo "BIN=$BIN RUN=<next name> RESUME_FROM=$RUN_DIR [algorithm options] bash $SELF   (inside a job of the same shape)"
exit "$rc"
