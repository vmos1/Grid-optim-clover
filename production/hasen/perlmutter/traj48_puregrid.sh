#!/bin/bash
# =============================================================================
# traj48_puregrid.sh -- FULL HMC trajectories of the compact-Schur
# driver (production/hasen/gen_qcd_hasenbusch_tune_compact_schur.cc) at 48^3x96 on 4 GPU
# nodes (16 ranks, 1 GPU each), or at 72^3x192 on 27 (ENSEMBLE below, traj72_puregrid.sh),
# inside an EXISTING allocation. A gauge + RNG
# checkpoint is written after EVERY trajectory, and RESUME_FROM continues the
# Markov chain of a previous run of THIS launcher. Never allocates, never submits.
#
# Purpose: the 48^3 trajectory launcher, with checkpoint write + restart (a checkpoint
# written by 16 ranks must read back). Production physics (LADDER_PROFILE, section 6),
# production tolerances, Metropolis on; the same env block as forces48_puregrid.sh except
# that the integrator knobs are live here and the heatbath and mixed-CG solver routes are on.
#
# Usage (one line each):
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> bash traj48_puregrid.sh
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> RESUME_FROM=<previous run dir> bash traj48_puregrid.sh
# e.g. a chain in two segments:
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=chain_a1 bash traj48_puregrid.sh
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=chain_a2 RESUME_FROM=<runs dir>/<date>_chain_a1 bash traj48_puregrid.sh
# The allocation (4 nodes) can hold either card size when made with `-C gpu` rather than
# `gpu&hbm80g` or `gpu&hbm40g`: the card size you got (40 or 80 GB) is recorded by Grid's
# totalGlobalMem line and nvidia-smi memory.total. Never merge 40 and 80 GB rows.
#
# Caller overrides (everything else is fixed in this script):
#   BASE                the workspace holding data/ and runs/; default: the folder that holds
#                       this repository (set it when running from a worktree elsewhere)
#   ENSEMBLE            cl21_48_96_b6p3 (default) or cl21_72_192_b6p5: lattice, action, start
#                       configuration, ladder, solver routes, nodes and ranks (section 1)
#   LADDER_PROFILE      baseG (the 48^3 default), c3, c2, c1, b6p5 (the 72^3 default) or custom:
#                       ladder and level layout, section 6
#   N_TRAJ              default 1: trajectories in THIS run
#   HMC_SEED_OFFSET     default 0; fresh start only (a resume restores the RNG state)
#   RESUME_FROM         run dir of an earlier traj48_puregrid.sh run: restart (section 11)
#   RESUME_CROSS_PHYS=1 (diagnostic) let RESUME_FROM be a run with DIFFERENT physics:
#                       its configuration and RNG state go into this run's action, replaying its
#                       next trajectory under another ladder. A new chain, never a continuation.
#   DIAG_START_CFG, DIAG_START_TRAJ  a fresh start from another configuration and
#                       its trajectory number (default the ensemble's), with HMC_SEED_OFFSET as
#                       usual: steps past a solver failure that a resume would replay.
#   RESUME_TRAJ         default: RESUME_FROM's LAST complete checkpoint. An earlier one
#                       REPLAYS trajectories that run already made (the replay test)
#   HASEN_GRID_MG_RUNGS                default "0,1,2"  } rung solver routes, section 8 (at
#   HASEN_GRID_MG_HEATBATH_RUNGS       default "0,1"    } 72^3 multigrid on all four rungs).
#   HASEN_GRID_MIXED_CG_RUNGS          default "3"      } Each may be set EMPTY (off),
#   HASEN_GRID_MIXED_CG_HEATBATH_RUNGS default "2,3"    } e.g. HASEN_GRID_MG_HEATBATH_RUNGS=
#   MG_SWITCHES         on (default) or off: the multigrid's faster settings (section 8). off =
#                       the driver's own defaults. One set by the caller keeps its value.
#   GRID_MG_*           pass through untouched (GridMGParams::from_env rejects typos)
#   HASEN_GRID_<switch>=0  turns off one of the speed-up switches that section 8 turns on
#   CHECKPOINT_ROOT     default $PSCRATCH/grid_pure_hmc/ckpt; "rundir" = <rundir>/ckpt on CFS
#   TIMEOUT_MIN         default 210 (3.5 h)
#   DEVICE_MEM_MB       default 16000 for a binary that contains HASEN_GRID_SHARE_OP_FIELDS,
#                       else 8000 (--device-mem; sections 2 and 9)
#   GRID_ALLOC_NCACHE_LARGE  default 64 for a binary that contains HASEN_GRID_SHARE_OP_FIELDS,
#                       else Grid's own default: freed device blocks Grid keeps for reuse
#                       (sections 2 and 9)
#   RAT_BOUNDS_CHECK_FREQ, RAT_BOUNDS_CHECK_TOL, RAT_BOUNDS_CHECK_ABORT  the strange
#                       bounds check, default 10 / 1e-6 / 1 (section 5)
#   RAT_DEGREE_MD       degree of the strange force's approximation, default 12 (section 5);
#                       recorded in PHYS when it differs from the action degree
#   TUNE_CG_TOL_STRANGE_MD  passes through to the driver (its default: TUNE_CG_TOL_STRANGE);
#                       recorded in PHYS when set
#   MPICH_GPU_IPC_ENABLED, MPICH_RDMA_ENABLED_CUDA  default 1; MPICH_GPU_EAGER_REGISTER_HOST_MEM,
#                       MPICH_GPU_NO_ASYNC_MEMCPY default 0 (section 9)
#   INTEGRATOR_VERBOSE_MEM  default 0 (off); 1 = MemoryManager::Print per force call
#   GPU_MON_MS          default 2000 (nvidia-smi sampling period); 0 = no sampler
#   LAUNCH_PREFIX       (profiling) words inserted between select_gpu and the binary,
#                       split on spaces, e.g. the caller's own wrapper that runs Nsight
#                       Systems on some ranks (none is in this tree). Empty (default) = the
#                       plain launch line. Recorded in the ENV line only when set.
#   SRUN_EXTRA          appended verbatim to srun (e.g. --overlap)
#   GRID_EXTRA_ARGS     Grid flags appended to GRID_ARGS, word-split, e.g.
#                       "--log Error,Warning,Message,Performance" for GridLogPerformance lines.
#                       Unset (default) = none. Logging flags change what is printed, not the
#                       arithmetic. Recorded in the ENV line (GRID_FLAGS), not in PHYS.
#   DIAG_TOL_STRANGE, DIAG_MDSTEPS, DIAG_TRAJL  diagnostic overrides: strange multishift
#                       tolerance, MD steps, trajectory length.
#                       Unset = production. The ENV line records the values actually used.
#                       The TRAJL default is 1.0. TRAJL is part of the PHYS fingerprint,
#                       so a chain started with another TRAJL resumes only with that value
#                       in DIAG_TRAJL.
#   DIAG_RAT_LO, DIAG_RAT_HI, DIAG_RAT_DEGREE  diagnostic overrides of the strange rational
#                       approximation's interval and action degree, defaults 7e-4, 32, 15
#                       (e.g. to test whether a dH floor comes from its interval). A chain made
#                       with the earlier setting ([7e-4, 35], degree 20 for all) resumes with
#                       DIAG_RAT_HI=35.0 DIAG_RAT_DEGREE=20 RAT_DEGREE_MD=20.
#   DIAG_GAUGE_INNER_MULT, DIAG_STRANGE_INNER_MULT  (layout probes) override the
#                       profile's level multipliers: nested levels run 2 x multiplier x the parent's
#                       steps, so with MDSTEPS 6 and strange middle, DIAG_STRANGE_INNER_MULT=2 puts
#                       the middle level at 24 and DIAG_GAUGE_INNER_MULT=1 the inner at 48.
#   LADDER_PROFILE=custom  takes the whole layout from the caller instead of a named
#                       profile, under CUSTOM_* names (plain HASEN_* are scrubbed in section 4):
#                       CUSTOM_LADDER, CUSTOM_TAIL_LEVEL (outer|inner|middle) and CUSTOM_MDSTEPS are
#                       required; CUSTOM_STRANGE_LEVEL=middle, CUSTOM_STRANGE_INNER_MULT and
#                       CUSTOM_STRANGE_RUNGS (ratio rungs moved to the strange level) optional. The
#                       solver routes must then be set by the caller for that ladder's rung count.
#                       Every value is recorded in the ENV line like a named profile's.
#   CUSTOM_LEVEL_LIGHT, CUSTOM_LEVEL_STRANGE, CUSTOM_LEVEL_TAIL, CUSTOM_LEVEL_GAUGE  (a binary
#                       with the HASEN_LEVEL_* names, LADDER_PROFILE=custom only) the general level
#                       assignment: each monomial group on an integrator level 0..3 (0 = outermost,
#                       runs CUSTOM_MDSTEPS; used levels contiguous from 0), all four required
#                       once any is given. CUSTOM_LEVEL_MULT_1/2/3 (>= 1, default 1): the nested
#                       levels' multipliers, level l runs 2 x mult_l x the parent's steps. This
#                       family REPLACES CUSTOM_TAIL_LEVEL / CUSTOM_STRANGE_LEVEL /
#                       CUSTOM_STRANGE_INNER_MULT and the DIAG_*_INNER_MULT overrides (giving
#                       both is refused), and the legacy driver knobs (HASEN_TAIL_LEVEL,
#                       GAUGE_INNER_MULT, HASEN_STRANGE_*) are then NOT exported: the driver
#                       refuses a run carrying both families. CUSTOM_STRANGE_RUNGS still routes
#                       rungs to the strange's level. Recorded as LEVEL_* in the ENV line and as
#                       an LVL= segment of the PHYS resume fingerprint. For example, the layout
#                       light+strange 12 / tail 24 / gauge 48 is CUSTOM_LEVEL_LIGHT=0
#                       CUSTOM_LEVEL_STRANGE=0 CUSTOM_LEVEL_TAIL=1 CUSTOM_LEVEL_GAUGE=2
#                       CUSTOM_LEVEL_MULT_1=1 CUSTOM_LEVEL_MULT_2=1 with CUSTOM_MDSTEPS=12.
#
# Output: runs/<YYYY_M_D>_<RUN>/hmc.log (unpadded date). Line 1 is the ENV provenance
# line: that line, not this script, is the
# ground truth for what ran. <rundir>/ckpt -> the checkpoint directory (section 12),
# CKPT_LOCATION.txt, gpu_mem.<node>.csv + gpu_mem_peak.txt when GPU_MON_MS > 0.
#
# Wall time: allow about 2 h per trajectory (the N_TRAJ check in section 2 assumes
# 120 min), plus ~2-5 min of startup (6.1 GB config or
# checkpoint read, operator setup) and ~10 s per checkpoint write. Default timeout
# 210 min fits ONE trajectory. A timeout loses only the trajectory in flight: every
# completed one is checkpointed, and RESUME_FROM picks the chain up from there.
# =============================================================================
set -o pipefail

# BASE: the workspace holding data/ and runs/. Default: the folder that holds this repository;
# set BASE when the repository is a worktree outside the workspace.
HERE=$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)
REPO=$(cd "$HERE/../../.." && pwd)
BASE=${BASE:-$(cd "$REPO/.." && pwd)}
SELF=$(readlink -f "$0")

die() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
warn() { printf 'WARNING: %s\n' "$*" >&2; }
USAGE="usage: SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> [RESUME_FROM=<run dir>] bash $0"

# squeue %L ([D-]HH:MM:SS or MM:SS) -> whole minutes; prints nothing if not a duration.
to_minutes() {
  [[ "$1" =~ ^(([0-9]+)-)?(([0-9]+):)?([0-9]+):([0-9]+)$ ]] || return 0
  echo $(( 10#${BASH_REMATCH[2]:-0} * 1440 + 10#${BASH_REMATCH[4]:-0} * 60 + 10#${BASH_REMATCH[5]} ))
}

# Trajectory numbers whose checkpoint is COMPLETE in a log of this driver: both the
# "Written BINARY RNG <dir>/ckpoint_rng.<n>" and the "Written ILDG Configuration on
# <dir>/ckpoint_lat.<n>" line are present (the checkpointer prints each only after
# that file's write and close returned; ILDGCheckpointer.h TrajectoryComplete). One
# number per line, ascending. The smeared file (ckpoint_lat_smr.<n>) never matches.
complete_ckpts() {
  awk '/Written BINARY RNG / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_rng\.[0-9]+$/) { sub(/.*ckpoint_rng\./, "", f); r[f] = 1 } }
       /Written ILDG Configuration on / { f = $0; sub(/ checksum .*/, "", f)
                               if (f ~ /ckpoint_lat\.[0-9]+$/) { sub(/.*ckpoint_lat\./, "", f); l[f] = 1 } }
       END { for (n in l) if (n in r) print n }' "$1" | sort -n
}

# Per-trajectory table of one log, rows lo..hi (saved trajectory numbers). Columns:
# M = Metropolis (ACC/REJ); wall_s = "Total H before" -> "Total H after" (the MD, the
# PRIMARY timing); cycle_s = Grid's "Total time for
# trajectory" (adds heatbath, momentum refresh, Metropolis; NOT the checkpoint or the
# observables, which HMC.h:292 runs after that stamp at :283); ckpt_s = RNG write start
# -> "Written ILDG Configuration" (both Message-channel stamps); plaq = the unsmeared
# then the smeared "Plaquette: [ n ]" (on a REJECT these are the START config's).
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
    /RNG write I\/O on file /         { f = $NF; if (f ~ /ckpoint_rng\.[0-9]+$/) { sub(/.*ckpoint_rng\./, "", f); cw[f] = $5 } }
    /Written ILDG Configuration on /  { f = $0; sub(/ checksum .*/, "", f)
                                        if (f ~ /ckpoint_lat\.[0-9]+$/) { sub(/.*ckpoint_lat\./, "", f); ck[f] = $5 } }
    END {
      printf "%-6s %-3s %-20s %-20s %-20s %-10s %-8s %-8s %-7s %-18s %-18s\n", "traj", "M", "H_before", "H_after", "dH", "exp(-dH)", "wall_s", "cycle_s", "ckpt_s", "plaq_thin", "plaq_smeared"
      na = 0; nd = 0
      for (j = 1; j <= cnt; j++) {
        n = ord[j]; if (n + 0 < lo + 0 || n + 0 > hi + 0) continue
        w = ((n in tb) && (n in ta)) ? sprintf("%.1f", ta[n] - tb[n]) : "-"
        c = ((n in cw) && (n in ck)) ? sprintf("%.1f", ck[n] - cw[n]) : "-"
        printf "%-6s %-3s %-20s %-20s %-20s %-10s %-8s %-8s %-7s %-18s %-18s\n", n, (n in ac) ? ac[n] : "-", (n in hb) ? hb[n] : "-", (n in ha) ? ha[n] : "-", (n in dh) ? dh[n] : "-", (n in ex) ? ex[n] : "-", w, (n in cy) ? cy[n] : "-", c, (n in pu) ? pu[n] : "-", (n in ps) ? ps[n] : "-"
        if (n in ac) { nd++; if (ac[n] == "ACC") na++ }
      }
      printf "Metropolis: %d accepted of %d decided\n", na, nd
    }' "$1"
}

# ---- 1. Inputs ---------------------------------------------------------------
[ -n "${SLURM_JOB_ID:-}" ] || die "SLURM_JOB_ID is not set (the id of an existing allocation). $USAGE"
[[ "$SLURM_JOB_ID" =~ ^[0-9]+$ ]] || die "SLURM_JOB_ID must be a numeric job id, got '$SLURM_JOB_ID'"
[ -n "${BIN:-}" ] || die "BIN is not set (path to the driver binary). $USAGE"
[ -n "${RUN:-}" ] || die "RUN is not set (run name, becomes runs/<date>_<RUN>). $USAGE"
[[ "$RUN" =~ ^[A-Za-z0-9._-]+$ ]] || die "RUN may contain only letters, digits, '.', '_' and '-', got '$RUN'"
{ [ -f "$BIN" ] && [ -x "$BIN" ]; } || die "BIN is not an executable file: $BIN"
BIN=$(readlink -f "$BIN")
BIN_SHA256=$(sha256sum "$BIN" | cut -d' ' -f1)
DATE_TAG=$(date +%Y_%-m_%-d)                              # unpadded month and day

# What differs between the ensembles. E_START is the default start configuration, E_ROUTES the
# default of HASEN_GRID_MG_RUNGS, _MG_HEATBATH_RUNGS, _MIXED_CG_RUNGS, _MIXED_CG_HEATBATH_RUNGS,
# E_BLOCK2 the level-2 multigrid blocks that go with the faster multigrid settings (empty = the
# driver's 2.3.3.3), E_DENSE whether the dense coarsest level fits in the GPU's memory.
ENSEMBLE=${ENSEMBLE:-cl21_48_96_b6p3}
case "$ENSEMBLE" in
  cl21_48_96_b6p3)     # the action of the ensemble's own Chroma input (cfg_2000)
    E_LATT=48.48.48.96 E_MPI_GEOM=1.2.2.4 E_NODES=4 E_NTASKS=16
    E_START=$BASE/data/cl21_48_96_b6p3_m0p2416_m0p2050-djm-3_cfg_2000.lime E_START_TRAJ=2000
    E_BETA=6.3 E_U0=0.84570646270714 E_CSW=1.20536588031793 E_LIGHT=-0.2416 E_STRANGE=-0.2050
    E_RAT_HI=32 E_PROFILE=baseG E_ROUTES=("0,1,2" "0,1" "3" "2,3") E_BLOCK2= E_DENSE=yes
    ;;
  cl21_72_192_b6p5)    # the action of the ensemble's own Chroma input (cfg_5000)
    E_LATT=72.72.72.192 E_MPI_GEOM=3.3.3.4 E_NODES=27 E_NTASKS=108
    E_START=$BASE/data/cl21_72_192_b6p5_m0p2091_m0p1778_cfg_5000.lime E_START_TRAJ=5000
    E_BETA=6.5 E_U0=0.85703554213273 E_CSW=1.170082389372972 E_LIGHT=-0.2091 E_STRANGE=-0.1778
    E_RAT_HI=35.0 E_PROFILE=b6p5 E_ROUTES=("0,1,2,3" "0,1,2,3" "" "") E_BLOCK2=3.3.3.3 E_DENSE=no
    ;;
  *) die "ENSEMBLE must be cl21_48_96_b6p3 or cl21_72_192_b6p5, got '$ENSEMBLE'" ;;
esac

# The allocation must already exist and span the nodes; this script only attaches
# srun steps to it. (squeue is read-only.)
JOB_STATE=$(squeue -h -j "$SLURM_JOB_ID" -o %T 2>/dev/null | head -1)
[ "$JOB_STATE" = RUNNING ] || die "allocation $SLURM_JOB_ID is not RUNNING (state: '${JOB_STATE:-not found}'). This script never allocates."
JOB_NODES=$(squeue -h -j "$SLURM_JOB_ID" -o %D 2>/dev/null | head -1)
{ [[ "$JOB_NODES" =~ ^[0-9]+$ ]] && [ "$JOB_NODES" -ge "$E_NODES" ]; } || die "allocation $SLURM_JOB_ID has '${JOB_NODES:-?}' node(s); this run needs $E_NODES"
ALLOC_LEFT_MIN=$(to_minutes "$(squeue -h -j "$SLURM_JOB_ID" -o %L 2>/dev/null | head -1)")

# ---- 2. Caller overrides (read BEFORE the scrub in section 4) ----------------------
# The scrub clears the INTEGRATOR_VERBOSE_MEM and HASEN_* families, so every override
# is captured here first. "+x" / "-" where an EMPTY value means something (route off).
N_TRAJ=${N_TRAJ:-1}
SEED_REQ=${HMC_SEED_OFFSET:-}
RESUME_FROM=${RESUME_FROM:-}
RESUME_TRAJ_REQ=${RESUME_TRAJ:-}
TIMEOUT_MIN=${TIMEOUT_MIN:-210}
# Device-memory default. CUDA reserves, for every GPU thread, the largest per-thread stack
# frame of any kernel launched. The multigrid code of this tree launches no kernel with a large
# frame (the kernel-stack fix, HAS_KSTACK_FIX), which leaves 7.9 GB more per GPU free than a
# build whose multigrid kernels have such frames. A binary that contains
# HASEN_GRID_SHARE_OP_FIELDS has the fix (the switch came after it), so its default cap is 16000
# (section 9); any other binary keeps 8000.
HAS_KSTACK_FIX=0
if [ "$(grep -c -a -F HASEN_GRID_SHARE_OP_FIELDS "$BIN" || true)" -gt 0 ]; then HAS_KSTACK_FIX=1; fi
if [ "$HAS_KSTACK_FIX" = 1 ]; then DEVICE_MEM_DEFAULT=16000; else DEVICE_MEM_DEFAULT=8000; fi
DEVICE_MEM_MB=${DEVICE_MEM_MB:-$DEVICE_MEM_DEFAULT}
# Grid's allocator keeps freed device blocks for reuse, GRID_ALLOC_NCACHE_LARGE of them for
# blocks of 4 KB to 2 GB (Grid's default 8, range 0..127); the blocks it holds are not counted
# against --device-mem. 64 is the default here for a binary with the kernel-stack fix, which
# has the device memory for it (section 9); any other binary keeps Grid's default (empty).
if [ "$HAS_KSTACK_FIX" = 1 ]; then ALLOC_NCACHE_DEFAULT=64; else ALLOC_NCACHE_DEFAULT=; fi
ALLOC_NCACHE_LARGE=${GRID_ALLOC_NCACHE_LARGE:-$ALLOC_NCACHE_DEFAULT}
GPU_MON_MS=${GPU_MON_MS:-2000}
VERBOSE_MEM_REQ=${INTEGRATOR_VERBOSE_MEM:-0}
CHECKPOINT_ROOT=${CHECKPOINT_ROOT:-${PSCRATCH:+$PSCRATCH/grid_pure_hmc/ckpt}}
if [ -z "${HASEN_GRID_MG_RUNGS+x}" ]; then HASEN_GRID_MG_RUNGS=${E_ROUTES[0]}; fi
if [ -z "${HASEN_GRID_MG_HEATBATH_RUNGS+x}" ]; then HASEN_GRID_MG_HEATBATH_RUNGS=${E_ROUTES[1]}; fi
if [ -z "${HASEN_GRID_MIXED_CG_RUNGS+x}" ]; then HASEN_GRID_MIXED_CG_RUNGS=${E_ROUTES[2]}; fi
if [ -z "${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS+x}" ]; then HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=${E_ROUTES[3]}; fi
MG_SWITCHES=${MG_SWITCHES:-on}
[[ "$MG_SWITCHES" =~ ^(on|off)$ ]] || die "MG_SWITCHES must be on or off, got '$MG_SWITCHES'"
[[ "$N_TRAJ" =~ ^[1-9][0-9]*$ ]] || die "N_TRAJ must be a positive integer, got '$N_TRAJ'"
[ -z "$SEED_REQ" ] || [[ "$SEED_REQ" =~ ^[0-9]+$ ]] || die "HMC_SEED_OFFSET must be a non-negative integer, got '$SEED_REQ'"
[ -z "$RESUME_TRAJ_REQ" ] || [ -n "$RESUME_FROM" ] || die "RESUME_TRAJ=$RESUME_TRAJ_REQ needs RESUME_FROM=<run dir>"
[ -z "$RESUME_TRAJ_REQ" ] || [[ "$RESUME_TRAJ_REQ" =~ ^[0-9]+$ ]] || die "RESUME_TRAJ must be a trajectory number, got '$RESUME_TRAJ_REQ'"
[[ "$TIMEOUT_MIN" =~ ^[1-9][0-9]*$ ]] || die "TIMEOUT_MIN must be a positive integer (minutes), got '$TIMEOUT_MIN'"
[[ "$DEVICE_MEM_MB" =~ ^[1-9][0-9]*$ ]] || die "DEVICE_MEM_MB must be a positive integer (MB), got '$DEVICE_MEM_MB'"
[ -z "$ALLOC_NCACHE_LARGE" ] || { [[ "$ALLOC_NCACHE_LARGE" =~ ^[0-9]+$ ]] && [ "$ALLOC_NCACHE_LARGE" -le 127 ]; } || die "GRID_ALLOC_NCACHE_LARGE must be an integer 0..127, got '$ALLOC_NCACHE_LARGE'"
[[ "$GPU_MON_MS" =~ ^[0-9]+$ ]] || die "GPU_MON_MS must be a non-negative integer (ms), got '$GPU_MON_MS'"
[ -n "$CHECKPOINT_ROOT" ] || die "CHECKPOINT_ROOT is empty and \$PSCRATCH is not set; give CHECKPOINT_ROOT=<absolute dir> or CHECKPOINT_ROOT=rundir"
[ "$CHECKPOINT_ROOT" = rundir ] || [[ "$CHECKPOINT_ROOT" = /* ]] || die "CHECKPOINT_ROOT must be an absolute path or 'rundir', got '$CHECKPOINT_ROOT'"

# Wall-time sanity (warnings only). If the allocation ends first, Slurm kills the step,
# possibly inside a checkpoint write; section 11 then skips that incomplete checkpoint.
if [ -n "$ALLOC_LEFT_MIN" ] && [ "$ALLOC_LEFT_MIN" -lt $(( TIMEOUT_MIN + 2 )) ]; then
  warn "allocation $SLURM_JOB_ID has ${ALLOC_LEFT_MIN} min left, less than TIMEOUT_MIN=${TIMEOUT_MIN}: Slurm, not the timeout, will end this run"
fi
if [ $(( N_TRAJ * 120 + 10 )) -gt "$TIMEOUT_MIN" ]; then
  warn "N_TRAJ=$N_TRAJ at ~120 min per trajectory will not all finish within TIMEOUT_MIN=$TIMEOUT_MIN; completed ones are checkpointed and resumable"
fi

# ---- 3. Environment + loader check -------------------------------------------
# machines/perlmutter.sh pins cray-mpich 9.0.1 + cudatoolkit 12.9 and sets
# LD_LIBRARY_PATH from CRAY_LD_LIBRARY_PATH plus the MPFR lib. Without it the
# binary dies with libcudart.so.13 / libmpfr.so.4, exit 127.
# shellcheck source=/dev/null
source "$REPO/machines/perlmutter.sh" || die "sourcing $REPO/machines/perlmutter.sh failed"
set -u

LDD_OUT=$(ldd "$BIN" 2>&1) || die "ldd failed on $BIN: $LDD_OUT"
N_NOTFOUND=$(printf '%s\n' "$LDD_OUT" | grep -c 'not found' || true)
if [ "$N_NOTFOUND" -ne 0 ]; then
  printf '%s\n' "$LDD_OUT" | grep 'not found' >&2
  die "ldd reports $N_NOTFOUND unresolved librar(y/ies) for $BIN (see the loader notes in machines/perlmutter.sh)"
fi

# ---- 4. Clear every knob this run does not set -----------------------------------
# Same families and the same HASEN_GRID_ / GRID_MG_ exemption as forces48_puregrid.sh /
# smoke16_puregrid.sh (the routes are HASEN_GRID_*; section 8 checks each against the
# binary). A stray variable from the caller's shell would silently change the run.
# Families cleared:
#   HASEN_*                                driver knobs (ladder, levels, rung routes)
#   FORCES_*                               FORCES_ONLY mode: must be OFF for trajectories
#   CKPT_*                                 checkpointer: reset, then set in sections 11-12
#   WCF_*                                  log-det action switches, so their defaults apply
#                                          (WCF_LOGDET_GPU and WCF_LOGDET_DERIV_GPU ON under
#                                          CUDA, WCF_BUFFERS_TRANSIENT off)
#   INTEGRATOR_VERBOSE_MEM                 MemoryManager::Print gate (Integrator.h): s.10
#   STRANGE_EVEN, NO_METROP, IMPORT_CFG    reset; NO_METROP stays unset (Metropolis on
#                                          from the first trajectory, as in production); IMPORT_CFG
#                                          set in section 11 for a fresh start only
while read -r v; do
  unset "$v"
done < <(compgen -e | grep -E '^(HASEN_|FORCES_|CKPT_|WCF_|INTEGRATOR_VERBOSE_MEM$|STRANGE_EVEN$|NO_METROP$|IMPORT_CFG$)' | grep -v -E '^(HASEN_GRID_|GRID_MG_)')

# ---- 5. Physics (the ensemble's action, from section 1) ---------------
# The production values of the ensemble's action (48^3: identical to forces48_puregrid.sh).
# Every value is exported even where a
# default exists, so no params.h / driver default can differ from production.
export LATT=$E_LATT
START_CFG=$E_START                                        # ILDG (6.1 GB at 48^3, 41 GB at 72^3)
START_TRAJ=$E_START_TRAJ                                  # its trajectory number (section 11)
# DIAG_START_CFG / DIAG_START_TRAJ: a FRESH start from another configuration, e.g. a
# chain's ckpoint_lat.<n> with a new HMC_SEED_OFFSET, to continue past a solver failure that a
# resume (RNG restored) would replay. Both or neither; ignored on a resume.
if [ -n "${DIAG_START_CFG:-}${DIAG_START_TRAJ:-}" ]; then
  { [ -n "${DIAG_START_CFG:-}" ] && [[ "${DIAG_START_TRAJ:-}" =~ ^[0-9]+$ ]]; } || die "DIAG_START_CFG and DIAG_START_TRAJ (integer) go together, got '${DIAG_START_CFG:-}' / '${DIAG_START_TRAJ:-}'"
  START_CFG=$(readlink -f "$DIAG_START_CFG") || die "DIAG_START_CFG does not resolve: $DIAG_START_CFG"
  START_TRAJ=$DIAG_START_TRAJ
fi
export BETA=$E_BETA
# U0, the mean-field u0 of the Luscher-Weisz rectangle coefficient -beta/(20 u0^2): the
# driver's own default is 1.0 (tree level), so the ensemble's value is always set.
# Production value:
export U0=$E_U0
export CSW=$E_CSW
export MASS_LIGHT=$E_LIGHT                                 # must equal HASEN_LADDER[0]
export MASS_STRANGE=$E_STRANGE
# STOUT: the ensemble's smearing, equal to the params.h defaults (0.125 / 1); exported to pin it.
export STOUT_RHO=0.125 STOUT_NSMEAR=1
# Strange RHMC, 48^3: the ensemble's own rational approximation (its Chroma input): interval
# [7e-4, 32], degree 15 for the action and the heatbath (error 4.0e-10), degree 12 for the force
# (error 4.6e-8). lo 7e-4 lies below the smeared operator's lambda_min (~3e-3); the largest
# eigenvalue is about 30.5, and the bounds check below stops a run that leaves the interval.
# 72^3: the same with the interval's upper end at 35.
# DIAG_RAT_*: header. RAT_DEGREE_MD=<n> from the caller overrides the force degree.
export RAT_LO=${DIAG_RAT_LO:-7e-4} RAT_HI=${DIAG_RAT_HI:-$E_RAT_HI} RAT_DEGREE=${DIAG_RAT_DEGREE:-15}
export RAT_DEGREE_MD=${RAT_DEGREE_MD:-12}
# Strange bounds check (when the binary has it, see below): every 10th refresh, tolerance 1e-6,
# abort on FAIL. RAT_BOUNDS_CHECK_FREQ=0 turns it off, RAT_BOUNDS_CHECK_ABORT=0 only warns.
export RAT_BOUNDS_CHECK_FREQ=${RAT_BOUNDS_CHECK_FREQ:-10} RAT_BOUNDS_CHECK_TOL=${RAT_BOUNDS_CHECK_TOL:-1e-6} RAT_BOUNDS_CHECK_ABORT=${RAT_BOUNDS_CHECK_ABORT:-1}
RAT_BC_TAG=$RAT_BOUNDS_CHECK_FREQ/$RAT_BOUNDS_CHECK_TOL/$RAT_BOUNDS_CHECK_ABORT
if ! grep -q -a -F RAT_BOUNDS_CHECK_FREQ "$BIN"
then
  echo "WARNING: $BIN predates the strange bounds check: running without it" >&2
  unset RAT_BOUNDS_CHECK_FREQ RAT_BOUNDS_CHECK_TOL RAT_BOUNDS_CHECK_ABORT
  RAT_BC_TAG=none-binary
fi

# ---- 6. Ladder, level layout, integrator (LIVE here) ------------------------------
# Profile c3: 4 ratio rungs PF0..PF3 + bare-det tail at -0.1870, 3-level
# ForceGradient: light rungs + LogDets outer (MDSTEPS=6), strange + tail middle
# (x1), gauge inner (x2).
# LADDER_PROFILE=baseG (the 48^3 default), c3 (above), c2, c1, b6p5 (72^3) or custom. baseG is the
# production
# ladder: -0.2416,-0.2400,-0.2320,-0.2180,-0.1870, tail on the inner (gauge) level,
# MDSTEPS=12, strange level at the driver default.
LADDER_PROFILE=${LADDER_PROFILE:-$E_PROFILE}
# The CUSTOM_LEVEL_* family (header). Detected here, applied in the custom case.
LEVEL_FAMILY=no
[ -z "${CUSTOM_LEVEL_LIGHT:-}${CUSTOM_LEVEL_STRANGE:-}${CUSTOM_LEVEL_TAIL:-}${CUSTOM_LEVEL_GAUGE:-}${CUSTOM_LEVEL_MULT_1:-}${CUSTOM_LEVEL_MULT_2:-}${CUSTOM_LEVEL_MULT_3:-}" ] || LEVEL_FAMILY=yes
[ "$LEVEL_FAMILY" = no ] || [ "$LADDER_PROFILE" = custom ] || die "CUSTOM_LEVEL_* needs LADDER_PROFILE=custom (a named profile carries its own level layout)"
case "$LADDER_PROFILE" in
  c3)
    export HASEN_LADDER=-0.2416,-0.2380,-0.2340,-0.2180,-0.1870
    export HASEN_STRANGE_LEVEL=middle
    export HASEN_STRANGE_INNER_MULT=1
    export HASEN_TAIL_LEVEL=middle
    export MDSTEPS=6                                      # (baseG has 12)
    ;;
  baseG)
    export HASEN_LADDER=-0.2416,-0.2400,-0.2320,-0.2180,-0.1870   # the production baseline
    unset HASEN_STRANGE_LEVEL HASEN_STRANGE_INNER_MULT
    export HASEN_TAIL_LEVEL=inner                         # production
    export MDSTEPS=12                                     # production
    ;;
  b6p5)     # the 72^3x192 ensemble's own ladder and steps
    export HASEN_LADDER=-0.2091,-0.2060,-0.1970,-0.1850,-0.1600
    unset HASEN_STRANGE_LEVEL HASEN_STRANGE_INNER_MULT
    export HASEN_TAIL_LEVEL=inner
    export MDSTEPS=14
    ;;
  # c1 and c2: two other tuned ladders. c1: four masses, three ratio rungs, a heavy bare-det
  # tail at +0.3044 on the light level, 2 levels, MDSTEPS 12. c2: c3's ladder in the 3-level
  # layout with the tail on the gauge level, MDSTEPS 5. The rung routes below assume four ratio
  # rungs: with c1 set HASEN_GRID_MIXED_CG_RUNGS= (empty) and HASEN_GRID_MIXED_CG_HEATBATH_RUNGS=2
  # yourself.
  c1)
    export HASEN_LADDER=-0.2416,-0.2250,-0.1870,0.3044
    unset HASEN_STRANGE_LEVEL HASEN_STRANGE_INNER_MULT
    export HASEN_TAIL_LEVEL=outer
    export MDSTEPS=12
    ;;
  c2)
    export HASEN_LADDER=-0.2416,-0.2380,-0.2340,-0.2180,-0.1870
    export HASEN_STRANGE_LEVEL=middle
    export HASEN_STRANGE_INNER_MULT=1
    export HASEN_TAIL_LEVEL=inner
    export MDSTEPS=5
    ;;
  custom)   # the whole layout from the caller (header). Validated by the driver.
    # The caller passes CUSTOM_* names: every HASEN_* except HASEN_GRID_* is scrubbed from the
    # environment above (section 4 hygiene), so the driver knobs are set only here.
    # Two layout families, exactly one per run. LEVEL_FAMILY=yes is the general
    # level assignment (CUSTOM_LEVEL_* -> driver HASEN_LEVEL_*); the legacy
    # knobs are then never exported, because the driver refuses a run that carries both
    # families, even at their default values (section 6 skips GAUGE_INNER_MULT for the same
    # reason). A binary without the knob names would silently run its default layout, so the
    # family is refused unless the names are in $BIN (the section-8 rule for HASEN_GRID_*).
    [ -n "${CUSTOM_LADDER:-}" ] || die "LADDER_PROFILE=custom needs CUSTOM_LADDER (masses light->heavy, the last is the tail)"
    [[ "${CUSTOM_MDSTEPS:-}" =~ ^[1-9][0-9]*$ ]] || die "LADDER_PROFILE=custom needs CUSTOM_MDSTEPS (positive integer), got '${CUSTOM_MDSTEPS:-}'"
    export HASEN_LADDER=$CUSTOM_LADDER MDSTEPS=$CUSTOM_MDSTEPS
    if [ "$LEVEL_FAMILY" = yes ]; then
      [ -z "${CUSTOM_TAIL_LEVEL:-}${CUSTOM_STRANGE_LEVEL:-}${CUSTOM_STRANGE_INNER_MULT:-}" ] || die "CUSTOM_LEVEL_* and CUSTOM_TAIL_LEVEL / CUSTOM_STRANGE_LEVEL / CUSTOM_STRANGE_INNER_MULT are two layout families; give exactly one"
      [ -z "${DIAG_GAUGE_INNER_MULT:-}${DIAG_STRANGE_INNER_MULT:-}" ] || die "CUSTOM_LEVEL_* carries its own multipliers (CUSTOM_LEVEL_MULT_1/2/3); DIAG_GAUGE_INNER_MULT / DIAG_STRANGE_INNER_MULT are refused with it"
      [ "$(grep -c -a -F HASEN_LEVEL_LIGHT "$BIN" || true)" -gt 0 ] || die "$BIN does not contain HASEN_LEVEL_LIGHT: a binary without the level assignment would silently ignore CUSTOM_LEVEL_*"
      for g in LIGHT STRANGE TAIL GAUGE; do
        v=CUSTOM_LEVEL_$g
        [[ "${!v:-}" =~ ^[0-3]$ ]] || die "$v must be 0..3 (0 = outermost; all four of CUSTOM_LEVEL_LIGHT/STRANGE/TAIL/GAUGE are required), got '${!v:-}'"
        export "HASEN_LEVEL_$g=${!v}"
      done
      for l in 1 2 3; do
        v=CUSTOM_LEVEL_MULT_$l
        [ -z "${!v:-}" ] || [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "$v must be a positive integer, got '${!v}'"
        [ -z "${!v:-}" ] || export "HASEN_LEVEL_MULT_$l=${!v}"
      done
      unset HASEN_TAIL_LEVEL HASEN_STRANGE_LEVEL HASEN_STRANGE_INNER_MULT
      [ -z "${CUSTOM_STRANGE_RUNGS:-}" ] || export HASEN_STRANGE_RUNGS=$CUSTOM_STRANGE_RUNGS
    else
      [[ "${CUSTOM_TAIL_LEVEL:-}" =~ ^(outer|inner|middle)$ ]] || die "LADDER_PROFILE=custom needs CUSTOM_TAIL_LEVEL=outer|inner|middle (or the CUSTOM_LEVEL_* family, header), got '${CUSTOM_TAIL_LEVEL:-}'"
      export HASEN_TAIL_LEVEL=$CUSTOM_TAIL_LEVEL
      if [ -n "${CUSTOM_STRANGE_LEVEL:-}" ]; then
        [ "$CUSTOM_STRANGE_LEVEL" = middle ] || die "CUSTOM_STRANGE_LEVEL must be 'middle' or unset, got '$CUSTOM_STRANGE_LEVEL'"
        export HASEN_STRANGE_LEVEL=middle
        export HASEN_STRANGE_INNER_MULT=${CUSTOM_STRANGE_INNER_MULT:-1}
        [ -z "${CUSTOM_STRANGE_RUNGS:-}" ] || export HASEN_STRANGE_RUNGS=$CUSTOM_STRANGE_RUNGS
      else
        unset HASEN_STRANGE_LEVEL HASEN_STRANGE_INNER_MULT
        [ -z "${CUSTOM_STRANGE_RUNGS:-}" ] || die "CUSTOM_STRANGE_RUNGS needs CUSTOM_STRANGE_LEVEL=middle"
      fi
    fi
    ;;
  *) die "LADDER_PROFILE must be c1, c2, c3, baseG, b6p5 or custom, got $LADDER_PROFILE" ;;
esac
awk -v a="${HASEN_LADDER%%,*}" -v b="$MASS_LIGHT" 'BEGIN { exit !(a + 0 == b + 0) }' || die "the ladder starts at ${HASEN_LADDER%%,*}, the light quark of $ENSEMBLE is $MASS_LIGHT"
# HASEN_STRANGE_RUNGS (ratio rungs moved to the strange level, driver 3-level only) is set by
# the custom profile only (from CUSTOM_STRANGE_RUNGS); a named profile never carries it.
[ "$LADDER_PROFILE" = custom ] || unset HASEN_STRANGE_RUNGS
export MDSTEPS=${DIAG_MDSTEPS:-$MDSTEPS}                        # DIAG_MDSTEPS: diagnostic override of the profile (header)
# Level multipliers (header): the strange one only exists in the 3-level layout.
# With the CUSTOM_LEVEL_* family the multipliers are CUSTOM_LEVEL_MULT_* (custom case
# above) and GAUGE_INNER_MULT is NOT exported: the driver refuses a run with both families. The
# PHYS fingerprint gets an LVL= segment only in that family, so chains started with the legacy
# knobs keep their fingerprint and stay resumable.
if [ -n "${DIAG_STRANGE_INNER_MULT:-}" ]; then
  [ "${HASEN_STRANGE_LEVEL:-}" = middle ] || die "DIAG_STRANGE_INNER_MULT needs the 3-level layout (HASEN_STRANGE_LEVEL=middle)"
  [[ "$DIAG_STRANGE_INNER_MULT" =~ ^[1-4]$ ]] || die "DIAG_STRANGE_INNER_MULT must be 1..4, got '$DIAG_STRANGE_INNER_MULT'"
  export HASEN_STRANGE_INNER_MULT=$DIAG_STRANGE_INNER_MULT
fi
export INTEGRATOR=ForceGradient                           # production integrator
if [ "$LEVEL_FAMILY" = yes ]; then
  unset GAUGE_INNER_MULT
  LEVEL_MULT_TAG=${HASEN_LEVEL_MULT_1:-1},${HASEN_LEVEL_MULT_2:-1},${HASEN_LEVEL_MULT_3:-1}
  LEVEL_PHYS=:LVL=$HASEN_LEVEL_LIGHT/$HASEN_LEVEL_STRANGE/$HASEN_LEVEL_TAIL/$HASEN_LEVEL_GAUGE/$LEVEL_MULT_TAG
else
  GAUGE_INNER_MULT=${DIAG_GAUGE_INNER_MULT:-2}              # production value 2; DIAG_GAUGE_INNER_MULT: override (header)
  [[ "$GAUGE_INNER_MULT" =~ ^[1-4]$ ]] || die "DIAG_GAUGE_INNER_MULT must be 1..4, got '$GAUGE_INNER_MULT'"
  export GAUGE_INNER_MULT
  LEVEL_MULT_TAG=none
  LEVEL_PHYS=
fi
# TRAJL is MANDATORY: the driver exits "FATAL: TRAJL is not set" before the config load.
export TRAJL=${DIAG_TRAJL:-1.0}                       # matches Chroma's tau0 = sqrt(2) (Grid TRAJL = tau0/sqrt(2)). DIAG_TRAJL: override (header)

# ---- 7. Trajectories, seed, tolerances --------------------------------------------
export N_TRAJ
# Seed: HMC_SEED_OFFSET=k shifts the fixed seeds {11..15} (serial) and {16..20}
# (parallel) by k; 0 = the driver's fixed seeds, unshifted (driver RNG block). It is exported
# in section 11: the caller's value on a fresh start, 0 (and irrelevant) on a resume,
# where CheckpointRestore overwrites both RNGs after seeding.
# PRODUCTION tolerances: 1e-11 force / 1e-12 action / 1e-9 strange multishift.
export TUNE_CG_TOL_DERIV=1e-11
export TUNE_CG_TOL_ACTION=1e-12
export TUNE_CG_TOL_STRANGE=${DIAG_TOL_STRANGE:-1e-9}   # DIAG_TOL_STRANGE: diagnostic override (header)
# Metropolis ON: NO_METROP unset (section 4) -> NoMetropolisUntil=0, MetropolisTest=true
# (driver HMCparameters block). NoMetropolisUntil counts from each run's own
# StartTrajectory (HMC.h evolve), so it would restart on every segment: never set it.

# ---- 8. Rung solver routes ----------------------------------------------------------
# HASEN_GRID_MG_RUNGS: these rungs' deriv + action solves use the fp32 three-level
#   Grid multigrid; the lowest listed rung donates the one hierarchy, built lazily at its
#   first solve (driver HASEN_GRID_MG_RUNGS block). 0,1,2 = the production routing (MG 0
#   + shared 1,2).
# HASEN_GRID_MG_HEATBATH_RUNGS, HASEN_GRID_MIXED_CG_RUNGS, HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:
#   MG heatbath on rungs 0,1 (the validated heatbath routing), mixed-precision CG for the
#   remaining CG solves. Their exact semantics are the driver's; here each is only
#   validated as a list of ratio rungs, checked against the binary, and exported.
# A binary that lacks a knob's name ignores it and silently runs Grid CG (a binary built
# without these routes has none of the three heatbath / mixed-CG names). So every non-empty
# HASEN_GRID_* knob must appear as a string in $BIN, or the run is refused; set a knob
# EMPTY to run without that route. Every other HASEN_GRID_* the caller set passes through
# under the same check (a typo'd name is refused), and is recorded in the ENV line.
ROUTE_KNOBS=(HASEN_GRID_MG_RUNGS HASEN_GRID_MG_HEATBATH_RUNGS HASEN_GRID_MIXED_CG_RUNGS HASEN_GRID_MIXED_CG_HEATBATH_RUNGS)
# Ratio rungs of the ladder: N masses -> rungs 0..N-2 (the last mass is the tail); a route may
# only name those (any ladder length, not only the four-rung ladders).
NRUNG=$(( $(printf '%s\n' "$HASEN_LADDER" | tr ',' '\n' | wc -l) - 1 ))
RUNG_RE="^[0-$((NRUNG - 1))](,[0-$((NRUNG - 1))])*$"
for v in "${ROUTE_KNOBS[@]}"; do
  val=${!v:-}
  if [ -n "$val" ]; then
    [[ "$val" =~ $RUNG_RE ]] || die "$v must list ratio rungs 0..$((NRUNG - 1)) of this ladder (PF0..PF$((NRUNG - 1))), got '$val'"
    N_STR=$(grep -c -a -F "$v" "$BIN" || true)
    [ "$N_STR" -gt 0 ] || die "$BIN has no $v support: it would silently run Grid CG on rung(s) $val. Use a binary built with it, or set $v= (empty)."
    export "$v"
  else
    unset "$v"
  fi
done
# One solver route per rung (the driver's rule), checked here before 4 nodes spend
# minutes reading 6.1 GB: deriv/action lists disjoint, heatbath lists disjoint.
overlap() {
  local a=",$1," k out=
  for k in ${2//,/ }; do case "$a" in *",$k,"*) out="$out $k" ;; esac; done
  printf '%s' "$out"
}
OV=$(overlap "${HASEN_GRID_MG_RUNGS:-}" "${HASEN_GRID_MIXED_CG_RUNGS:-}")
[ -z "$OV" ] || die "rung(s)$OV in both HASEN_GRID_MG_RUNGS and HASEN_GRID_MIXED_CG_RUNGS: a rung has ONE solver route"
OV=$(overlap "${HASEN_GRID_MG_HEATBATH_RUNGS:-}" "${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-}")
[ -z "$OV" ] || die "rung(s)$OV in both HASEN_GRID_MG_HEATBATH_RUNGS and HASEN_GRID_MIXED_CG_HEATBATH_RUNGS: a rung has ONE heatbath route"
# ---- production defaults: every validated speed-up ON unless the caller says
# otherwise. Override with VAR=0 for a diagnostic run (HASEN_GRID_BATCH_SMEAR=0 restores the
# per-monomial post-pullback "Force average" lines for kick-size work). A binary that predates a
# switch (no such name in it) runs without it, with a warning, instead of refusing.
for v in HASEN_GRID_FUSED_CLOVER_FORCE HASEN_GRID_DEVICE_CB HASEN_GRID_BATCH_SMEAR HASEN_GRID_IMPORT_SKIP HASEN_GRID_SHARE_FIELDSTRENGTH HASEN_GRID_GPU_CLOVER_INV HASEN_GRID_CLOVER_STENCIL; do
  if [ -z "${!v:-}" ]; then
    if [ "$(grep -c -a -F "$v" "$BIN" || true)" -gt 0 ]; then
      export "$v=1"
    else
      echo "WARNING: $BIN predates $v: running without it" >&2
    fi
  fi
done
# ---- further defaults: ON when the binary has the name and the caller did not set it;
# a binary without the name runs without the switch, silently. Set VAR=0 to turn one off.
#   HASEN_GRID_SHARE_OP_FIELDS  one copy of the links and clover off-diagonal per precision for
#                               all operators: 16^3 bit-identical, 48^3 -5.3% force time at 16000
#   HASEN_GRID_RELIABLE_CG      reliable-update CG for the light mixed-CG solves (driver default
#                               Delta 0.01 = QUDA's 0.1): QUDA's iteration counts, 48^3 -4.2%
#                               force time; agrees to solver tolerance, not bitwise
#   HASEN_GRID_FUSED_OUTER      the force's outer products in one GPU kernel each
#                               (InsertForce4D, FusedCloverForce Accumulate): 48^3 -8.2% force
#                               time, -3.1 GB peak, with the two above on; rounding only (16^3
#                               H and plaquette at 3e-14, 48^3 force lines identical as printed)
#   HASEN_GRID_STRANGE_SINGLE_SHIFTS  the strange force's multishift with single-precision
#                               shift fields (ConjugateGradientMultiShiftSingleShifts): 48^3
#                               3.8 s against 5.3 s per solve, -4.3% trajectory time; every shift
#                               at the same double-precision residual, agrees to solver tolerance
#                               (dH moves by 2e-6 over a trajectory), not bitwise
# The force-time figures above were measured one switch at a time.
for v in HASEN_GRID_SHARE_OP_FIELDS HASEN_GRID_RELIABLE_CG HASEN_GRID_FUSED_OUTER HASEN_GRID_STRANGE_SINGLE_SHIFTS; do
  if [ -z "${!v:-}" ] && [ "$(grep -c -a -F "$v" "$BIN" || true)" -gt 0 ]; then
    export "$v=1"
  fi
done
# ---- the multigrid's faster settings (MG_SWITCHES=on, the default) --------------------------
# They change the path of a multigrid solve, never its tolerance: every solve still ends on the
# same fp64 true residual, forces agree to the printed digits. Against the driver's defaults, over
# whole trajectories: multigrid solves -32% at 48^3x96 on 4 nodes, -62% at 72^3x192 on 27.
#   GRID_MG_GCR_REDUCE=fused   one global sum per GCR step on every level
#   GRID_MG_COARSE_EO=1        level-1 solve, smoother and cycle on the even-odd Schur complement
#   HASEN_GRID_MG_COARSE2_EO_RUNGS  the same for the coarsest level, on the rungs within 0.005 of
#                              the hierarchy's mass: a more accurate coarsest solve costs
#                              iterations at heavier masses. In place of the dense level, so
#                              HASEN_GRID_MG_DENSE_RUNGS and _DENSE_HEATBATH_RUNGS are empty
#   GRID_MG_COARSE2_CA=1       the coarsest solve with one global sum per cycle
#   GRID_MG_COARSE_HALF=1, GRID_MG_HALF_BASIS=1  level-1 matrix and basis in 16-bit storage
#   GRID_MG_OUTER_FP32=1       outer cycles in fp32 between fp64 residuals
#   GRID_INNER_PRODUCT_LANES=1 fp32 inner products with one thread per SIMD lane
#   HASEN_GRID_REUSE_SOLUTION=1  the solve that the action and the first (last) force share is
#                              done once
#   HASEN_GRID_MG_SMOOTHER_FULL_RUNGS  a stronger fine smoother while the setup is fresh, on the
#                              rungs above the hierarchy's mass by at most 0.025. It pays at 0.024
#                              and triples the iterations at 0.055
#   GRID_MG_BLOCK2=3.3.3.3     72^3 only: the coarsest lattice needs even extents
# A binary without the last of these switches runs on the driver's defaults, with a warning.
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
  if [ "$MG_ON" = on ] && [ "$(grep -c -a -F HASEN_GRID_MG_SMOOTHER_FULL_GROWTH "$BIN" || true)" -eq 0 ]; then
    echo "WARNING: $BIN predates the multigrid's faster settings: running without them" >&2
    MG_ON=no-binary
  fi
fi
MG_DEFAULTS=()
if [ "$MG_ON" = on ]; then
  MG_DEFAULTS+=(GRID_MG_GCR_REDUCE=fused GRID_MG_COARSE_EO=1 GRID_MG_COARSE2_CA=1 GRID_MG_COARSE_HALF=1
    GRID_MG_HALF_BASIS=1 GRID_MG_OUTER_FP32=1 GRID_INNER_PRODUCT_LANES=1 HASEN_GRID_REUSE_SOLUTION=1
    HASEN_GRID_MG_COARSE2_EO_RUNGS="$(mg_rungs_near 0.005 1)"
    HASEN_GRID_MG_SMOOTHER_FULL_RUNGS="$(mg_rungs_near 0.025 0)")
  [ -z "$E_BLOCK2" ] || MG_DEFAULTS+=(GRID_MG_BLOCK2="$E_BLOCK2")
fi
if [ "$MG_ON" = on ] || { [ "$MG_ON" != none ] && [ "$E_DENSE" = no ]; }; then
  MG_DEFAULTS+=(HASEN_GRID_MG_DENSE_RUNGS= HASEN_GRID_MG_DENSE_HEATBATH_RUNGS=)
fi
for kv in ${MG_DEFAULTS[@]+"${MG_DEFAULTS[@]}"}; do
  v=${kv%%=*}
  [ -n "${!v+x}" ] || export "$kv"      # the caller's value stands, an empty one included
done
HASEN_GRID_EXTRA=
while read -r v; do
  [ -n "$v" ] || continue
  HASEN_GRID_EXTRA="$HASEN_GRID_EXTRA$v=${!v} "
  if [ "${!v}" = 0 ]; then continue; fi   # an explicit off is harmless for a binary without the switch
  N_STR=$(grep -c -a -F "$v" "$BIN" || true)
  [ "$N_STR" -gt 0 ] || die "$v is set but $BIN does not contain that name (typo, or an older binary); unset it"
done < <(compgen -e | grep '^HASEN_GRID_' | grep -v -x -E 'HASEN_GRID_(MG_RUNGS|MG_HEATBATH_RUNGS|MIXED_CG_RUNGS|MIXED_CG_HEATBATH_RUNGS)')
GRID_MG_ENV=$(compgen -e | grep -E '^(GRID_MG_|HASEN_GRID_FUSED|GRID_INNER_PRODUCT_LANES$)' | while read -r v; do printf '%s=%s ' "$v" "${!v}"; done)

# ---- 9. MPI / comms / threads -------------------------------------------------------
# The comms flag set of forces48_puregrid.sh. NOT
# --shm-mpi 1 --comms-sequential: those inflate Grid's clover solve 5.16x.
# MPICH GPU IPC + GPU-direct RDMA ON by default: 9-35% faster per force piece, forces
# identical, no hang under the select_gpu + --gpu-bind=none model. Caller-overridable (=0).
# NIC policy GPU (the NIC nearest each rank's GPU; the default BLOCK policy cut GPU-direct
# halo bandwidth from 129 to 109 GB/s), live here: 4 nodes, inter-node halos.
export SLURM_CPU_BIND=cores
export MPICH_GPU_SUPPORT_ENABLED=1
export MPICH_GPU_IPC_ENABLED=${MPICH_GPU_IPC_ENABLED:-1} MPICH_RDMA_ENABLED_CUDA=${MPICH_RDMA_ENABLED_CUDA:-1}
export MPICH_GPU_EAGER_REGISTER_HOST_MEM=${MPICH_GPU_EAGER_REGISTER_HOST_MEM:-0} MPICH_GPU_NO_ASYNC_MEMCPY=${MPICH_GPU_NO_ASYNC_MEMCPY:-0}
export MPICH_OFI_NIC_POLICY=GPU
export OMP_NUM_THREADS=8
# 1.2.2.4, the production 48^3 split: local 48.24.24.24. 72^3x192 on 3.3.3.4: local 24.24.24.48,
# the same number of sites per GPU. The red-black grid needs the y, z and t extents of a rank
# divisible by 4 (fp32 SIMD layout 1.2.2.2).
MPI_GEOM=$E_MPI_GEOM
NODES=$E_NODES
NTASKS=$E_NTASKS
# --device-mem caps Grid's device lattice cache; fields beyond it are evicted to host, so a
# too-small cap costs time and a too-large one OOMs. 8000 is the SAFE default for any ladder,
# not a measured need.
# Measured on the baseG ladder, 48^3 TRAJL 1.0 on 40 GB: the cache fills, peak ~ peak(8000) + (cap - 8000);
# 8000 -> 30.6 GB peak; 16000 -> 37.8 GB, MD
# wall -8%, dH bit-exact; 20000 OOMs. Tune DEVICE_MEM_MB only for a chosen setup's final runs,
# from its own peak at 8000 (gpu_mem_peak.txt), keeping >= 5 GB free. Binaries with the
# kernel-stack fix (HAS_KSTACK_FIX=1, section 2) default to
# 16000: 48^3 baseG force time -11.9%, peak 28.7 GB, 12.2 GB free on 40 GB cards.
# GRID_ALLOC_NCACHE_LARGE (section 2), measured on the W170L12 ladder at cap 16000, one 48^3
# trajectory on 40 GB cards, results identical in all three: Grid's default 8 -> 1,061 s, peak
# 28.4 GB; 64 -> 993 s, peak 33.1 GB (7.8 GB free); 127 -> 962 s, peak 37.3 GB (3.7 GB free).
# The time saved is device allocations (about 2 ms each) that a kept block avoids. Raise it or
# the cap only while >= 5 GB stays free.
# With both, and the multigrid's faster settings: 72^3x192 on 27 nodes, cap 12000 -> 16000: 137 s
# less per trajectory of 1,541, peak 32.0 -> 34.3 GB. 48^3, 16000 -> 18000: 7 s less of 761, peak
# 33.4 -> 35.1 GB, so 16000 stays.
if [ -n "$ALLOC_NCACHE_LARGE" ]; then export GRID_ALLOC_NCACHE_LARGE=$ALLOC_NCACHE_LARGE; fi
GRID_ARGS=(--grid "$LATT" --mpi "$MPI_GEOM" --accelerator-threads 8 --shm 2048 --shm-mpi 0 --comms-overlap --device-mem "$DEVICE_MEM_MB")
read -r -a GRID_EXTRA_WORDS <<< "${GRID_EXTRA_ARGS:-}"
GRID_ARGS+=("${GRID_EXTRA_WORDS[@]}")

# ---- 10. Device-memory reporting ------------------------------------------------------
# INTEGRATOR_VERBOSE_MEM=1 enables Integrator.h's MemoryManager::Print around every force
# evaluation (Integrator.h update_P and S). LIVE in a trajectory run, and each print ends
# in cudaMemGetInfo, a device sync: such a run is a memory probe, not a timing to quote.
# Hence OFF by default here (forces48_puregrid.sh defaults it on because it is inert in
# FORCES_ONLY). The nvidia-smi sampler (GPU_MON_MS) costs nothing on the GPU streams.
case "$VERBOSE_MEM_REQ" in
  ''|0) VERBOSE_MEM=off ;;
  *)    export INTEGRATOR_VERBOSE_MEM=1; VERBOSE_MEM=on ;;
esac

# ---- 11. Start: fresh from START_CFG, or RESUME from a checkpoint -----------------------
# The driver's checkpointer (driver "Checkpointer (config I/O)" block) is Grid's
# ILDGHmcCheckpointer, switched on by CKPT_DIR:
#   CKPT_DIR=<dir>         prefixes <dir>/ckpoint_lat, <dir>/ckpoint_lat_smr, <dir>/ckpoint_rng
#                          (the string is used verbatim, so an absolute path works);
#                          format IEEE64BIG; saveSmeared = false HARD-CODED (no env knob;
#                          Grid would write ckpoint_lat_smr.<n> if it were true). The smeared
#                          links are a deterministic function of the thin ones (stout 0.125 x1),
#                          so a restart needs only ckpoint_lat + ckpoint_rng.
#   CKPT_INTERVAL=<n>      save every n-th trajectory (default 1; set to 1 here).
#   CKPT_START_TRAJ=<n>    numbering offset of a FRESH start from IMPORT_CFG.
#   CKPT_RESUME_TRAJ=<n>   Ckpt->CheckpointRestore(n, Umu, sRNG, pRNG): reads the gauge field
#                          from <CKPT_DIR>/ckpoint_lat.<n> and BOTH RNGs (serial + parallel)
#                          from <CKPT_DIR>/ckpoint_rng.<n>, overwriting the seeded state;
#                          IMPORT_CFG is ignored; StartTrajectory := n. Needs CKPT_DIR (FATAL
#                          otherwise). The read and the write share ONE directory prefix.
# HMC.h evolve runs traj = StartTrajectory .. StartTrajectory+N_TRAJ-1 and calls every
# observable's TrajectoryComplete(traj+1) after the Metropolis step, ACCEPT OR REJECT (a
# reject re-saves the unchanged gauge field with the advanced RNG: the stream stays
# continuous). The checkpointer is the last observable, after FORCES / Plaquette /
# Polyakov: "Written BINARY RNG <dir>/ckpoint_rng.<n>" then "Written ILDG Configuration
# on <dir>/ckpoint_lat.<n>". Both lines print the RNG's checksums (Grid reuses the
# variables); the gauge file's own SciDAC checksum + plaquette are verified on read.
# HMCparameters "Starting type : ColdStart" in the banner is cosmetic: Grid's HMC
# (HMC.h evolve) never reads it; the driver's gauge-field block decides the start.
# Numbering: fresh CKPT_START_TRAJ=2000 -> "-- # Trajectory = 2000", files and
# "Plaquette: [ 2001 ]" .. 2000+N_TRAJ, continuing the trajectory number of cfg_2000
# itself. Resume from n -> n+1 .. n+N_TRAJ.
# The driver HAS an RNG restart, so no IMPORT_CFG + new-seed fallback is needed: a resume
# continues the same random stream. It is the same Markov chain up to solver tolerance, not
# bitwise: the Grid-MG hierarchy is rebuilt from scratch at the resumed run's first solve,
# where an unbroken run carries it over (GRID_MG_SEED reseeds each build, so the HMC RNG
# stream itself is untouched). Validate with plaquette + H continuity, never bits.
# Writer: the multi-rank ILDG write needs the boss-node guard in IldgWriter::
# writeLimeIldgLFN (only the boss rank, which holds the LIME writer, writes the LFN record;
# without the guard the other ranks segfault); this tree carries it (Grid/parallelIO/IldgIO.h).
# A build without the guard leaves a ~3.7 KB ckpoint_lat stub and exits 139/143 right after
# "Written BINARY RNG"; section 17 flags that.
V=1
for x in ${LATT//./ }; do V=$(( V * x )); done
LAT_MIN=$(( V * 4 * 9 * 16 ))     # ILDG payload: 4 links x 3x3 complex x 16 B (IEEE64BIG)
RNG_MIN=$(( 104 * (V + 1) ))      # RNG_SITMO (Grid's default RNG): 13 x uint64 per site
                                  # (Lattice_rng.h RngStateCount) + the serial RNG. The
                                  # 48^3x96 ckpoint_rng is exactly this (1,104,150,632 B).
# Physics fingerprint: a resume must continue the same action and integrator. The force degree
# appears (RATMD) only when it differs from the action degree, so that a chain made with one
# degree for both keeps the fingerprint it was started with.
RATMD_PHYS=
[ "$RAT_DEGREE_MD" = "$RAT_DEGREE" ] || RATMD_PHYS=:RATMD=$RAT_DEGREE_MD
PHYS="$LATT:$HASEN_LADDER:$MASS_LIGHT:$MASS_STRANGE:$CSW:$BETA:$U0:$STOUT_RHO/$STOUT_NSMEAR:$RAT_LO/$RAT_HI/$RAT_DEGREE:$INTEGRATOR:$MDSTEPS:${GAUGE_INNER_MULT:-none}:$TRAJL:${HASEN_STRANGE_LEVEL:-default}/${HASEN_STRANGE_INNER_MULT:-default}/${HASEN_TAIL_LEVEL:-none}:$TUNE_CG_TOL_DERIV/$TUNE_CG_TOL_ACTION/$TUNE_CG_TOL_STRANGE$RATMD_PHYS${TUNE_CG_TOL_STRANGE_MD:+:TOLMD=$TUNE_CG_TOL_STRANGE_MD}$LEVEL_PHYS"

PREV= PREV_LOG= PREV_ENV= PREV_LAT= PREV_RNG= PREV_RNG_CSUM= PREV_PLAQ= RESUME_N=
prev_field() { printf '%s\n' "$PREV_ENV" | tr ' ' '\n' | sed -n "s/^$1=//p" | head -1; }

if [ -z "$RESUME_FROM" ]; then
  MODE=fresh
  [ -f "$START_CFG" ] || die "starting configuration not found: $START_CFG"
  export IMPORT_CFG=$START_CFG
  export CKPT_START_TRAJ=$START_TRAJ
  export HMC_SEED_OFFSET=${SEED_REQ:-0}
  SEED_TAG=$HMC_SEED_OFFSET
  START_TAG=$(basename "$START_CFG")
  IMPORT_TAG=$START_TAG
  [ -z "${DIAG_START_CFG:-}" ] || IMPORT_TAG=$START_CFG   # full path: a ckpoint_lat.<n> name alone does not say which chain
  CHAIN=${DATE_TAG}_${RUN}
  SEGMENT=1
else
  MODE=resume
  # (a) RESUME_FROM must be a finished run of THIS launcher (its ENV line + ckpt link).
  PREV=$(readlink -f "$RESUME_FROM") || die "RESUME_FROM does not resolve: $RESUME_FROM"
  [ -d "$PREV" ] || die "RESUME_FROM is not a directory: $RESUME_FROM"
  PREV_LOG=$PREV/hmc.log
  [ -f "$PREV_LOG" ] || die "no hmc.log in $PREV"
  PREV_ENV=$(head -1 "$PREV_LOG")
  case "$PREV_ENV" in
    "ENV TRAJ48_PUREGRID "*) ;;
    *) die "$PREV is not a traj48_puregrid.sh run (line 1 of its hmc.log is not 'ENV TRAJ48_PUREGRID ...')" ;;
  esac
  PREV_PHYS=$(prev_field PHYS)
  # RESUME_CROSS_PHYS=1 (diagnostic): take another chain's configuration AND RNG state
  # into a different action, to replay that chain's next trajectory under it (e.g. the baseline
  # ladder on another ladder's saved state). Starts a new chain; the ENV line keeps both PHYS and RESUME_FROM.
  if [ "${RESUME_CROSS_PHYS:-0}" = 1 ]; then
    [ "$PREV_PHYS" = "$PHYS" ] || warn "RESUME_CROSS_PHYS=1: physics differs from $PREV (theirs '$PREV_PHYS'); a diagnostic replay, not a continuation of that chain"
  else
    [ "$PREV_PHYS" = "$PHYS" ] || die "physics of $PREV differs from this launcher's; a resume must continue the same action and integrator. Theirs: '$PREV_PHYS'. Ours: '$PHYS'. Start a new chain instead (or RESUME_CROSS_PHYS=1 for a diagnostic replay, header)."
  fi
  grep -q -a -E '^exit=' "$PREV_LOG" || warn "$PREV_LOG has no exit= line: that run may still be running (its launcher appends exit= when srun returns)"
  PREV_CKPT=$(readlink -f "$PREV/ckpt" || true)
  { [ -n "$PREV_CKPT" ] && [ -d "$PREV_CKPT" ]; } || die "checkpoint directory of $PREV is missing ($PREV/ckpt -> '${PREV_CKPT:-?}'); purged from \$PSCRATCH? see $PREV/CKPT_LOCATION.txt"
  # (b) The last complete checkpoint = the highest n with BOTH Written lines in its log;
  #     a trajectory killed during the write (timeout, allocation end) has at most one.
  COMPLETE=$(complete_ckpts "$PREV_LOG")
  if [ -z "$COMPLETE" ]; then
    HINT=
    [ "$(prev_field MODE)" = resume ] && HINT="; it resumed from $(prev_field RESUME_FROM) trajectory $(prev_field CKPT_RESUME_TRAJ), resume from that run instead"
    die "$PREV wrote no complete checkpoint (no trajectory with both 'Written BINARY RNG' and 'Written ILDG Configuration' lines)$HINT"
  fi
  if [ -n "$RESUME_TRAJ_REQ" ]; then
    printf '%s\n' "$COMPLETE" | grep -q -x -F "$RESUME_TRAJ_REQ" || die "RESUME_TRAJ=$RESUME_TRAJ_REQ is not a complete checkpoint of $PREV; complete: $(printf '%s ' $COMPLETE)"
    RESUME_N=$RESUME_TRAJ_REQ
  else
    RESUME_N=$(printf '%s\n' "$COMPLETE" | tail -1)
  fi
  # (c) Both files present and at least their payload size (a truncated or stub file is
  #     refused here rather than by a GRID_ASSERT on 16 ranks after a 6.1 GB read).
  PREV_LAT=$PREV_CKPT/ckpoint_lat.$RESUME_N
  PREV_RNG=$PREV_CKPT/ckpoint_rng.$RESUME_N
  { [ -f "$PREV_LAT" ] && [ -f "$PREV_RNG" ]; } || die "checkpoint $RESUME_N of $PREV is logged as written but a file is missing: $PREV_LAT / $PREV_RNG"
  LAT_SIZE=$(stat -L -c %s "$PREV_LAT")
  RNG_SIZE=$(stat -L -c %s "$PREV_RNG")
  [ "$LAT_SIZE" -ge "$LAT_MIN" ] || die "$PREV_LAT is $LAT_SIZE B, below the ILDG payload $LAT_MIN B: truncated"
  [ "$RNG_SIZE" -ge "$RNG_MIN" ] || die "$PREV_RNG is $RNG_SIZE B, below the RNG state size $RNG_MIN B: truncated"
  PREV_RNG_CSUM=$(grep -a -F 'Written BINARY RNG ' "$PREV_LOG" | grep -a -F "/ckpoint_rng.$RESUME_N checksum " | tail -1 | awk '{print $NF}')
  PREV_PLAQ=$(grep -a -F "Plaquette: [ $RESUME_N ] " "$PREV_LOG" | head -1 | awk '{print $NF}')
  PREV_SHA=$(prev_field BIN_SHA256)
  [ "$PREV_SHA" = "$BIN_SHA256" ] || warn "binary differs from the run being resumed (sha256 ${PREV_SHA:0:12} -> ${BIN_SHA256:0:12}); the ENV line records both"
  [ -z "$SEED_REQ" ] || [ "$SEED_REQ" = 0 ] || warn "HMC_SEED_OFFSET=$SEED_REQ is ignored on a resume: both RNGs are restored from ckpoint_rng.$RESUME_N"
  export CKPT_RESUME_TRAJ=$RESUME_N
  unset IMPORT_CFG CKPT_START_TRAJ
  export HMC_SEED_OFFSET=0
  SEED_TAG=restored
  START_TAG=ckpt:$RESUME_N
  IMPORT_TAG=none
  if [ "${RESUME_CROSS_PHYS:-0}" = 1 ]; then
    CHAIN=${DATE_TAG}_${RUN}
    SEGMENT=1
  else
    CHAIN=$(prev_field CHAIN)
    CHAIN=${CHAIN:-$(basename "$PREV")}
    PREV_SEG=$(prev_field SEGMENT)
    [[ "$PREV_SEG" =~ ^[0-9]+$ ]] || PREV_SEG=1
    SEGMENT=$(( PREV_SEG + 1 ))
  fi
fi

# ---- 12. Run directory + checkpoint directory (refuse to overwrite) ----------------------
# Checkpoints go to $PSCRATCH by default, linked from the run dir as <rundir>/ckpt:
#   - 6.1 GB gauge + 1.1 GB RNG = 7.2 GB per trajectory (ckpoint_lat 6,115,299,576 B and
#     ckpoint_rng 1,104,150,632 B at 48^3x96; 48.7 GB together at 72^3x192);
#     144 GB for a 20-trajectory chain, against CFS's shared space and file-count quotas.
#   - NERSC guidance puts active job checkpoints on $SCRATCH;
#     Lustre also takes the 16-rank MPI-IO write.
#   - Run output (hmc.log, the ENV line, the link) stays under runs/ on CFS as usual.
#   $PSCRATCH is NOT backed up and purges files idle ~8 weeks: a configuration that must
#   be kept is copied to CFS or HPSS by hand. CKPT_LOCATION.txt in the run dir says so.
#   CHECKPOINT_ROOT=rundir keeps them on CFS in <rundir>/ckpt.
# Each run gets its OWN checkpoint directory, also on a resume. The driver reads the
# resume point from its CKPT_DIR (one prefix for read and write), so the resumed run's
# directory gets two symlinks, ckpoint_{lat,rng}.<n> -> the previous run's files (Grid
# opens them by path: check_filename is an ifstream, the reads are MPI-IO/fopen). So
# nothing is ever written into another run's directory, a replay (RESUME_TRAJ) cannot
# overwrite the trajectories it replays, and a failed resume is re-run without cleaning
# anything up.
RUN_DIR=$BASE/runs/${DATE_TAG}_${RUN}
[ -e "$RUN_DIR" ] && die "run directory already exists, refusing to overwrite: $RUN_DIR"
if [ "$CHECKPOINT_ROOT" = rundir ]; then
  CKPT_PHYS=$RUN_DIR/ckpt
else
  CKPT_PHYS=$CHECKPOINT_ROOT/${DATE_TAG}_${RUN}
  [ -e "$CKPT_PHYS" ] && die "checkpoint directory already exists, refusing to overwrite: $CKPT_PHYS"
fi
case "$CKPT_PHYS" in
  /pscratch/*)   CKPT_FS=pscratch ;;
  /global/cfs/*) CKPT_FS=cfs ;;
  *)             CKPT_FS=other ;;
esac
mkdir "$RUN_DIR" || die "cannot create $RUN_DIR"
LOG=$RUN_DIR/hmc.log
if [ "$CHECKPOINT_ROOT" = rundir ]; then
  mkdir "$CKPT_PHYS" || die "cannot create $CKPT_PHYS"
else
  mkdir -p "$CHECKPOINT_ROOT" || die "cannot create $CHECKPOINT_ROOT"
  mkdir "$CKPT_PHYS" || die "cannot create $CKPT_PHYS"
  ln -s "$CKPT_PHYS" "$RUN_DIR/ckpt" || die "cannot link $RUN_DIR/ckpt -> $CKPT_PHYS"
fi
printf 'Run directory: %s\n' "$RUN_DIR" > "$CKPT_PHYS/RUN_DIR.txt"
if [ "$MODE" = resume ]; then
  RESUME_LAT=$(readlink -f "$PREV_LAT")
  RESUME_RNG=$(readlink -f "$PREV_RNG")
  ln -s "$RESUME_LAT" "$CKPT_PHYS/ckpoint_lat.$RESUME_N" || die "cannot link the resume gauge file into $CKPT_PHYS"
  ln -s "$RESUME_RNG" "$CKPT_PHYS/ckpoint_rng.$RESUME_N" || die "cannot link the resume RNG file into $CKPT_PHYS"
else
  RESUME_LAT=none
fi
export CKPT_DIR=$CKPT_PHYS
export CKPT_INTERVAL=1
{
  printf 'Checkpoints of this run: %s (filesystem: %s)\n' "$CKPT_PHYS" "$CKPT_FS"
  printf 'Driver CKPT_DIR=%s CKPT_INTERVAL=1: after EVERY trajectory (accept or reject) ckpoint_lat.<n> (ILDG IEEE64BIG, %s GB) and ckpoint_rng.<n> (serial + parallel RNG, %s GB).\n' "$CKPT_PHYS" \
    "$(awk -v b="$LAT_MIN" 'BEGIN { printf "%.1f", b / 1e9 }')" "$(awk -v b="$RNG_MIN" 'BEGIN { printf "%.1f", b / 1e9 }')"
  printf 'A checkpoint is complete when hmc.log has both its "Written BINARY RNG" and "Written ILDG Configuration on" lines.\n'
  if [ "$MODE" = resume ]; then
    printf 'Resumed from %s trajectory %s: ckpoint_lat.%s -> %s, ckpoint_rng.%s -> %s (symlinks).\n' "$PREV" "$RESUME_N" "$RESUME_N" "$RESUME_LAT" "$RESUME_N" "$RESUME_RNG"
  fi
  if [ "$CKPT_FS" = pscratch ]; then
    printf '$PSCRATCH is not backed up and purges files idle ~8 weeks: copy any configuration that must be kept to CFS or HPSS.\n'
  fi
} > "$RUN_DIR/CKPT_LOCATION.txt"

# ---- 13. select_gpu (+ gpu_mon) wrappers + srun step shape ------------------------------
# 1:1 local rank -> GPU + NUMA domain. It needs --gpu-bind=none: --gpu-bind=closest
# breaks CUDA IPC and hangs. --cpus-per-task=32 with
# --cpu-bind=cores puts local rank i on NUMA domain i (4 tasks own each node).
SELECT_GPU=$RUN_DIR/select_gpu
printf '%s\n' \
  '#!/bin/bash' \
  '# 1:1 local rank -> GPU + NUMA binding' \
  'export GPU=$SLURM_LOCALID' \
  'export NUMA=$SLURM_LOCALID' \
  'export CUDA_VISIBLE_DEVICES=$GPU' \
  'exec numactl -m $NUMA -N $NUMA "$@"' > "$SELECT_GPU"
chmod +x "$SELECT_GPU"

LAUNCH_PREFIX=${LAUNCH_PREFIX:-}
read -r -a LAUNCH_PREFIX_WORDS <<< "$LAUNCH_PREFIX"
LAUNCH=("$SELECT_GPU" "${LAUNCH_PREFIX_WORDS[@]}" "$BIN" "${GRID_ARGS[@]}")
if [ "$GPU_MON_MS" -gt 0 ]; then
  # Runs inside the main step (no second srun): nvidia-smi ignores CUDA_VISIBLE_DEVICES
  # and sees the step's four GPUs per node. Backgrounded with its own timeout as a
  # backstop; slurmstepd kills it when the step ends. Then exec's select_gpu unchanged.
  GPU_MON=$RUN_DIR/gpu_mon
  {
    printf '%s\n' '#!/bin/bash' \
      '# nvidia-smi memory sampler on local rank 0 of each node; written by traj48_puregrid.sh' \
      'if [ "${SLURM_LOCALID:-}" = 0 ]; then'
    printf '  timeout -k 10s %sm nvidia-smi --query-gpu=timestamp,index,pci.bus_id,memory.used,memory.total --format=csv,noheader,nounits -lms %s > "%s/gpu_mem.${SLURMD_NODENAME:-$(hostname)}.csv" 2>&1 < /dev/null &\n' "$(( TIMEOUT_MIN + 5 ))" "$GPU_MON_MS" "$RUN_DIR"
    printf '%s\n' 'fi' 'exec "$@"'
  } > "$GPU_MON"
  chmod +x "$GPU_MON"
  LAUNCH=("$GPU_MON" "${LAUNCH[@]}")
fi

# --export=ALL passes this whole environment to every rank (an --export without
# ALL strips it: the ~10 s exit-1 "shell variable" failure).
SRUN=(srun --jobid="$SLURM_JOB_ID" -N "$NODES" -n "$NTASKS" --ntasks-per-node=4
      --gpus-per-task=1 --cpus-per-task=32 --cpu-bind=cores --gpu-bind=none
      --export=ALL --chdir="$RUN_DIR" ${SRUN_EXTRA:+$SRUN_EXTRA})

# ---- 14. Gated NUMA binding -----------------------------------------------------------
# HARD GATE, not a print: a mis-bound rank makes select_gpu abort. Runs exactly
# what select_gpu will run on every one of the 16 ranks (numactl -m i -N i).
if ! "${SRUN[@]}" "$SELECT_GPU" true; then
  die "NUMA gate failed: a local rank cannot bind its own NUMA domain; select_gpu would fail. Nothing was run (rundir $RUN_DIR)."
fi
"${SRUN[@]}" --label "$SELECT_GPU" numactl --show 2>&1 | grep -E 'nodebind' > "$RUN_DIR/numa_binding.txt"

# ---- 15. Provenance: ENV line = line 1 of the log ---------------------------------------
# Grid embeds its configure-time GITHASH ("<sha>: (<refs>) [uncommited changes]").
GRID_HASH_LINE=$(strings -a "$BIN" | grep -m1 -E '^[0-9a-f]{40}: ' || true)
GRID_SHA=${GRID_HASH_LINE:0:40}
GRID_SHA=${GRID_SHA:-unknown}
case "$GRID_HASH_LINE" in *uncommit*) GRID_DIRTY=yes ;; *) GRID_DIRTY=no ;; esac
# Fields parsed by a later RESUME (MODE CHAIN SEGMENT PHYS BIN_SHA256 RESUME_FROM
# CKPT_RESUME_TRAJ) carry no spaces; quoted fields come last.
ENV_KV=(
  "RUN=$RUN" "JOBID=$SLURM_JOB_ID" "MODE=$MODE" "CHAIN=$CHAIN" "SEGMENT=$SEGMENT"
  "START=$START_TAG" "N_TRAJ=$N_TRAJ" "SEED=$SEED_TAG" "METROP=on"
  "BIN=$(basename "$BIN")" "BIN_SHA256=$BIN_SHA256" "GRID_SHA=$GRID_SHA" "GRID_DIRTY=$GRID_DIRTY"
  "IMPORT_CFG=$IMPORT_TAG" "CKPT_START_TRAJ=${CKPT_START_TRAJ:-none}"
  "CKPT_RESUME_TRAJ=${CKPT_RESUME_TRAJ:-none}" "RESUME_FROM=${PREV:-none}" "RESUME_LAT=$RESUME_LAT"
  "RESUME_RNG_CSUM=${PREV_RNG_CSUM:-none}" "RESUME_PLAQ=${PREV_PLAQ:-none}"
  "CKPT_DIR=$CKPT_DIR" "CKPT_FS=$CKPT_FS" "CKPT_INTERVAL=$CKPT_INTERVAL" "SMEARED_CKPT=no"
  "ENSEMBLE=$ENSEMBLE" "LATT=$LATT" "MPI=$MPI_GEOM" "NODES=$NODES" "NTASKS=$NTASKS"
  "LADDER=$HASEN_LADDER" "STRANGE_LEVEL=${HASEN_STRANGE_LEVEL:-default}" "STRANGE_INNER_MULT=${HASEN_STRANGE_INNER_MULT:-default}"
  "TAIL_LEVEL=${HASEN_TAIL_LEVEL:-none}" "STRANGE_RUNGS=${HASEN_STRANGE_RUNGS:-none}" "LADDER_PROFILE=$LADDER_PROFILE"
  "INTEGRATOR=$INTEGRATOR" "MDSTEPS=$MDSTEPS" "GAUGE_INNER_MULT=${GAUGE_INNER_MULT:-none}"
  "LEVEL_LIGHT=${HASEN_LEVEL_LIGHT:-none}" "LEVEL_STRANGE=${HASEN_LEVEL_STRANGE:-none}" "LEVEL_TAIL=${HASEN_LEVEL_TAIL:-none}"
  "LEVEL_GAUGE=${HASEN_LEVEL_GAUGE:-none}" "LEVEL_MULT=$LEVEL_MULT_TAG"
  "TRAJL=$TRAJL" "MASS_LIGHT=$MASS_LIGHT" "MASS_STRANGE=$MASS_STRANGE" "CSW=$CSW" "BETA=$BETA" "U0=$U0"
  "STOUT_RHO=$STOUT_RHO" "STOUT_NSMEAR=$STOUT_NSMEAR" "RAT=$RAT_LO/$RAT_HI/$RAT_DEGREE"
  "RAT_DEGREE_MD=${RAT_DEGREE_MD:-$RAT_DEGREE}" "TOL_STRANGE_MD=${TUNE_CG_TOL_STRANGE_MD:-$TUNE_CG_TOL_STRANGE}" "RAT_BOUNDS_CHECK=$RAT_BC_TAG"
  "TOL_DRV=$TUNE_CG_TOL_DERIV" "TOL_ACT=$TUNE_CG_TOL_ACTION" "TOL_STRANGE=$TUNE_CG_TOL_STRANGE"
  "GRID_MG_RUNGS=${HASEN_GRID_MG_RUNGS:-none}" "GRID_MG_HEATBATH_RUNGS=${HASEN_GRID_MG_HEATBATH_RUNGS:-none}"
  "GRID_MIXED_CG_RUNGS=${HASEN_GRID_MIXED_CG_RUNGS:-none}" "GRID_MIXED_CG_HEATBATH_RUNGS=${HASEN_GRID_MIXED_CG_HEATBATH_RUNGS:-none}"
  "MG_SWITCHES=$MG_ON" "MPICH_IPC=$MPICH_GPU_IPC_ENABLED" "MPICH_RDMA=$MPICH_RDMA_ENABLED_CUDA"
  "MPICH_NIC=$MPICH_OFI_NIC_POLICY" "OMP=$OMP_NUM_THREADS" "DEVICE_MEM_MB=$DEVICE_MEM_MB"
  "ALLOC_NCACHE_LARGE=${ALLOC_NCACHE_LARGE:-grid}"
  "VERBOSE_MEM=$VERBOSE_MEM" "GPU_MON_MS=$GPU_MON_MS" "TIMEOUT_MIN=$TIMEOUT_MIN" "ALLOC_LEFT_MIN=${ALLOC_LEFT_MIN:-unknown}"
  "PHYS=$PHYS"
  "HASEN_GRID_EXTRA=\"$HASEN_GRID_EXTRA\"" "GRID_MG_ENV=\"$GRID_MG_ENV\"" "GRID_FLAGS=\"${GRID_ARGS[*]}\""
)
if [ -n "$LAUNCH_PREFIX" ]; then
  ENV_KV+=("LAUNCH_PREFIX=\"$LAUNCH_PREFIX\"")
fi
printf 'ENV TRAJ48_PUREGRID %s\n' "${ENV_KV[*]}" > "$LOG"
{
  printf 'GRID_HASH %s\n' "${GRID_HASH_LINE:-unknown}"
  printf 'BIN_PATH %s\n' "$BIN"
  sed 's/^/NUMA /' "$RUN_DIR/numa_binding.txt"
  printf 'CMD '
  printf '%q ' timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "${LAUNCH[@]}"
  printf '\n'
} >> "$LOG"

# ---- 16. Launch -----------------------------------------------------------------------------
# timeout wrapper: every run keeps one; an aborted step can also leave srun hung.
# exit=124 = timeout.
echo "running $(basename "$BIN") $MODE start=$START_TAG N_TRAJ=$N_TRAJ ckpt=$CKPT_PHYS -> $LOG"
timeout -k 60s "${TIMEOUT_MIN}m" "${SRUN[@]}" "${LAUNCH[@]}" >> "$LOG" 2>&1
rc=$?
printf 'exit=%s\n' "$rc" >> "$LOG"

# ---- 17. Summary ----------------------------------------------------------------------------
echo "==== $RUN: exit=$rc  log: $LOG"
[ "$rc" -eq 124 ] && echo "exit 124 = TIMEOUT_MIN ($TIMEOUT_MIN min) reached: the trajectory in flight is lost, completed ones are checkpointed"
grep -a -E '^ENV ' "$LOG"
grep -a -E 'Current Grid git commit hash|CG tol:|Hasenbusch chain|\[Ladder\]|\[Levels\]|N_TRAJ=|INTEGRATOR=|NoMetropolisUntil=|\[HMC parameters\] (Trajectories|Start trajectory|Metropolis test)|HMC_SEED_OFFSET=|IMPORT_CFG=|\[Ckpt\]|Initial plaquette' "$LOG" | grep -a -v -E '^(ENV|CMD) '
if [ "$MODE" = resume ]; then
  echo "---- checkpoint read-back (reader asserts SciDAC checksum + plaquette/link trace) ----"
  grep -a -E 'RNG read I/O on file|RNG file (nersc_checksum|scidac_checksum)|FieldNormMetaData|SciDAC checksums|Plaquette and link trace match|Read ILDG Configuration from' "$LOG"
  THIS_READ_CSUM=$(grep -a -F 'Read ILDG Configuration from ' "$LOG" | head -1 | awk '{print $NF}')
  THIS_INIT_PLAQ=$(grep -a -F 'Initial plaquette = ' "$LOG" | head -1 | awk '{print $NF}')
  echo "---- continuity with $PREV trajectory $RESUME_N ----"
  if [ -n "$THIS_READ_CSUM" ] && [ "$THIS_READ_CSUM" = "$PREV_RNG_CSUM" ]; then CS=MATCH; else CS=MISMATCH; fi
  printf 'RNG checksum: written %s, read %s -> %s\n' "${PREV_RNG_CSUM:-n/a}" "${THIS_READ_CSUM:-n/a}" "$CS"
  awk -v a="${PREV_PLAQ:-}" -v b="${THIS_INIT_PLAQ:-}" 'BEGIN {
        if (a == "" || b == "") { printf "plaquette: previous %s, initial %s -> n/a\n", a, b; exit }
        d = a - b; if (d < 0) d = -d
        printf "plaquette: previous Plaquette:[ n ] %s, this run Initial plaquette %s, |diff| %.2e -> %s\n", a, b, d, (d < 1e-9) ? "MATCH" : "MISMATCH" }'
fi
echo "---- per trajectory (wall = MD only, PRIMARY; cycle = Grid Total time; ckpt = RNG+gauge write) ----"
traj_table "$LOG" 0 999999999
if [ "$MODE" = resume ]; then
  # Replay (RESUME_TRAJ below the previous run's last trajectory): same numbers in both
  # logs. Expect equal RNG checksums and agreement to solver tolerance, not bits.
  OVL_HI=$(( RESUME_N + N_TRAJ ))
  if [ -n "$(complete_ckpts "$PREV_LOG" | awk -v lo="$RESUME_N" '$1 > lo')" ]; then
    echo "---- replay: the previous run's rows for trajectories $(( RESUME_N + 1 ))..$OVL_HI ----"
    traj_table "$PREV_LOG" $(( RESUME_N + 1 )) "$OVL_HI"
    echo "---- replay: written RNG checksums, previous then this run ----"
    for (( n = RESUME_N + 1; n <= OVL_HI; n++ )); do
      A=$(grep -a -F 'Written BINARY RNG ' "$PREV_LOG" | grep -a -F "/ckpoint_rng.$n checksum " | tail -1 | awk '{print $NF}')
      B=$(grep -a -F 'Written BINARY RNG ' "$LOG" | grep -a -F "/ckpoint_rng.$n checksum " | tail -1 | awk '{print $NF}')
      [ -n "$A" ] || [ -n "$B" ] || continue
      if [ -n "$A" ] && [ "$A" = "$B" ]; then S=MATCH; else S=DIFFER; fi
      printf 'traj %s: %s %s -> %s\n' "$n" "${A:-none}" "${B:-none}" "$S"
    done
  fi
fi
echo "---- FORCES traj= (per-monomial force averages over each trajectory) ----"
grep -a -E 'FORCES traj=' "$LOG"
echo "---- Polyakov loop ----"
grep -a -E 'Polyakov Loop: \[' "$LOG"
echo "---- [GridMG] lines: every build / rebuild / hard-tier line (per-solve lines tallied below) ----"
grep -a -F '[GridMG' "$LOG" | grep -a -v -E '\] solve [0-9]/2 iters ' | head -200
grep -a -F '[GridMG' "$LOG" | awk '/ solve [0-9]\/2 iters / {
    t = $0; sub(/.*\[GridMG /, "", t); sub(/\].*/, "", t); it = 0; rr = 0; s = 0
    for (i = 1; i < NF; i++) { if ($i == "iters") it = $(i + 1) + 0; if ($i == "true_rel_residual") rr = $(i + 1) + 0; if ($i == "seconds") s = $(i + 1) + 0 }
    ns[t]++; ts[t] += s; if (it > mi[t]) mi[t] = it; if (rr > mr[t]) mr[t] = rr }
  END { for (t in ns) printf "[GridMG %s] solves=%d max_iters=%d max_true_rel_residual=%.3g total_solve_s=%.1f\n", t, ns[t], mi[t], mr[t], ts[t] }' | sort
echo "---- checkpoint lines ----"
grep -a -E 'Written BINARY RNG|Written ILDG Configuration on' "$LOG"
echo "---- checkpoints written by this run (complete = both lines + at least payload size) ----"
N_CKPT=0
while read -r n; do
  [ -n "$n" ] || continue
  N_CKPT=$(( N_CKPT + 1 ))
  LS=$(stat -L -c %s "$CKPT_PHYS/ckpoint_lat.$n" 2>/dev/null || echo 0)
  RS=$(stat -L -c %s "$CKPT_PHYS/ckpoint_rng.$n" 2>/dev/null || echo 0)
  if [ "$LS" -ge "$LAT_MIN" ] && [ "$RS" -ge "$RNG_MIN" ]; then ST=complete; else ST=TRUNCATED; fi
  printf 'traj %s: ckpoint_lat %s B, ckpoint_rng %s B -> %s\n' "$n" "$LS" "$RS" "$ST"
done < <(complete_ckpts "$LOG")
[ "$N_CKPT" -gt 0 ] || echo "no complete checkpoint in this run"
ls -l "$CKPT_PHYS"
if [ "$GPU_MON_MS" -gt 0 ]; then
  echo "---- nvidia-smi high-water, MiB (file, GPU index, peak memory.used, memory.total, samples) ----"
  if compgen -G "$RUN_DIR/gpu_mem.*.csv" > /dev/null; then
    awk -F', *' '$4 ~ /^[0-9]+$/ { f = FILENAME; sub(/.*\//, "", f); k = f " gpu" $2
                  if (!(k in m) || $4 + 0 > m[k]) m[k] = $4 + 0; t[k] = $5; n[k]++ }
                 END { for (k in m) printf "%s peak_used=%d total=%s samples=%d\n", k, m[k], t[k], n[k] }' \
      "$RUN_DIR"/gpu_mem.*.csv | sort | tee "$RUN_DIR/gpu_mem_peak.txt"
  else
    echo "no gpu_mem.*.csv written (sampler did not start)"
  fi
fi
echo "---- failures (assert / OOM / abort) ----"
grep -a -i -E 'assert|abort|out of memory|cudaMalloc failed|EvictVictims|oom[-_ ]?kill|segmentation fault|bus error|floating point exception|FATAL|Grid : Error|srun: error|not found\. Aborting' "$LOG" | head -60
echo "---- next segment (one line) ----"
echo "ENSEMBLE=$ENSEMBLE SLURM_JOB_ID=<id> BIN=$BIN RUN=<next name> RESUME_FROM=$RUN_DIR bash $SELF"
echo "log: $LOG"
exit "$rc"
