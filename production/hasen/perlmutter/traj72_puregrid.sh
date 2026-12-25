#!/bin/bash
# =============================================================================
# traj72_puregrid.sh -- full HMC trajectories at 72^3x192 on 27 GPU nodes (108 ranks):
# traj48_puregrid.sh with ENSEMBLE=cl21_72_192_b6p5. Same inputs, overrides, output and
# restart as there (see its header).
#
#   SLURM_JOB_ID=<id> BIN=<binary> RUN=<name> bash traj72_puregrid.sh
#
# The start configuration (41 GB) is expected in <BASE>/data; for one elsewhere set
# DIAG_START_CFG=<path> DIAG_START_TRAJ=<its trajectory number>.
# About 25 min per trajectory on 40 GB cards, 49 GB per checkpoint.
# =============================================================================
ENSEMBLE=cl21_72_192_b6p5 exec bash "$(dirname "${BASH_SOURCE[0]}")/traj48_puregrid.sh"
