# DTXQCD generator in pure Grid

`gen_dtxqcd_cfgs` from the `dtxqcd-v2` branch of Grid-TXQCD, in this fork of Grid with QUDA
removed, and faster. Same physics: the same action, integrator, step sizes, tolerances and
rational approximation as `dtxqcd-v2`'s launcher defaults. The light hopping force that
`dtxqcd-v2` gives to QUDA (`DTXQCD_QUDA_HYBRID=1`) is computed in Grid.

- **Version:** tag `v5.1-txqcd`. It is `v5-txqcd` with this README corrected; the code is
  the same. v5 runs on version 5.3 of our pure-Grid HMC code (a newer upstream Grid plus our
  solver and memory-allocation work).
- **Speed:** one 16³×48 trajectory on one Perlmutter node (4 × A100 80 GB), Grid's
  `Total time for trajectory`, started from the same configuration (below):

  | code | Nf=2, first trajectory | Nf=2+1, mean of 3 |
  |---|---:|---:|
  | `dtxqcd-v2` without QUDA | 679 s | |
  | `v3-txqcd` | 195 s | |
  | `v4-txqcd` | 142 s | 295 s |
  | v5, the three `HASEN_GRID_` switches off | 136 s | 277 s |
  | v5, the batch script's settings (all three on) | not timed | **253 s** |

  The Nf=2 column comes from separate jobs (times vary by about 10% between nodes); the
  Nf=2+1 column is one job, all arms on the same node.
- **Checked:** every speed-up up to v4 gave bit-identical results (an 8³×16 smoke against
  `dtxqcd-v2` built without QUDA, and all physics lines of a 16³×48 trajectory against the
  previous step). The one exception is `--comms-overlap`, which changes summation order:
  ΔH 0.0189107 → 0.0189127. v5 with the three `HASEN_GRID_` switches off is bit-identical to
  v4 (8³×16 and 16³×48 at Nf=2 and Nf=2+1, and the 42 tests of `dtxqcd-v2`). Two of the
  switches change results at rounding level (next section).

## How to get the speed

Most speed-ups are in the code and on by default. The rest are set at run time, and the
batch script here sets all of them:

| setting | value | effect |
|---|---|---|
| `GRID_ALLOC_NCACHE_LARGE` | 64 (Grid default 8) | Grid's device-allocation cache; −36% per trajectory |
| `DTXQCD_LAZY_SMEAR` | 1 (code default 0) | smear only after the links change; −40 s per trajectory |
| `HASEN_GRID_DEVICE_CB` | 1 (code default 0) | even/odd split of links and forces on the GPU; −2.7% per trajectory; bit-identical |
| `HASEN_GRID_FUSED_OUTER` | 1 (code default 0) | fermion-force outer product in one kernel; −3.6% more; results change at rounding level |
| `HASEN_GRID_BATCH_SMEAR` | 1 (code default 0) | one smearing pullback per force update; −2.5% more; rounding level; per-action force numbers in the log and `hmc_diagnostics` h5 become pre-pullback |
| Grid flags | `--shm 2048 --shm-mpi 0 --comms-overlap --accelerator-threads 8` | grid_qcd's production comms set (with the Cray MPICH variables in the script) |

The three `HASEN_GRID_` switches were timed at 16³×48, Nf=2+1, on one node (4 × A100 80 GB):
277.2 → 253.0 s per trajectory together [perlmutter]. With `FUSED_OUTER`, `BATCH_SMEAR` or
both on, H differs from the switches-off run by at most 2.3e-13 relative (dH by at most
5.1e-6), with the same plaquette and accept/reject. Set all three to 0 for results bit-identical to `v4-txqcd`.

`dtxqcd-v2`'s own launcher, `production/run_dtxqcd_gencfgs.sh`, sets none of these: it uses
`--shm-mpi 1` and Grid's default cache. Run with `gen_dtxqcd_perlmutter.sbatch` instead, or
copy these settings into your launcher.

## Perlmutter

### Build

The workflow scripts put `builds/`, `installs/` and `runs/` next to the clone, so clone into an
empty directory:

```bash
mkdir dtxqcd && cd dtxqcd
git clone https://github.com/vmos1/Grid-optim-clover.git
cd Grid-optim-clover
git checkout v5.1-txqcd
export CLIME_ROOT=<your c-lime install>   # needed to read .lime configurations
bash workflow/build_grid_fork.sh prepare  # login node: Eigen, bootstrap
bash workflow/build_grid_fork.sh configure
# library build and install on a compute node:
salloc --nodes=1 --constraint=gpu --gpus-per-node=4 --qos=interactive --time=02:00:00 --account=<project>_g
srun -N 1 -n 1 --cpus-per-task=128 bash workflow/build_grid_fork.sh build
srun -N 1 -n 1 --cpus-per-task=128 bash workflow/build_grid_fork.sh install
exit
bash workflow/build_gens_fork.sh gen_dtxqcd_cfgs   # login node is fine; installs to INSTALL_BIN of workflow/paths.sh
```

The environment (modules, CUDA 12.9, cray-mpich 9.0.1, HDF5, MPFR) comes from
`machines/perlmutter.sh`, which every script sources. The configure flags are in
`workflow/build_grid_fork.sh` (`configure_grid`).

### Check that you get the speed

From the repository root, start one trajectory from Chroma configuration 11100 of
`cl3_16_48_b6p1_m0p2450` (the 16³×48 b6.1 point `dtxqcd-v2`'s launcher is matched to), with
the three `HASEN_GRID_` switches off so that the result can be compared digit for digit:

```bash
HASEN_GRID_DEVICE_CB=0 HASEN_GRID_FUSED_OUTER=0 HASEN_GRID_BATCH_SMEAR=0 \
IMPORT_CFG=<path>/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime \
  sbatch --account=<project>_g production/puregrid/gen_dtxqcd_perlmutter.sbatch
```

`gen_dtxqcd_<jobid>.out` should contain:

```
Total H after trajectory  = 38595020.0151707  dH = 0.0189127326011658
Total time for trajectory (s): 136.0   (about 136; ours, v5)
```

The same ΔH to all digits means the same code and physics (`v4-txqcd` gives the same line in
about 142 s). The time varies by about 10% from node to node. With the switches on (the
script's settings) the run is faster and the last digits of ΔH change; that case has not
been run at Nf=2.

### Production

Set `NO_METROP=0`, a fixed `RUN_DIR` and a target `TRAJ`, and raise `--time` (at 16³×48 on
one node: ~253 s per Nf=2+1 trajectory; 122–136 s per Nf=2 trajectory, timed with the
switches off). The script's default is Nf=2 (`ADD_STRANGE=0`, as in `dtxqcd-v2`'s launcher);
set `ADD_STRANGE=1` for Nf=2+1 (strange mass `MASS_STRANGE`, default −0.245). Checkpoints are
written every `N_SKIP` trajectories (default 10) under `RUN_DIR/cfgs/`. Resubmitting with the same `RUN_DIR` and a larger `TRAJ` continues
from the latest checkpoint. Every physics variable of `dtxqcd-v2`'s launcher can be
overridden the same way; the script lists them all.

## Other machines

Not tested off Perlmutter. The batch script is the full recipe:

- **Keep:** every exported physics, GPU-path and speed variable, and the Grid flags.
- **Replace:**
  - `machines/perlmutter.sh` (modules and library paths);
  - the `MPICH_*` variables, which are Cray MPICH, with the GPU-aware settings of your MPI;
  - the `#SBATCH` lines, the `srun` options and the NUMA binding in `select_gpu`.
- **Build:** Grid as for `dtxqcd-v2`, but without `--with-quda`, and with `--with-lime`,
  `--with-hdf5` and `--enable-shm=nvlink`. Then build the generator with
  `production/Makefile`: `make GRID_BUILD_DIR=<grid build> gen_dtxqcd_cfgs`.
- **Check:** run this binary and `dtxqcd-v2`'s on the same configuration in one allocation.
  ΔH agrees to rounding (bit for bit only against `dtxqcd-v2` run without QUDA and with the
  same comms flags), and the time should drop.

## Comparing with the Grid+QUDA hybrid

A fair comparison runs both codes on the same hardware, with the same physics, from the same
start, for several trajectories:

- **Hardware:** one node, 4 GPUs, the same node type for both codes (on Perlmutter
  `--constraint=gpu&hbm80g`). Numbers from different machines do not compare.
- **Physics and start:** `dtxqcd-v2`'s launcher defaults (this script copies them),
  `ADD_STRANGE=0`, Chroma configuration 11100 above (`IMPORT_CFG`), `NO_METROP=1`, `TRAJ=5`.
- **Launch:** each code its own way: this one with `gen_dtxqcd_perlmutter.sbatch`; the
  hybrid with `production/run_dtxqcd_gencfgs.sh` of `dtxqcd-v2` and its defaults
  (`DTXQCD_QUDA_HYBRID=1`).
- **Metric:** Grid's `Total time for trajectory` for each trajectory. Compare trajectory 1
  (cold: setup, and QUDA's autotuning in the hybrid) and the mean of trajectories 2–5
  (warm).
- **Physics check:** plaquette and ΔH of trajectory 1 should agree closely between the two,
  but not bit for bit: QUDA's force differs at rounding level.
- **Iterations:** the time per trajectory falls as the run moves away from the imported
  configuration, because the multishift needs fewer iterations (below). Compare the same
  trajectories, and compare the `converged iter=` counts too: a code whose run drifts faster
  would otherwise look faster.

For this code:

```bash
TRAJ=5 IMPORT_CFG=<path>/cl3_16_48_b6p1_m0p2450_a_cfg_11100.lime \
  sbatch --account=<project>_g --time=00:30:00 production/puregrid/gen_dtxqcd_perlmutter.sbatch
grep -E "Total time for trajectory|dH =|plaq =" gen_dtxqcd_<jobid>.out
```

Our result (Perlmutter, 1 node, 4 × A100 80 GB, `v4-txqcd`, job 60858175, 11 min 24 s):

| trajectory | time (s) | ΔH | plaquette | multishift iterations, mean of 21 solves |
|---|---:|---:|---:|---:|
| 1 (cold) | 142.2 | 0.0189 | 0.511833 | 442.9 |
| 2 | 131.5 | −0.0728 | 0.510165 | 401.9 |
| 3 | 128.0 | 0.7955 | 0.508487 | 380.5 |
| 4 | 126.1 | −0.8861 | 0.507236 | 363.2 |
| 5 | 122.9 | −1.0247 | 0.506024 | 344.8 |
| **warm mean (2–5)** | **127.1** | | | |

All accepted (trajectory 1 without the test, `NO_METROP=1`). v5 with the three `HASEN_GRID_`
switches off gives the same ΔH, plaquettes and iterations, in 136.0, 125.9, 123.2, 121.0 and
118.1 s (warm mean 122.0 s).

## Switches

Every speed-up is an environment variable, on by default, `=0` restores the old path:
`DTXQCD_REUSE_SITE_MATRICES`, `DTXQCD_PACK_ON_DEVICE`, `DTXQCD_SITE_APPLY_ROWS`,
`DTXQCD_RATFORCE_CB_ACCUM`, `DTXQCD_INVN_DEVICE_PACK`, `DTXQCD_HOPFORCE_CB_ACCUM`,
`DTXQCD_PC_WORKSPACE`, `DTXQCD_PINNED_STAGING`, `DTXQCD_INVN_DAG_G5PACK`,
`DTXQCD_PC_LANE_KERNEL`, `DTXQCD_FAST_MAXNORM`, `DTXQCD_CLEANUP_REUSE_PROBE`,
`DTXQCD_FUSED_REDUCE`, `DTXQCD_FUSED_SHIFT_UPDATE`.
Timers, print only: `DTXQCD_CG_TIMING=1`, `DTXQCD_FORCE_TIMING=1`, `DTXQCD_EO_TIMING=1`.

## Known limits

- Timed only at 16³×48 on one node. Nothing larger has been run yet.
- `DTXQCD_PINNED_STAGING` keeps one pinned host buffer of (local sites/2) × 48² × 16 bytes
  per rank: 906 MB at 16³×48 on 4 GPUs, ~12 GB per rank at 48³×96 on 16 GPUs. Set it to 0 if
  host memory is short.
- Only `gen_dtxqcd_cfgs` is optimised. The TXQCD generators and the measurement programs
  build and run in pure Grid, but have not been timed.
- Provenance: from the commit after `v4-txqcd`, the generator prints
  `gen_dtxqcd_cfgs built from <tag>-<n>-g<hash>[-dirty]` at start-up (the commit it was
  compiled from), and Grid's own "Current Grid git commit hash" line records libGrid's build
  commit. Builds of `v4-txqcd` itself print "undefined" there; note the commit yourself.
- Work continues on branch `pure-txqcd`. Every new speed-up is a switch. The code's own
  `DTXQCD_` switches are on by default and bit-identical. Two of the batch script's
  switches, `HASEN_GRID_FUSED_OUTER` and `HASEN_GRID_BATCH_SMEAR`, change results at
  rounding level (above); with both set to 0, `git pull` does not change results.
