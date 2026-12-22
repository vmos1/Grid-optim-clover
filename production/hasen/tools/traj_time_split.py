#!/usr/bin/env python3
"""Where the time of each HMC trajectory goes, from the hmc.log of the compact-Schur driver.

Sums, per trajectory, the times the integrator prints for every momentum update:
  [L][i] P update elapsed time: T ms            monomial i of level L (solve + force assembly)
  [L] batched smeared P update elapsed time     stout pullback of a level's summed force
  Smearing in T ms                              stout smearing of the links
and the driver's trajectory totals (Total H before / after, Total time for trajectory). The
multigrid setup is listed separately: a refresh or build during the MD lies inside the monomial
that triggered it, so its line is an "of which", not an extra piece.

Usage:
  traj_time_split.py [--traj N[,N...]] <hmc.log> [<hmc.log> ...]
With several logs the pieces are printed side by side (one column per log and trajectory), with
the ratio of the last column to the first.
"""
import argparse
import collections
import re

STAMP = r":\s+([0-9.]+) s : "
P_UPDATE = re.compile(r"\[(\d+)\]\[(\d+)\] P update elapsed time: ([0-9.eE+-]+) ms")
PULLBACK = re.compile(r"\[(\d+)\] batched smeared P update elapsed time: ([0-9.eE+-]+) ms")
SMEARING = re.compile(r"Smearing in ([0-9.eE+-]+) ms")
MG_BUILD = re.compile(r"\[GridMG \S+ hierarchy\] (build|refresh) #\d+ \(.*total ([0-9.]+) s")
H_BEFORE = re.compile(STAMP + r"Total H before trajectory")
H_AFTER = re.compile(STAMP + r"Total H after trajectory.*dH = (\S+)")
TOTAL = re.compile(r"Total time for trajectory \(s\): ([0-9.]+)")
TRAJ = re.compile(r"-- # Trajectory = (\d+)")
LEVEL = re.compile(r"\[Levels\] L(\d+): .*members: (.*)$")
MEMBER = re.compile(r"[A-Za-z]+Action(?: det\([^)]*\)(?: / det\([^)]*\))?)?")


def read_log(path):
    """{trajectory: {"pieces": Counter, "count": Counter, ...}} of one log."""
    names, out = {}, {}
    cur, current = None, None
    with open(path, errors="replace") as f:
        for line in f:
            if m := LEVEL.search(line):
                for i, member in enumerate(MEMBER.findall(m.group(2))):
                    names[(int(m.group(1)), i)] = member
            elif m := TRAJ.search(line):
                current = int(m.group(1)) + 1
                cur = out[current] = {"pieces": collections.Counter(), "count": collections.Counter()}
            elif cur is None:
                continue
            elif m := P_UPDATE.search(line):
                key = (int(m.group(1)), int(m.group(2)))
                label = f"L{key[0]}.{key[1]} {names.get(key, '?')}"
                cur["pieces"][label] += float(m.group(3)) / 1e3
                cur["count"][label] += 1
            elif m := PULLBACK.search(line):
                cur["pieces"]["stout pullback"] += float(m.group(2)) / 1e3
                cur["count"]["stout pullback"] += 1
            elif m := SMEARING.search(line):
                if "h_before" in cur and "h_after" not in cur:
                    cur["pieces"]["stout smearing"] += float(m.group(1)) / 1e3
                    cur["count"]["stout smearing"] += 1
            elif m := MG_BUILD.search(line):
                where = "MD" if "h_before" in cur else "before the MD"
                label = f"  of which multigrid {m.group(1)}, {where}"
                cur["pieces"][label] += float(m.group(2))
                cur["count"][label] += 1
            elif m := H_BEFORE.search(line):
                cur["h_before"] = float(m.group(1))
            elif m := H_AFTER.search(line):
                cur["h_after"] = float(m.group(1))
                cur["dH"] = m.group(2)
            elif m := TOTAL.search(line):
                cur["total"] = float(m.group(1))
    return {n: t for n, t in out.items() if "total" in t and "h_after" in t}


def finish(t):
    """Adds the MD wall time, the rest of the MD and the time outside the MD."""
    md = t["h_after"] - t["h_before"]
    inside = sum(v for k, v in t["pieces"].items() if not k.startswith("  of which"))
    rows = collections.OrderedDict()
    for k in sorted(k for k in t["pieces"] if k.startswith("L")):
        rows[k] = t["pieces"][k]
    for k in ("stout pullback", "stout smearing"):
        rows[k] = t["pieces"][k]
    rows["rest of the MD"] = md - inside
    rows["MD (H before to H after)"] = md
    rows["outside the MD"] = t["total"] - md
    rows["trajectory"] = t["total"]
    for k in sorted(k for k in t["pieces"] if k.startswith("  of which")):
        rows[k] = t["pieces"][k]
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--traj", help="trajectory numbers, comma separated (default: all complete ones)")
    ap.add_argument("logs", nargs="+")
    args = ap.parse_args()
    want = {int(x) for x in args.traj.split(",")} if args.traj else None

    columns = []
    for i, path in enumerate(args.logs):
        for n, t in sorted(read_log(path).items()):
            if want is None or n in want:
                columns.append((f"log{i + 1}:{n}", finish(t), t))
        print(f"log{i + 1} = {path}")
    if not columns:
        raise SystemExit("no complete trajectory found")

    labels = []
    for _, rows, _ in columns:
        labels += [k for k in rows if k not in labels]
    order = ["MD (H before to H after)", "outside the MD", "trajectory"]
    labels = ([k for k in labels if k.startswith("L")] + ["stout pullback", "stout smearing", "rest of the MD"]
              + order + [k for k in labels if k.startswith("  of which")])
    width = max(len(k) for k in labels) + 6
    ratio = len(columns) > 1
    print(f"{'seconds (calls)':<{width}}" + "".join(f"{h:>16}" for h, _, _ in columns)
          + (f"{'last/first':>12}" if ratio else ""))
    for k in labels:
        cells = []
        for _, rows, t in columns:
            v = rows.get(k)
            c = t["count"].get(k)
            cells.append("-" if v is None else f"{v:.1f}" + (f" ({c})" if c else ""))
        line = f"{k:<{width}}" + "".join(f"{c:>16}" for c in cells)
        first, last = columns[0][1].get(k), columns[-1][1].get(k)
        if ratio and first and last:
            line += f"{last / first:>12.3f}"
        print(line)
    print(f"{'dH':<{width}}" + "".join(f"{t['dH'][:13]:>16}" for _, _, t in columns))


if __name__ == "__main__":
    main()
