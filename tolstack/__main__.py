"""Command line:  python -m tolstack stack.csv [--lsl 0.05] [--usl 0.60] [--n 100000]

The CSV has a header row: name,nominal,upper,lower,sens[,dist,cp,shift]
"""

from __future__ import annotations

import argparse
import csv
import sys

from .core import Dim, analyse, cpk, monte_carlo, normal_yield


def read_csv(path: str) -> list[Dim]:
    with open(path, newline="") as fh:
        rows = list(csv.DictReader(fh))
    dims = []
    for row in rows:
        dims.append(Dim(row["name"], float(row["nominal"]), float(row["upper"]), float(row["lower"]),
                        float(row.get("sens") or 1), (row.get("dist") or "normal").strip(),
                        float(row.get("cp") or 1), float(row.get("shift") or 0)))
    return dims


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tolstack", description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("--lsl", type=float)
    p.add_argument("--usl", type=float)
    p.add_argument("--n", type=int, default=100_000, help="Monte Carlo assemblies")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    dims = read_csv(a.csv)
    r = analyse(dims)
    mc = monte_carlo(dims, a.n, a.seed, a.lsl, a.usl)
    lo, hi = r.stat_limits()
    print(f"nominal      {r.nominal:.4f}")
    print(f"worst case   {r.wc_min:.4f} .. {r.wc_max:.4f}")
    print(f"RSS          {r.mid - r.rss_half:.4f} .. {r.mid + r.rss_half:.4f}")
    print(f"+-3 sigma    {lo:.4f} .. {hi:.4f}   (sigma {r.sigma:.5f})")
    print(f"Monte Carlo  mean {mc.mean:.4f}, sigma {mc.sigma:.5f}, range {mc.lo:.4f} .. {mc.hi:.4f}")
    if a.lsl is not None or a.usl is not None:
        print(f"in spec      normal {100 * normal_yield(r, a.lsl, a.usl):.4f} %, "
              f"Monte Carlo {100 * mc.inside:.4f} %, Cpk {cpk(r, a.lsl, a.usl):.2f}")
    print("contribution (worst case / variance)")
    for c in r.contributions:
        print(f"  {c.name:24s} {c.worst_case:5.1f} % / {c.variance:5.1f} %")
    return 0


if __name__ == "__main__":
    sys.exit(main())
