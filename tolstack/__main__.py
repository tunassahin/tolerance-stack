"""Command line:  python -m tolstack stack.csv [--lsl 0.05] [--usl 0.60] [--n 100000]

The CSV has a header row: name,nominal,upper,lower,sens[,dist,cp,shift]
Semicolons and decimal commas, as Excel writes them on many European systems, also work.
"""

from __future__ import annotations

import argparse
import csv
import sys

from .core import Dim, analyse, cpk, monte_carlo, normal_yield


def read_csv(path: str) -> list[Dim]:
    with open(path, newline="", encoding="utf-8-sig") as fh:        # Excel starts the file with a BOM
        text = fh.read()
    semicolon = ";" in text.split("\n", 1)[0]
    reader = csv.DictReader(text.splitlines(), delimiter=";" if semicolon else ",", skipinitialspace=True)
    reader.fieldnames = [(f or "").strip().lower() for f in reader.fieldnames or []]
    missing = [c for c in ("name", "nominal", "upper", "lower") if c not in reader.fieldnames]
    if missing:
        raise ValueError(f"{path}: the header row has no column {', '.join(missing)}")

    def number(row, col, default=None):
        s = (row.get(col) or "").strip()
        if not s and default is not None:
            return default
        try:
            return float(s.replace(",", ".") if semicolon else s)
        except ValueError:
            raise ValueError(f"{path}, line {reader.line_num}: {col} is {s!r}, not a number") from None

    dims = []
    for row in reader:
        if not any((v or "").strip() for v in row.values() if not isinstance(v, list)):
            continue                                               # ";;;;" rows left by a spreadsheet
        dims.append(Dim(row["name"].strip(), number(row, "nominal"), number(row, "upper"), number(row, "lower"),
                        number(row, "sens", 1.0), (row.get("dist") or "").strip().lower() or "normal",
                        number(row, "cp", 1.0), number(row, "shift", 0.0)))
    return dims


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m tolstack", description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("--lsl", type=float)
    p.add_argument("--usl", type=float)
    p.add_argument("--n", type=int, default=100_000, help="Monte Carlo assemblies")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args(argv)
    try:
        dims = read_csv(a.csv)
        r = analyse(dims)
    except (OSError, ValueError) as e:
        p.error(str(e))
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
