"""Regenerate docs/stack.png:  python docs/make_figures.py"""

import sys
from dataclasses import replace
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import example  # noqa: E402  (prints the worked example as a side effect)
from tolstack import analyse, monte_carlo  # noqa: E402

LSL, USL = example.LSL, example.USL
drawn = example.STACK
centred = [replace(d, nominal=56.875) if d.name == "housing depth A" else d for d in drawn]

fig, (a, b) = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.55, 1]})
bins = np.linspace(0.0, 0.8, 161)
for stack, col, label in ((drawn, "#c0392b", "as drawn"), (centred, "#2980b9", "housing re-centred")):
    r = analyse(stack)
    mc = monte_carlo(stack, 200_000, seed=7, keep=200_000)
    a.hist(mc.samples, bins=bins, color=col, alpha=0.45, label=f"Monte Carlo, {label}")
    y = 12600 if col == "#c0392b" else 11300
    a.plot([r.wc_min, r.wc_max], [y, y], color=col, lw=2)
    a.plot([r.mid - r.rss_half, r.mid + r.rss_half], [y + 500, y + 500], color=col, lw=5, alpha=0.7)
    a.text(r.wc_max + 0.008, y, "worst case", color=col, fontsize=8.5, va="center")
    a.text(r.mid + r.rss_half + 0.008, y + 500, "RSS", color=col, fontsize=8.5, va="center")
for x, t in ((LSL, "LSL 0.05"), (USL, "USL 0.60")):
    a.axvline(x, color="#2c3e50", lw=1.2, ls="--")
    a.text(x + 0.006, 14000, t, fontsize=9, color="#2c3e50")
a.set_xlim(0, 0.8)
a.set_ylim(0, 14800)
a.set_xlabel("Axial play  [mm]")
a.set_ylabel("Assemblies per 5 µm bin (of 200 000)")
a.set_title("Shaft axial play: worst case, RSS and Monte Carlo", fontsize=11)
a.legend(frameon=False, fontsize=9, loc="center left")
a.grid(alpha=0.25)

r = analyse(drawn)
names = [c.name for c in r.contributions][::-1]
wc = [c.worst_case for c in r.contributions][::-1]
var = [c.variance for c in r.contributions][::-1]
yy = np.arange(len(names))
b.barh(yy + 0.19, wc, 0.36, color="#95a5a6", label="share of worst-case band")
b.barh(yy - 0.19, var, 0.36, color="#c0392b", label="share of variance")
b.set_yticks(yy, names)
b.set_xlabel("%")
b.set_title("Where the play comes from", fontsize=11)
b.legend(frameon=False, fontsize=9, loc="lower right")
b.grid(alpha=0.25, axis="x")

fig.tight_layout()
out = Path(__file__).with_name("stack.png")
fig.savefig(out, dpi=110)
print("wrote", out)
