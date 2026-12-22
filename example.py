"""Worked example: the axial play of a shaft between two bearings.

    python example.py

Housing bore depth A (opens the gap) minus two bearing widths, a spacer and a
retaining ring (all close it). The play must stay between 0.05 and 0.60 mm: less
and the bearings are preloaded when the housing warms up, more and the gears walk.
"""

import math
from dataclasses import replace

from tolstack import Dim, allocate, analyse, cpk, linearise, monte_carlo, nearest_grade, normal_yield

LSL, USL = 0.05, 0.60
BOUGHT = ("bearing 1 width", "bearing 2 width", "retaining ring")

STACK = [
    Dim("housing depth A", 57.00, +0.10, 0.00, +1),
    Dim("bearing 1 width", 15.00, 0.00, -0.12, -1),
    Dim("spacer", 25.00, +0.05, -0.05, -1),
    Dim("bearing 2 width", 15.00, 0.00, -0.12, -1),
    Dim("retaining ring", 1.75, 0.00, -0.06, -1),
]


def report(stack, title, contributions=False):
    r = analyse(stack)
    mc = monte_carlo(stack, 200_000, seed=7, lsl=LSL, usl=USL)
    lo, hi = r.stat_limits()
    print(f"\n{title}")
    print(f"  worst case         {r.wc_min:6.3f} .. {r.wc_max:.3f} mm")
    print(f"  RSS                {r.mid - r.rss_half:6.3f} .. {r.mid + r.rss_half:.3f} mm")
    print(f"  statistical +-3s   {lo:6.3f} .. {hi:.3f} mm  (sigma {r.sigma * 1000:.1f} um)")
    print(f"  out of spec        normal {1e6 * (1 - normal_yield(r, LSL, USL)):7.0f} ppm, "
          f"MC {1e6 * (1 - mc.inside):7.0f} ppm,  Cpk {cpk(r, LSL, USL):.2f}")
    if contributions:
        print("  contributions      worst case / variance")
        for c in r.contributions:
            print(f"    {c.name:18s} {c.worst_case:5.1f} % / {c.variance:5.1f} %")
    return r


report(STACK, "1. As drawn (normal parts, tolerance = +-3 sigma):", contributions=True)
report([replace(d, shift=0.3) if d.name == "housing depth A" else d for d in STACK],
       "2. Housing boring runs 30 % of t high:")
report([replace(d, dist="uniform") if d.name == "spacer" else d for d in STACK],
       "3. Spacers sorted from a wider batch (uniform distribution):")

centred = [replace(d, nominal=56.875) if d.name == "housing depth A" else d for d in STACK]
report(centred, "4. Housing depth re-centred to 56.875 +0.10/0:")

print("\n5. Bearings and ring are bought parts: how loose can the machined parts be?")
for method in ("worst", "rss"):
    for rule in ("proportional", "iso"):
        out = allocate(centred, (USL - LSL) / 2, method=method, rule=rule, fixed=BOUGHT)
        ra = analyse(out)
        parts = ", ".join(f"{d.name} +-{d.half:.3f} (IT{nearest_grade(2 * d.half, d.nominal)[0]})"
                          for d in out if d.name not in BOUGHT)
        lim = (ra.wc_min, ra.wc_max) if method == "worst" else (ra.mid - ra.rss_half, ra.mid + ra.rss_half)
        print(f"  {method:5s} {rule:12s} {parts}  -> {lim[0]:.3f} .. {lim[1]:.3f} mm")

print("\n6. Non-linear: an arm of length L at angle th clears a wall at W, gap = W - L cos th")
arm = [Dim("wall W", 70.0, 0.05, -0.05), Dim("arm L", 80.0, 0.10, -0.10),
       Dim("angle th", math.radians(30), math.radians(0.5), -math.radians(0.5))]
f = lambda x: x[0] - x[1] * math.cos(x[2])
lin_dims = linearise(f, arm)
lin = analyse(lin_dims)
mc = monte_carlo(arm, 200_000, seed=3, f=f)
print(f"  gap at nominal {f([d.nominal for d in arm]):.3f} mm, "
      f"sensitivities {', '.join(f'{d.sens:+.4f}' for d in lin_dims)} (per mm, mm, rad)")
print(f"  linearised sigma {lin.sigma * 1000:.1f} um, Monte Carlo sigma {mc.sigma * 1000:.1f} um; "
      f"the angle carries {lin.contributions[2].variance:.0f} % of the variance")
