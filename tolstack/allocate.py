"""Tolerance allocation: given the band the gap must stay in, share it out.

Two rules for how the shares compare:
  * "proportional": keep the ratios of the current tolerances;
  * "iso": make each tolerance proportional to the ISO 286 tolerance unit of its
    size, i = 0.45 D^(1/3) + 0.001 D (micrometres, D in mm), so every part ends
    up in roughly the same IT grade. Bigger parts get bigger tolerances, as they
    cost about the same to hold.

and two ways of adding them up: "worst" (sum |a| t = T) or "rss" (sqrt(sum (a t)^2) = T).
"""

from __future__ import annotations

import math
from dataclasses import replace
from typing import Collection, Sequence

from .core import Dim

# ISO 286-1 nominal size ranges up to 500 mm (upper bounds, mm)
RANGES = (3, 6, 10, 18, 30, 50, 80, 120, 180, 250, 315, 400, 500)
# IT grade -> multiple of the tolerance unit i (IT5..IT16)
GRADES = {5: 7, 6: 10, 7: 16, 8: 25, 9: 40, 10: 64, 11: 100, 12: 160,
          13: 250, 14: 400, 15: 640, 16: 1000}


def size_range(d_mm: float) -> tuple[float, float]:
    d = abs(d_mm)
    if not 0 < d <= 500:
        raise ValueError("ISO 286 tolerance units are defined for sizes up to 500 mm")
    lo = 0.0
    for hi in RANGES:
        if d <= hi:
            return lo, float(hi)
        lo = float(hi)
    raise AssertionError


def tolerance_unit(d_mm: float) -> float:
    """i in micrometres, from the geometric mean of the size range (1 mm for the first)."""
    lo, hi = size_range(d_mm)
    D = math.sqrt(max(lo, 1.0) * hi)
    return 0.45 * D ** (1 / 3) + 0.001 * D


def it_value(grade: int, d_mm: float) -> float:
    """Unrounded IT tolerance (full band) in micrometres. The published tables round
    these values; see the tests for how close they come."""
    return GRADES[grade] * tolerance_unit(d_mm)


def nearest_grade(band_mm: float, d_mm: float) -> tuple[int, float]:
    """The IT grade whose band is closest to band_mm (on a log scale) and that ratio."""
    um = band_mm * 1000
    best = min(GRADES, key=lambda g: abs(math.log(um / it_value(g, d_mm))))
    return best, um / it_value(best, d_mm)


def allocate(dims: Sequence[Dim], target_half: float, method: str = "rss",
             rule: str = "proportional", fixed: Collection[str] = ()) -> list[Dim]:
    """Return the dimensions with tolerances scaled so the stack's half band equals
    target_half. Dimensions named in `fixed` (bought parts, standard widths) keep
    their tolerance; the others share what is left of the budget, keeping the centre
    of their current band."""
    if target_half <= 0:
        raise ValueError("target must be positive")
    if method not in ("worst", "rss"):
        raise ValueError(f"unknown method {method!r}")
    if rule not in ("proportional", "iso"):
        raise ValueError(f"unknown rule {rule!r}")
    free = [d for d in dims if d.name not in fixed]
    held = [d for d in dims if d.name in fixed]
    if not free:
        raise ValueError("every dimension is fixed: nothing to allocate")
    if method == "worst":
        budget = target_half - sum(abs(d.sens) * d.half for d in held)
    else:
        rest = target_half ** 2 - sum((d.sens * d.half) ** 2 for d in held)
        budget = math.sqrt(rest) if rest > 0 else -1.0
    if budget <= 0:
        raise ValueError("the fixed tolerances alone use up the whole band")
    w = {d.name: (d.half if rule == "proportional" else tolerance_unit(d.nominal)) for d in free}
    if method == "worst":
        total = sum(abs(d.sens) * w[d.name] for d in free)
    else:
        total = math.sqrt(sum((d.sens * w[d.name]) ** 2 for d in free))
    if total == 0:
        raise ValueError("nothing to scale: all weights are zero")
    k = budget / total
    out = []
    for d in dims:
        if d.name in fixed:
            out.append(d)
            continue
        t, c = k * w[d.name], (d.upper + d.lower) / 2
        out.append(replace(d, upper=c + t, lower=c - t))
    return out
