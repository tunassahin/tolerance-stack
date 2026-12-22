"""One-dimensional tolerance stack-up: worst case, RSS, statistical and Monte Carlo.

A stack is a list of dimensions in a loop. Each dimension has a nominal size, an
upper and a lower deviation (asymmetric tolerances are allowed), a sensitivity
(+1 if it opens the gap, -1 if it closes it, or any other coefficient for a
linearised geometric relation) and a distribution for the statistical methods.

    gap = sum(a_i * x_i)

Everything here is plain Python with no dependencies, so that the browser version
(assets/js/calc-tolerance.js on tunasahin.com) can be a line-by-line port. The
Monte Carlo uses the same small PRNG (mulberry32) in both, so for the same seed
they draw the same parts.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Sequence

DISTRIBUTIONS = ("normal", "uniform", "triangular")


@dataclass(frozen=True)
class Dim:
    """A dimension in the loop.

    upper, lower: signed deviations from nominal, e.g. +0.10 / -0.05.
    sens: +1 opens the gap, -1 closes it.
    dist: "normal" (the tolerance is +-3 sigma / cp), "uniform" or "triangular".
    cp: process capability for a normal dimension; 1.33 makes sigma = t / 4.
    shift: mean shift of the process as a fraction of the half tolerance
           (+0.2 = the process runs 20 % of t above the tolerance midpoint).
    """

    name: str
    nominal: float
    upper: float
    lower: float
    sens: float = 1.0
    dist: str = "normal"
    cp: float = 1.0
    shift: float = 0.0

    def __post_init__(self):
        if self.upper < self.lower:
            raise ValueError(f"{self.name}: upper deviation is below the lower one")
        if self.dist not in DISTRIBUTIONS:
            raise ValueError(f"{self.name}: unknown distribution {self.dist!r}")
        if not self.cp > 0:
            raise ValueError(f"{self.name}: cp must be positive")

    @classmethod
    def sym(cls, name: str, nominal: float, tol: float, sens: float = 1.0, **kw) -> "Dim":
        return cls(name, nominal, tol, -tol, sens, **kw)

    @property
    def half(self) -> float:
        """Half the tolerance band, t."""
        return (self.upper - self.lower) / 2

    @property
    def mid(self) -> float:
        """Centre of the tolerance band."""
        return self.nominal + (self.upper + self.lower) / 2

    @property
    def mean(self) -> float:
        return self.mid + self.shift * self.half

    @property
    def sigma(self) -> float:
        t = self.half
        if self.dist == "uniform":
            return t / math.sqrt(3)
        if self.dist == "triangular":
            return t / math.sqrt(6)
        return t / (3 * self.cp)


@dataclass
class Contribution:
    name: str
    worst_case: float      # share of the worst-case band, %
    variance: float        # share of the gap variance, %


@dataclass
class Result:
    nominal: float
    mid: float
    wc_min: float
    wc_max: float
    rss_half: float        # classic RSS: sqrt(sum (a t)^2), centred on mid
    mean: float            # statistical: includes mean shifts
    sigma: float
    contributions: list[Contribution] = field(default_factory=list)

    @property
    def wc_half(self) -> float:
        return (self.wc_max - self.wc_min) / 2

    def stat_limits(self, k: float = 3.0) -> tuple[float, float]:
        return self.mean - k * self.sigma, self.mean + k * self.sigma


def analyse(dims: Sequence[Dim]) -> Result:
    if not dims:
        raise ValueError("the stack is empty")
    nominal = sum(d.sens * d.nominal for d in dims)
    mid = sum(d.sens * d.mid for d in dims)
    wc = sum(abs(d.sens) * d.half for d in dims)
    rss = math.sqrt(sum((d.sens * d.half) ** 2 for d in dims))
    mean = sum(d.sens * d.mean for d in dims)
    var = sum((d.sens * d.sigma) ** 2 for d in dims)
    contrib = [Contribution(d.name,
                            100 * abs(d.sens) * d.half / wc if wc > 0 else 0.0,
                            100 * (d.sens * d.sigma) ** 2 / var if var > 0 else 0.0)
               for d in dims]
    return Result(nominal, mid, mid - wc, mid + wc, rss, mean, math.sqrt(var), contrib)


# --- yield against the gap's specification -------------------------------------

def norm_cdf(z: float) -> float:
    return 0.5 * math.erfc(-z / math.sqrt(2))


def normal_yield(res: Result, lsl: float | None, usl: float | None) -> float:
    """Fraction of assemblies inside [lsl, usl], treating the gap as normal (CLT)."""
    if res.sigma == 0:
        ok = (lsl is None or res.mean >= lsl) and (usl is None or res.mean <= usl)
        return 1.0 if ok else 0.0
    lo = 0.0 if lsl is None else norm_cdf((lsl - res.mean) / res.sigma)
    hi = 1.0 if usl is None else norm_cdf((usl - res.mean) / res.sigma)
    return max(0.0, hi - lo)


def cpk(res: Result, lsl: float | None, usl: float | None) -> float:
    sides = []
    if lsl is not None:
        sides.append(res.mean - lsl)
    if usl is not None:
        sides.append(usl - res.mean)
    if not sides:
        raise ValueError("give at least one specification limit")
    return min(sides) / (3 * res.sigma) if res.sigma > 0 else math.inf


# --- Monte Carlo -------------------------------------------------------------------

class Mulberry32:
    """The mulberry32 generator, bit for bit the same as the JavaScript one."""

    M = 0xFFFFFFFF

    def __init__(self, seed: int):
        self.a = seed & self.M

    @staticmethod
    def _imul(x: int, y: int) -> int:
        return (x * y) & 0xFFFFFFFF

    def u32(self) -> int:
        M = self.M
        self.a = (self.a + 0x6D2B79F5) & M
        a = self.a
        t = self._imul(a ^ (a >> 15), 1 | a)
        t = ((t + self._imul(t ^ (t >> 7), 61 | t)) & M) ^ t
        return (t ^ (t >> 14)) & M

    def uniform(self) -> float:
        """In (0, 1), never exactly 0 or 1."""
        return (self.u32() + 0.5) / 4294967296.0


def draw(d: Dim, rng: Mulberry32) -> float:
    """One part. Normal by Box-Muller (one value per call, the second is discarded
    so that the stream of uniforms stays easy to reproduce)."""
    t = d.half
    if d.dist == "uniform":
        return d.mean + t * (2 * rng.uniform() - 1)
    if d.dist == "triangular":
        return d.mean + t * (rng.uniform() - rng.uniform())
    u1, u2 = rng.uniform(), rng.uniform()
    return d.mean + d.sigma * math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)


@dataclass
class MonteCarlo:
    n: int
    mean: float
    sigma: float
    lo: float
    hi: float
    inside: float | None          # fraction inside the limits
    samples: list[float]


def monte_carlo(dims: Sequence[Dim], n: int = 100_000, seed: int = 1,
                lsl: float | None = None, usl: float | None = None,
                f: Callable[[list[float]], float] | None = None,
                keep: int = 0) -> MonteCarlo:
    """Build n assemblies from random parts. With f, the gap is f(parts) instead of
    the linear sum, which handles non-linear stacks. keep: how many gap values to
    return (for histograms)."""
    if n < 2:
        raise ValueError("n must be at least 2")
    rng = Mulberry32(seed)
    mean = m2 = 0.0                      # Welford: no cancellation when sigma << mean
    lo, hi = math.inf, -math.inf
    good = 0
    kept: list[float] = []
    for i in range(n):
        parts = [draw(d, rng) for d in dims]
        g = f(parts) if f else sum(d.sens * x for d, x in zip(dims, parts))
        delta = g - mean
        mean += delta / (i + 1)
        m2 += delta * (g - mean)
        lo, hi = min(lo, g), max(hi, g)
        if (lsl is None or g >= lsl) and (usl is None or g <= usl):
            good += 1
        if i < keep:
            kept.append(g)
    var = m2 / (n - 1)
    limits = lsl is not None or usl is not None
    return MonteCarlo(n, mean, math.sqrt(var), lo, hi, good / n if limits else None, kept)


# --- non-linear stacks ----------------------------------------------------------------

def sensitivities(f: Callable[[list[float]], float], dims: Sequence[Dim],
                  rel_step: float = 1e-6) -> list[float]:
    """d f / d x_i at the tolerance midpoints, by central differences."""
    x0 = [d.mid for d in dims]
    out = []
    for i, d in enumerate(dims):
        h = rel_step * max(abs(x0[i]), 1.0)
        xp, xm = list(x0), list(x0)
        xp[i] += h
        xm[i] -= h
        out.append((f(xp) - f(xm)) / (2 * h))
    return out


def linearise(f: Callable[[list[float]], float], dims: Sequence[Dim]) -> list[Dim]:
    """Replace each dimension's sensitivity by the local derivative of f. The
    result's nominal and mid are then those of the linear model, so use f for the
    actual gap at nominal."""
    return [Dim(d.name, d.nominal, d.upper, d.lower, a, d.dist, d.cp, d.shift)
            for d, a in zip(dims, sensitivities(f, dims))]
