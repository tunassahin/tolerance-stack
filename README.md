# tolerance-stack — will the parts fit, and how loose can they be?

![tests](https://github.com/tunassahin/tolerance-stack/actions/workflows/tests.yml/badge.svg)

A small, tested Python library for **one-dimensional tolerance stack-ups**: worst case, RSS, a statistical method that knows about process capability, mean shifts and non-normal parts, and a seeded **Monte Carlo** that builds the assemblies one by one. It also **allocates** tolerances: given the band the gap must stay in, it shares it out among the parts you can change, either in proportion or by ISO 286 tolerance units so every part lands in the same IT grade.

No dependencies. Try it in the browser at [tunasahin.com/projects/tolerance-stack](https://tunasahin.com/projects/tolerance-stack/): the page runs a line-by-line JavaScript port, and the two agree to rounding error on the same random parts.

![axial play histogram and contributions](docs/stack.png)

*Left: 200 000 Monte Carlo assemblies of the worked example, before and after re-centring the housing depth, with the worst-case and RSS bands above them. Right: each part's share of the worst-case band and of the variance.*

## The worked example

A shaft sits between two bearings. The axial play is the housing bore depth minus two bearing widths, a spacer and a retaining ring, and it must stay between **0.05 and 0.60 mm** (`python example.py`):

| Part | Size | Sensitivity |
|---|---|---|
| housing depth A | 57.00 +0.10/0 | +1 |
| bearing widths (2×) | 15.00 0/−0.12 | −1 |
| spacer | 25.00 ±0.05 | −1 |
| retaining ring | 1.75 0/−0.06 | −1 |

| Case | Worst case | ±3σ | Out of spec (normal / Monte Carlo) | Cpk |
|---|---|---|---|---|
| 1. As drawn | 0.200 – 0.700 | 0.336 – 0.564 | 42 / 30 ppm | 1.31 |
| 2. Housing boring runs 30 % of t high | 0.200 – 0.700 | 0.351 – 0.579 | 201 / 195 ppm | 1.18 |
| 3. Spacers sorted from a wider batch (uniform) | 0.200 – 0.700 | 0.315 – 0.585 | 412 / 160 ppm | 1.11 |
| 4. Housing depth re-centred to 56.875 | 0.075 – 0.575 | 0.211 – 0.439 | 0 / 0 ppm | 2.40 |

**The drawing doesn't fail because the tolerances are too wide, it fails because the band is off-centre.** The worst case reaches 0.70 mm against a 0.60 mm limit, yet moving one nominal by 0.125 mm puts even the worst case inside, without tightening anything. Case 3 shows why the Monte Carlo matters: a uniform part has no tails, so the normal approximation overestimates the rejects by a factor of 2.6.

Then the bearings and the ring are treated as bought parts, and the two machined parts get whatever is left of the band:

| Method | Rule | Housing depth | Spacer |
|---|---|---|---|
| worst case | proportional | ±0.062 (IT10) | ±0.062 (IT11) |
| worst case | ISO units | ±0.073 (IT10) | ±0.052 (IT10) |
| RSS | proportional | ±0.184 (IT12) | ±0.184 (IT13) |
| RSS | ISO units | ±0.212 (IT13) | ±0.150 (IT13) |

Designed for the worst case, the machined parts can only loosen from ±0.05 to about ±0.06. If the shop accepts the statistical risk (normal parts, centred processes), they can be **three to four times looser**. That is the trade the numbers make visible.

A non-linear stack (an arm of length L at angle θ clearing a wall, gap = W − L cos θ) is handled by numerical sensitivities and by running the Monte Carlo through the function itself: the linearised σ is 121.0 µm, the Monte Carlo gives 121.2 µm, and the 0.5° angle tolerance carries 92 % of the variance.

## What's inside

| Module | Contents |
|---|---|
| [`tolstack/core.py`](tolstack/core.py) | `Dim` (asymmetric deviations, sensitivity, normal / uniform / triangular, Cp, mean shift), `analyse` (worst case, RSS, statistical mean and σ, contributions), normal yield and Cpk, seeded Monte Carlo (linear or any function), numerical sensitivities |
| [`tolstack/allocate.py`](tolstack/allocate.py) | ISO 286 tolerance unit and IT values, nearest IT grade, allocation by worst case or RSS, proportional or ISO rule, with fixed (bought) parts |
| [`tolstack/__main__.py`](tolstack/__main__.py) | `python -m tolstack stack.csv --lsl 0.05 --usl 0.60`; the CSV may use semicolons and decimal commas |
| [`example.py`](example.py) | The worked example above |

## Verification (tests)

- The worst case equals the extreme assembly built by hand; RSS equals ±3σ when every part has Cp = 1.
- Normal, uniform and triangular draws have the right mean and σ (200 000 samples, 1 %), and uniform and triangular parts never leave their band.
- The Monte Carlo σ agrees with the analytic σ within 1 %, and the fraction in spec agrees with the normal yield within four standard errors.
- The PRNG reproduces the first outputs of mulberry32 in JavaScript bit for bit, so the browser draws the same parts.
- Numerical sensitivities match the analytic derivatives of W − L cos θ to 10⁻⁷.
- The ISO 286 formula reproduces 19 published IT values (IT6–IT11, 10–180 mm) within the table's rounding.
- Every allocation hits its target exactly, keeps the band centres and the fixed parts, and the ISO rule puts all free parts in the same grade.

## Usage

```bash
pip install -r requirements.txt
python example.py
python -m tolstack examples/shaft-play.csv --lsl 0.05 --usl 0.60
pytest                         # 45 tests, ~2 s
python docs/make_figures.py    # regenerate the figure
```

```python
from tolstack import Dim, analyse, monte_carlo

stack = [Dim("housing", 57.0, +0.10, 0.0, +1), Dim("spacer", 25.0, +0.05, -0.05, -1)]
r = analyse(stack)
print(r.wc_min, r.wc_max, r.rss_half, r.sigma)
print(monte_carlo(stack, 100_000, lsl=31.9, usl=32.1).inside)
```

## Limits

- One-dimensional loops. A 2D or 3D stack has to be written as a function of the dimensions (the non-linear route above); there are no geometric tolerances (position, flatness) as such.
- The statistical method treats the gap as normal. With few parts and non-normal distributions, trust the Monte Carlo.
- ISO 286 tolerance units are defined up to 500 mm.

MIT licence.
