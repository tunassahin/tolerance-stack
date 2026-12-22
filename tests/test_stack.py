import math

import pytest

from tolstack import (Dim, Mulberry32, allocate, analyse, cpk, it_value, linearise, monte_carlo,
                      nearest_grade, normal_yield, sensitivities, tolerance_unit)
from tolstack.core import draw


def stack():
    return [Dim("A", 57.0, 0.10, 0.0, +1), Dim("B", 15.0, 0.0, -0.12, -1),
            Dim("S", 25.0, 0.05, -0.05, -1), Dim("C", 15.0, 0.0, -0.12, -1),
            Dim("R", 1.75, 0.0, -0.06, -1)]


def test_worst_case_is_the_extreme_parts():
    s = stack()
    r = analyse(s)
    # assemble the extremes by hand
    hi = sum(d.nominal + (d.upper if d.sens > 0 else d.lower) for d in s if d.sens > 0) \
        - sum(d.nominal + d.lower for d in s if d.sens < 0)
    lo = sum(d.nominal + d.lower for d in s if d.sens > 0) - sum(d.nominal + d.upper for d in s if d.sens < 0)
    assert r.wc_max == pytest.approx(hi, abs=1e-12)
    assert r.wc_min == pytest.approx(lo, abs=1e-12)
    assert r.nominal == pytest.approx(0.25)
    assert r.mid == pytest.approx(0.45)


def test_rss_and_sigma_for_three_sigma_parts():
    r = analyse(stack())
    assert r.rss_half == pytest.approx(math.sqrt(0.05**2 + 0.06**2 + 0.05**2 + 0.06**2 + 0.03**2))
    assert 3 * r.sigma == pytest.approx(r.rss_half)          # Cp = 1: RSS is the +-3 sigma band


def test_distribution_sigmas():
    assert Dim.sym("u", 10, 0.3, dist="uniform").sigma == pytest.approx(0.3 / math.sqrt(3))
    assert Dim.sym("t", 10, 0.3, dist="triangular").sigma == pytest.approx(0.3 / math.sqrt(6))
    assert Dim.sym("n", 10, 0.3, cp=1.5).sigma == pytest.approx(0.3 / 4.5)


def test_contributions_sum_to_100():
    r = analyse(stack())
    assert sum(c.worst_case for c in r.contributions) == pytest.approx(100)
    assert sum(c.variance for c in r.contributions) == pytest.approx(100)


def test_mean_shift_moves_the_mean_only():
    s = stack()
    s[0] = Dim("A", 57.0, 0.10, 0.0, +1, shift=0.3)
    r0, r1 = analyse(stack()), analyse(s)
    assert r1.mean - r0.mean == pytest.approx(0.3 * 0.05)
    assert r1.sigma == pytest.approx(r0.sigma)
    assert r1.wc_max == pytest.approx(r0.wc_max)


def test_rejects_bad_input():
    with pytest.raises(ValueError):
        Dim("x", 1, -0.1, 0.1)
    with pytest.raises(ValueError):
        Dim("x", 1, 0.1, -0.1, dist="gamma")
    with pytest.raises(ValueError):
        analyse([])


def test_mulberry32_reference_values():
    # first outputs of mulberry32(1) in JavaScript
    r = Mulberry32(1)
    assert [r.u32() for _ in range(3)] == [2693262067, 11749833, 2265367787]


@pytest.mark.parametrize("dist", ["normal", "uniform", "triangular"])
def test_draws_have_the_right_moments(dist):
    d = Dim("x", 10.0, 0.2, -0.1, dist=dist, shift=0.25)
    rng = Mulberry32(11)
    xs = [draw(d, rng) for _ in range(200_000)]
    m = sum(xs) / len(xs)
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))
    assert m == pytest.approx(d.mean, abs=4 * d.sigma / math.sqrt(len(xs)))
    assert sd == pytest.approx(d.sigma, rel=0.01)
    if dist != "normal":
        assert d.mean - d.half <= min(xs) and max(xs) <= d.mean + d.half


def test_monte_carlo_matches_the_statistical_result():
    s = stack()
    r = analyse(s)
    mc = monte_carlo(s, 100_000, seed=5, lsl=0.30, usl=0.60)
    assert mc.mean == pytest.approx(r.mean, abs=4 * r.sigma / math.sqrt(mc.n))
    assert mc.sigma == pytest.approx(r.sigma, rel=0.01)
    # normal parts: the gap is exactly normal, so the yields agree to sampling error
    p = normal_yield(r, 0.30, 0.60)
    assert mc.inside == pytest.approx(p, abs=4 * math.sqrt(p * (1 - p) / mc.n))
    assert r.wc_min <= mc.lo and mc.hi <= r.wc_max + 1  # no assembly beyond physics (normal tails aside)


def test_monte_carlo_is_reproducible():
    a = monte_carlo(stack(), 2000, seed=9, keep=10)
    b = monte_carlo(stack(), 2000, seed=9, keep=10)
    assert a.samples == b.samples and a.sigma == b.sigma


def test_uniform_parts_never_leave_the_worst_case_band():
    s = [Dim.sym(f"p{i}", 10, 0.1, sens=(-1) ** i, dist="uniform") for i in range(4)]
    r = analyse(s)
    mc = monte_carlo(s, 50_000, seed=2)
    assert r.wc_min <= mc.lo and mc.hi <= r.wc_max


def test_cpk_and_yield():
    r = analyse([Dim.sym("x", 0.0, 0.3)])          # sigma 0.1
    assert cpk(r, -0.3, 0.3) == pytest.approx(1.0)
    assert normal_yield(r, -0.3, 0.3) == pytest.approx(0.9973002, abs=1e-6)
    assert normal_yield(r, None, 0.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        cpk(r, None, None)


def test_sensitivities_match_the_derivative():
    dims = [Dim.sym("W", 70.0, 0.05), Dim.sym("L", 80.0, 0.1), Dim.sym("th", math.radians(30), 0.01)]
    f = lambda x: x[0] - x[1] * math.cos(x[2])
    a = sensitivities(f, dims)
    th = math.radians(30)
    assert a == pytest.approx([1.0, -math.cos(th), 80 * math.sin(th)], rel=1e-7)
    lin = analyse(linearise(f, dims))
    mc = monte_carlo(dims, 100_000, seed=4, f=f)
    assert mc.sigma == pytest.approx(lin.sigma, rel=0.02)    # small tolerances: linear is good


def test_linear_f_gives_the_same_monte_carlo():
    s = stack()
    f = lambda x: sum(d.sens * v for d, v in zip(s, x))
    a, b = monte_carlo(s, 5000, seed=1), monte_carlo(s, 5000, seed=1, f=f)
    assert a.mean == pytest.approx(b.mean, abs=1e-12) and a.sigma == pytest.approx(b.sigma, rel=1e-9)


# --- ISO 286 tolerance units and allocation ---------------------------------------

# (grade, size inside the range, published table value in micrometres)
TABLE = [(6, 15, 11), (6, 25, 13), (6, 40, 16), (6, 60, 19), (6, 100, 22),
         (7, 15, 18), (7, 25, 21), (7, 40, 25), (7, 60, 30), (7, 100, 35), (7, 150, 40),
         (8, 25, 33), (8, 40, 39), (8, 60, 46), (8, 100, 54),
         (9, 40, 62), (9, 60, 74), (11, 40, 160), (11, 60, 190)]


@pytest.mark.parametrize("grade,size,table", TABLE)
def test_it_values_match_the_iso_table_within_its_rounding(grade, size, table):
    v = it_value(grade, size)
    assert abs(v - table) <= max(1.0, 0.05 * table)


def test_tolerance_unit_example():
    # 18-30 mm: D = sqrt(18*30) = 23.24 mm
    assert tolerance_unit(25) == pytest.approx(0.45 * 23.2379 ** (1 / 3) + 0.0232379, rel=1e-5)
    with pytest.raises(ValueError):
        tolerance_unit(600)


def test_nearest_grade():
    assert nearest_grade(0.021, 25)[0] == 7
    assert nearest_grade(0.160, 40)[0] == 11


@pytest.mark.parametrize("method", ["worst", "rss"])
@pytest.mark.parametrize("rule", ["proportional", "iso"])
def test_allocation_hits_the_target(method, rule):
    s = stack()
    out = allocate(s, 0.2, method=method, rule=rule, fixed=("B", "C"))
    r = analyse(out)
    assert (r.wc_half if method == "worst" else r.rss_half) == pytest.approx(0.2)
    for d0, d1 in zip(s, out):
        assert (d0.upper + d0.lower) / 2 == pytest.approx((d1.upper + d1.lower) / 2)   # centre kept
        if d0.name in ("B", "C"):
            assert d1 == d0
    if rule == "iso":                                 # all free parts in the same grade
        ratios = {round(2 * d.half * 1000 / it_value(7, d.nominal), 9) for d in out if d.name not in "BC"}
        assert len(ratios) == 1


def test_allocation_refuses_an_impossible_budget():
    with pytest.raises(ValueError):
        allocate(stack(), 0.1, method="worst", fixed=("B", "C"))   # bearings alone use 0.12


def test_command_line(capsys):
    from pathlib import Path

    from tolstack.__main__ import main
    csv_path = Path(__file__).resolve().parent.parent / "examples" / "shaft-play.csv"
    assert main([str(csv_path), "--lsl", "0.05", "--usl", "0.6", "--n", "2000"]) == 0
    out = capsys.readouterr().out
    assert "0.2000 .. 0.7000" in out and "retaining ring" in out


def test_csv_as_european_excel_writes_it(tmp_path):
    from tolstack.__main__ import read_csv
    plain, excel = tmp_path / "a.csv", tmp_path / "b.csv"
    plain.write_text("name,nominal,upper,lower,sens,dist\nA,57.00,0.10,0.00,1,normal\nB,15,0,-0.12,-1,uniform\n")
    excel.write_bytes("\ufeffName;Nominal;Upper;Lower;Sens;Dist\r\nA;57,00;0,10;0,00;1;normal\r\nB;15;0;-0,12;-1;uniform\r\n;;;;;\r\n"
                      .encode("utf-8"))
    assert read_csv(str(plain)) == read_csv(str(excel))


def test_csv_errors_name_the_line_and_the_column(tmp_path):
    from tolstack.__main__ import main, read_csv
    f = tmp_path / "c.csv"
    f.write_text("name,nominal,upper,lower\nA,57,0.1,0\nB,fifteen,0,-0.1\n")
    with pytest.raises(ValueError, match="line 3: nominal"):
        read_csv(str(f))
    f.write_text("name,size\nA,57\n")
    with pytest.raises(ValueError, match="nominal, upper, lower"):
        read_csv(str(f))
    with pytest.raises(SystemExit):
        main([str(f)])
