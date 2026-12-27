import csv
from pathlib import Path

import numpy as np
import pytest
from empirical_politeness import random_direction_basis
from estimation import coordinates, dml_partially_linear, pair_variance, unit
from steer_simulation import run_simulations, score

TABS = Path(__file__).resolve().parents[1] / "tabs"


def read(name):
    with (TABS / name).open() as f:
        return list(csv.DictReader(f))


def test_same_interval_two_targets():
    row = score(103, "mean", 80, 1.686, 0.042, 1.50, 1.672)
    assert row["learned_covered"] == 1
    assert row["fixed_covered"] == 0
    assert row["fixed_error"] == pytest.approx(0.186)
    assert row["learned_error"] == pytest.approx(0.014)


def test_original_replication():
    _, rows = run_simulations(n_sims=1)
    mean = next(r for r in rows if r["method"] == "mean")
    # External audit, fitting the full residual matrix without reducing its rank.
    assert mean["estimate"] == pytest.approx(1.5336627481)
    assert mean["learned"] == pytest.approx(1.5570033556)
    assert mean["se"] == pytest.approx(0.0416024767)
    assert mean["joint_se"] > mean["se"]
    assert mean["pivot_low"] < mean["pivot_high"]


def test_published_intervals_from_raw_estimates():
    runs = read("simulation.csv")
    assert len(runs) == 1600
    for method, hits in {
        "ols": (0, 0),
        "pca": (0, 374),
        "mean": (130, 373),
        "multi": (375, 375),
    }.items():
        group = [r for r in runs if r["method"] == method]
        assert [int(r["seed"]) for r in group] == list(range(100, 500))
        for target, count in zip(("fixed", "learned"), hits):
            total = 0
            for r in group:
                assert float(r["fixed"]) == 1.5
                x, se, truth = [float(r[k]) for k in ("estimate", "se", target)]
                hit = x - 1.96 * se <= truth <= x + 1.96 * se
                assert int(r[target + "_covered"]) == hit
                assert float(r[target + "_error"]) == pytest.approx(x - truth)
                total += int(hit)
            assert total == count


def test_pair_intervals_and_new_seeds():
    original = [r for r in read("simulation.csv") if r["method"] == "mean"]
    fresh = read("validation.csv")
    sensitivity = read("sensitivity.csv")
    assert len(fresh) == len(original) == 400
    assert len(sensitivity) == 1600
    assert {int(r["seed"]) for r in fresh} == set(range(20000, 20400))
    assert {int(r["seed"]) for r in sensitivity} == set(range(10000, 10400))
    for r in original + fresh + sensitivity:
        se = np.hypot(float(r["se"]), float(r["pair_se"]))
        assert se == pytest.approx(float(r["joint_se"]))
        assert int(r["joint_covered"]) == (abs(float(r["estimate"]) - 1.5) <= 1.96 * se)
        low, high = float(r["pivot_low"]), float(r["pivot_high"])
        assert low < high
        assert int(r["pivot_covered"]) == (low <= 1.5 <= high)
    assert sum(int(r["joint_covered"]) for r in original) == 355
    assert sum(int(r["pivot_covered"]) for r in original) == 366
    assert sum(int(r["pivot_covered"]) for r in fresh) == 373


def test_derivative_by_differences():
    beta = np.array([0.4, -0.7, 1.2])
    mu = np.array([0.3, 1.1, -0.2])
    cov = np.diag([0.6, 0.1, 0.2])
    grad = []
    for step in np.eye(3) * 1e-6:
        grad.append(beta @ (unit(mu + step) - unit(mu - step)) / 2e-6)
    assert pair_variance(mu, cov, beta) == pytest.approx(grad @ cov @ grad)
    assert pair_variance(mu, cov, mu) == pytest.approx(0)
    with pytest.raises(ValueError):
        pair_variance(mu * 0, cov, beta)


def test_naive_projection_determines_score():
    h = np.random.default_rng(21).normal(size=(200, 4))
    u = np.array([[1, 0.6], [0, 0.8], [0, 0], [0, 0]])
    z, r = coordinates(h, u)
    assert np.allclose(z @ u.T + r, h)
    assert np.allclose(r @ u, 0)
    assert np.allclose(z[:, 1], h[:, 1] / 0.8)
    with pytest.raises(ValueError, match="independent variation"):
        dml_partially_linear(h[:, 3], h @ u, h - h @ u @ u.T)
    with pytest.raises(ValueError, match="linearly independent"):
        coordinates(h, u[:, [0, 0]])


def test_naive_leakage_can_be_partial():
    u = np.array([[1, 0.6, 0], [0, 0.8, 0], [0, 0, 1]])
    assert np.linalg.matrix_rank(np.eye(3) - u.T @ u) == 2


def test_directions_remain_in_data_span():
    h = np.random.default_rng(13).normal(size=(100, 5))
    h[:, 3:] = 0
    u = unit(h.mean(0))
    basis, p = random_direction_basis(h, u)
    assert basis.shape == (5, 3)
    draw = basis.T @ np.arange(5.0)
    v = basis @ unit(draw - p * (p @ draw))
    assert np.allclose(v[3:], 0)
    assert u @ v == pytest.approx(0)
    z, r = coordinates(h, v)
    dml_partially_linear(h[:, 2], z, r)
    invalid = unit(v + np.array([0.0, 0, 0, 1, 0]))
    z, r = coordinates(h, invalid)
    with pytest.raises(ValueError, match="independent variation"):
        dml_partially_linear(h[:, 2], z, r)


def test_learned_benchmarks_are_method_specific():
    _, rows = run_simulations(n_sims=1)
    ols, pca, mean, known = rows
    assert ols["learned"] == pytest.approx(mean["learned"])
    assert pca["learned"] == pytest.approx(1.03253451975)
    assert pca["learned_covered"] == 1
    assert pca["fixed_covered"] == 0
    assert known["learned"] == pytest.approx(known["fixed"])
    assert known["pairs"] == 0


def test_zero_signal_and_invalid_standard_errors():
    with pytest.raises(ValueError, match="nonzero"):
        unit(np.zeros(4))
    for se in (-1, 0, np.nan, np.inf):
        with pytest.raises(ValueError, match="standard error"):
            score(1, "mean", 80, 1.5, se, 1.5, 1.5)


def test_generated_exhibits_keep_benchmarks_separate():
    table = (TABS / "table2_stage2.tex").read_text()
    row = next(s for s in table.splitlines() if s.startswith("DML with mean-shift"))
    assert row.split(" & ")[1:7] == [
        "-0.044",
        "0.204",
        "32.50",
        "+0.004",
        "0.047",
        "93.25",
    ]
    assert "Fixed concept" in table and "Learned direction" in table
    assert "Gaussian simulation" in (TABS / "intervals.tex").read_text()
