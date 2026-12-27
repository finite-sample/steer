"""Monte Carlo simulation for One Concept at a Time (steer).

Generates tabs/table1_stage1.tex, tabs/table2_stage2.tex,
tabs/macros_sim.tex, and figs/fig1_simulation.pdf from one computed source.
"""

import csv
from pathlib import Path

import numpy as np
from estimation import (
    coordinates,
    dml_partially_linear,
    mean_intervals,
    ols_unadjusted,
    unit,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if HERE.name == "scripts" else HERE
TABS = ROOT / "tabs"
FIGS = ROOT / "figs"
TABS.mkdir(exist_ok=True)
FIGS.mkdir(exist_ok=True)


def orthonormal_columns(d, k, rng):
    mat = rng.standard_normal((d, k))
    q, _ = np.linalg.qr(mat)
    return q[:, :k]


def principal_angle_cos(u_a, u_b):
    u_a = u_a / np.linalg.norm(u_a)
    u_b = u_b / np.linalg.norm(u_b)
    return float(np.abs(np.dot(u_a, u_b)))


def estimate_stage1(delta_h, rng):
    """Return uncentered PCA u1, mean-direction u_mean, and diagnostics."""
    _, m = delta_h.shape
    s_mat = (delta_h @ delta_h.T) / m
    evals, evecs = np.linalg.eigh(s_mat)
    idx = np.argsort(evals)[::-1]
    evals = evals[idx]
    u_pca = evecs[:, idx[0]]

    mean_vec = delta_h.mean(axis=1)
    u_mean = unit(mean_vec)
    if np.dot(u_pca, u_mean) < 0:
        u_pca = -u_pca

    r2_pca = float(evals[0] / np.sum(evals))
    cos_pca, cos_mean = [], []
    half = m // 2
    for _ in range(20):
        perm = rng.permutation(m)
        h1, h2 = delta_h[:, perm[:half]], delta_h[:, perm[half:]]
        _, v1 = np.linalg.eigh((h1 @ h1.T) / h1.shape[1])
        _, v2 = np.linalg.eigh((h2 @ h2.T) / h2.shape[1])
        cos_pca.append(principal_angle_cos(v1[:, -1], v2[:, -1]))
        cos_mean.append(principal_angle_cos(h1.mean(axis=1), h2.mean(axis=1)))

    split_mean_val = float(np.mean(cos_mean))
    return {
        "u_pca": u_pca,
        "u_mean": u_mean,
        "r2_1": r2_pca,
        "split_cos_pca": float(np.mean(cos_pca)),
        "split_cos_mean": split_mean_val,
        "pass_gate": float(split_mean_val >= 0.70),
    }


def score(seed, method, m, estimate, se, fixed, learned, r2=None, pair_se=None):
    """Hold the estimate and interval fixed while changing only the reference."""
    row = dict(
        seed=seed,
        method=method,
        pairs=m,
        estimate=estimate,
        se=se,
        fixed=fixed,
        learned=learned,
        r2=r2,
        pair_se=pair_se,
    )
    if not np.all(np.isfinite([estimate, se, fixed, learned])) or se <= 0:
        raise ValueError("A finite estimate and positive standard error are required")
    for key in ("fixed", "learned"):
        error = estimate - row[key]
        row[key + "_error"] = error
        row[key + "_covered"] = int(abs(error) <= 1.96 * se)
    row["joint_se"] = None
    row["joint_covered"] = None
    if pair_se is not None:
        if not np.isfinite(pair_se) or pair_se < 0:
            raise ValueError("Invalid pair standard error")
        row["joint_se"] = np.hypot(se, pair_se)
        row["joint_covered"] = int(abs(row["fixed_error"]) <= 1.96 * row["joint_se"])
    row.update(pivot_low=None, pivot_high=None, pivot_covered=None)
    return row


def fit_direction(h, y, u):
    z, r = coordinates(h, u)
    th, se, r2 = dml_partially_linear(y, z, r)
    return th[0], se[0], r2[0]


def fit_mean(seed, edits, h, y, beta, fixed):
    u = unit(edits.mean(1))
    th, se, r2 = fit_direction(h, y, u)
    m = edits.shape[1]
    pair_se, low, high = mean_intervals(
        edits, h, y, th, se, np.random.default_rng([seed, m, 8301])
    )
    row = score(seed, "mean", m, th, se, fixed, u @ beta, r2, pair_se)
    row.update(pivot_low=low, pivot_high=high, pivot_covered=int(low <= fixed <= high))
    return row


def sensitivity(n_sims, d, n, theta_true, start=10000, sizes=(20, 80, 320, 1280)):
    """New draws, separate from the original experiment. Share outcomes across m."""
    for seed in range(start, start + n_sims):
        rng = np.random.default_rng(seed)
        c, u, w = orthonormal_columns(d, 3, rng).T
        x, v, e = rng.standard_normal((3, n))
        h = (
            np.outer(0.8 * x + 0.6 * v + e, c)
            + np.outer(v, u)
            + np.outer(x, w)
            + 0.3 * rng.standard_normal((n, d))
        )
        beta = theta_true * c + u + 1.2 * w
        y = h @ beta + rng.standard_normal(n)
        m = max(sizes)
        edits = (
            np.outer(c, 1 + 0.15 * rng.standard_normal(m))
            + np.outer(u, 1.8 * rng.standard_normal(m))
            + 0.15 * rng.standard_normal((d, m))
        )
        for size in sizes:
            yield fit_mean(seed, edits[:, :size], h, y, beta, theta_true)


def write_csv(path, records):
    rows = iter(records)
    first = next(rows)
    with path.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=list(first), lineterminator=chr(10))
        writer.writeheader()
        writer.writerow(first)
        writer.writerows(rows)


def run_simulations(n_sims=400, d=64, m=80, n=600, theta_true=1.5):
    stage1_rows = {
        reg: {
            "r2": [],
            "cos_pca_true": [],
            "cos_mean_true": [],
            "split_pca": [],
            "split_mean": [],
            "pass_gate": [],
        }
        for reg in ("clean", "high_var_noise", "curved_no_subspace")
    }
    rows = []
    for sim in range(n_sims):
        seed = sim + 100
        rng = np.random.RandomState(seed)
        basis = orthonormal_columns(d, 5, rng)
        u_c1 = basis[:, 0]
        u_nuis = basis[:, 1]
        u_conf = basis[:, 2]
        u_c2 = np.cos(np.pi / 4) * u_c1 + np.sin(np.pi / 4) * basis[:, 3]

        # Regime A: Clean rank-1 shift + isotropic small edit noise
        amp_a = 1.0 + 0.2 * rng.randn(m)
        dh_clean = np.outer(u_c1, amp_a) + 0.15 * rng.randn(d, m)
        s1_clean = estimate_stage1(dh_clean, rng)
        row_a = stage1_rows["clean"]
        row_a["r2"].append(s1_clean["r2_1"])
        row_a["cos_pca_true"].append(principal_angle_cos(s1_clean["u_pca"], u_c1))
        row_a["cos_mean_true"].append(principal_angle_cos(s1_clean["u_mean"], u_c1))
        row_a["split_pca"].append(s1_clean["split_cos_pca"])
        row_a["split_mean"].append(s1_clean["split_cos_mean"])
        row_a["pass_gate"].append(s1_clean["pass_gate"])

        # Regime B: Mean shift along u_c1, high zero-mean noise along u_nuis
        dh_noisy = (
            np.outer(u_c1, 1.0 + 0.15 * rng.randn(m))
            + np.outer(u_nuis, 1.8 * rng.randn(m))
            + 0.15 * rng.randn(d, m)
        )
        s1_noisy = estimate_stage1(dh_noisy, rng)
        row_b = stage1_rows["high_var_noise"]
        row_b["r2"].append(s1_noisy["r2_1"])
        row_b["cos_pca_true"].append(principal_angle_cos(s1_noisy["u_pca"], u_c1))
        row_b["cos_mean_true"].append(principal_angle_cos(s1_noisy["u_mean"], u_c1))
        row_b["split_pca"].append(s1_noisy["split_cos_pca"])
        row_b["split_mean"].append(s1_noisy["split_cos_mean"])
        row_b["pass_gate"].append(s1_noisy["pass_gate"])

        # The dispersed regime has no population mean direction.
        rand_dirs = orthonormal_columns(d, 15, rng)
        dh_curved = rand_dirs @ rng.randn(15, m) + 0.2 * rng.randn(d, m)
        s1_curved = estimate_stage1(dh_curved, rng)
        row_c = stage1_rows["curved_no_subspace"]
        row_c["r2"].append(s1_curved["r2_1"])
        row_c["cos_pca_true"].append(principal_angle_cos(s1_curved["u_pca"], u_c1))
        row_c["cos_mean_true"].append(principal_angle_cos(s1_curved["u_mean"], u_c1))
        row_c["split_pca"].append(s1_curved["split_cos_pca"])
        row_c["split_mean"].append(s1_curved["split_cos_mean"])
        row_c["pass_gate"].append(s1_curved["pass_gate"])

        # Stage 2 Observational DGP
        conf = rng.randn(n)
        nuis = rng.randn(n)
        c1_lat = 0.8 * conf + 0.6 * nuis + rng.randn(n)
        c2_lat = 0.5 * conf + rng.randn(n)

        h_obs = (
            np.outer(c1_lat, u_c1)
            + np.outer(nuis, u_nuis)
            + np.outer(conf, u_conf)
            + 0.3 * rng.randn(n, d)
        )
        beta_h = theta_true * u_c1 + 1.2 * u_conf + 1.0 * u_nuis
        y_obs = h_obs @ beta_h + rng.randn(n)

        u_mean = s1_noisy["u_mean"]
        ols, se = ols_unadjusted(y_obs, h_obs @ u_mean)
        rows.append(score(seed, "ols", m, ols, se, theta_true, u_mean @ beta_h))
        u_pca = s1_noisy["u_pca"]
        th, se, r2 = fit_direction(h_obs, y_obs, u_pca)
        rows.append(score(seed, "pca", m, th, se, theta_true, u_pca @ beta_h, r2))
        rows.append(fit_mean(seed, dh_noisy, h_obs, y_obs, beta_h, theta_true))

        # Multi-concept DGP (two non-orthogonal concepts, cos = 0.707)
        theta2_true = -1.0
        u_multi = np.column_stack([u_c1, u_c2])
        u_dual = np.linalg.pinv(u_multi).T
        c1_term = theta_true * u_dual[:, 0]
        c2_term = theta2_true * u_dual[:, 1]
        beta_h_multi = c1_term + c2_term + 1.2 * u_conf
        h_multi = (
            np.outer(c1_lat, u_c1)
            + np.outer(c2_lat, u_c2)
            + np.outer(conf, u_conf)
            + 0.3 * rng.randn(n, d)
        )
        y_multi = h_multi @ beta_h_multi + rng.randn(n)

        th, se, r2 = fit_direction(h_multi, y_multi, u_multi)
        # Both columns are supplied by the generator. No estimated direction.
        rows.append(
            score(seed, "multi", 0, th, se, theta_true, u_c1 @ beta_h_multi, r2)
        )

    return stage1_rows, rows


def main():
    reps, d, n, truth = 400, 64, 600, 1.5
    first, rows = run_simulations(reps, d, 80, n, truth)
    write_csv(TABS / "simulation.csv", rows)
    write_csv(
        TABS / "diagnostics.csv",
        (
            dict(
                seed=i + 100,
                regime=regime,
                dimension=d,
                observations=n,
                **{k: vals[i] for k, vals in measures.items()}
            )
            for regime, measures in first.items()
            for i in range(len(measures["r2"]))
        ),
    )
    write_csv(TABS / "sensitivity.csv", sensitivity(reps, d, n, truth))
    write_csv(TABS / "validation.csv", sensitivity(reps, d, n, truth, 20000, (80,)))
    from exhibits import simulation_exhibits

    simulation_exhibits()


if __name__ == "__main__":
    main()
