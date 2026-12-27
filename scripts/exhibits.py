"""Regenerate the manuscript from the saved simulation draws."""

from pathlib import Path

import numpy as np
from plot_style import plot_simulation

TABS = Path(__file__).resolve().parents[1] / "tabs"

METHODS = {
    "ols": "Unadjusted OLS",
    "pca": "DML with uncentered PCA",
    "mean": "DML with mean-shift",
    "multi": "Multi-concept DML, pseudoinverse",
}


def read(name):
    return np.genfromtxt(
        TABS / (name + ".csv"),
        delimiter=",",
        names=True,
        dtype=None,
        encoding="utf8",
        deletechars="",
    )


def stats(rows, target):
    error = rows[target + "_error"]
    return (
        np.mean(error),
        np.sqrt(np.mean(error**2)),
        100 * np.mean(rows[target + "_covered"]),
    )


def simulation_exhibits():
    diagnostics = read("diagnostics")
    stage1_rows = {
        k: diagnostics[diagnostics["regime"] == k]
        for k in np.unique(diagnostics["regime"])
    }
    runs = read("simulation")
    groups = {k: runs[runs["method"] == k] for k in METHODS}
    original = groups["mean"]
    n_sims = len(original)
    theta_true = original["fixed"][0]
    m = original["pairs"][0]
    d = diagnostics["dimension"][0]
    n = diagnostics["observations"][0]
    if not all(
        len(r) == n_sims
        and np.all(r["fixed"] == theta_true)
        and np.array_equal(r["seed"], original["seed"])
        for r in groups.values()
    ):
        raise ValueError("All specifications must use the same seeds and fixed target")
    t1_hdr = (
        r"Minimal-Pair Regime & $R_1^2$ & "
        r"$\cos(\hat{u}_{\mathrm{PCA}}, u_C^*)$ & "
        r"$\cos(\hat{u}_{\mathrm{mean}}, u_C^*)$ & "
        r"Split (PCA) & Split (Mean) & Pass \\"
    )
    t1_lines = [
        r"\begin{tabular}{@{}l rrrrrr@{}}",
        r"\toprule",
        t1_hdr,
        r"\midrule",
    ]
    labels_s1 = {
        "clean": "Clean low-rank shift",
        "high_var_noise": "High-variance nuisance edit noise",
        "curved_no_subspace": "Dispersed edits",
    }
    for key, label in labels_s1.items():
        d_row = stage1_rows[key]
        pg = f"{100.0 * np.mean(d_row['pass_gate']):.0f}\\%"
        recovery = (
            f"{np.mean(d_row['cos_pca_true']):.2f} & "
            f"{np.mean(d_row['cos_mean_true']):.2f}"
        )
        if key == "curved_no_subspace":
            recovery = "-- & --"
        t1_lines.append(
            f"{label} & {np.mean(d_row['r2']):.2f} & "
            f"{recovery} & "
            f"{np.mean(d_row['split_pca']):.2f} & "
            f"{np.mean(d_row['split_mean']):.2f} & {pg} \\\\"
        )
    t1_lines.extend([r"\bottomrule", r"\end{tabular}"])
    (TABS / "table1_stage1.tex").write_text("\n".join(t1_lines) + "\n")

    s1c = stage1_rows["clean"]
    s1n = stage1_rows["high_var_noise"]
    s1d = stage1_rows["curved_no_subspace"]

    macros = [
        f"\\newcommand{{\\simNReps}}{{{n_sims}}}",
        f"\\newcommand{{\\simDim}}{{{d}}}",
        f"\\newcommand{{\\simPairs}}{{{m}}}",
        f"\\newcommand{{\\simObs}}{{{n}}}",
        f"\\newcommand{{\\simTrueTheta}}{{{theta_true:.2f}}}",
        f"\\newcommand{{\\simCleanCosMean}}{{{np.mean(s1c['cos_mean_true']):.2f}}}",
        f"\\newcommand{{\\simCleanSplitMean}}{{{np.mean(s1c['split_mean']):.2f}}}",
        f"\\newcommand{{\\simNoisyROne}}{{{np.mean(s1n['r2']):.2f}}}",
        f"\\newcommand{{\\simNoisySplitPca}}{{{np.mean(s1n['split_pca']):.2f}}}",
        f"\\newcommand{{\\simNoisyCosPca}}{{{np.mean(s1n['cos_pca_true']):.2f}}}",
        f"\\newcommand{{\\simNoisyCosMean}}{{{np.mean(s1n['cos_mean_true']):.2f}}}",
        f"\\newcommand{{\\simNoisySplitMean}}{{{np.mean(s1n['split_mean']):.2f}}}",
        f"\\newcommand{{\\simDispROne}}{{{np.mean(s1d['r2']):.2f}}}",
        f"\\newcommand{{\\simDispSplitMean}}{{{np.mean(s1d['split_mean']):.2f}}}",
        f"\\newcommand{{\\simDispSplitPca}}{{{np.mean(s1d['split_pca']):.2f}}}",
    ]

    def macro(key, value):
        macros.append(r"\newcommand{\sim" + key + "}{" + str(value) + "}")

    for key, prefix in zip(METHODS, ("Ols", "Pca", "Mean", "Obl")):
        row = groups[key]
        bias, rmse, cov = stats(row, "fixed")
        macro(prefix + "Bias", f"{bias:+.3f}")
        macro(prefix + "Rmse", f"{rmse:.3f}")
        macro(prefix + "Cov", f"{cov:.2f}")
        if key != "ols":
            macro(prefix + "RTwo", f"{row['r2'].mean():.2f}")
    for key in ("fixed", "learned", "joint", "pivot"):
        macro(key.capitalize() + "Hits", int(original[key + "_covered"].sum()))
        macro(key.capitalize() + "Rate", f"{100*original[key+'_covered'].mean():.2f}")
    macro("LearnedSD", f"{original['learned'].std():.3f}")
    macro("LearnedMean", f"{original['learned'].mean():.3f}")
    macro("HalfWidth", f"{1.96 * original['se'].mean():.3f}")
    for key, name in zip(labels_s1, ("Clean", "Noisy", "Disp")):
        macro(name + "Pass", f"{100*stage1_rows[key]['pass_gate'].mean():.0f}")

    table = [
        r"\begin{tabular}{@{}l rrr rrr r@{}}",
        r"\toprule",
        r"& \multicolumn{3}{c}{Fixed concept}"
        r" & \multicolumn{3}{c}{Learned direction} & \\",
        r"\cmidrule(lr){2-4}\cmidrule(lr){5-7}",
        r"Estimator & Bias & RMSE & Cov. (\%) & Bias & RMSE & Cov. (\%) & $R^2$ \\",
        r"\midrule",
    ]

    def cells(row, target):
        b, r, c = stats(row, target)
        return f"{b:+.3f} & {r:.3f} & {c:.2f}"

    for key, label in METHODS.items():
        row = groups[key]
        r2 = "--" if key == "ols" else f"{row['r2'].mean():.2f}"
        learned = cells(row, "learned")
        if key == "multi":
            table.extend(
                [r"\midrule", r"\multicolumn{8}{l}{\emph{Two known directions}} \\"]
            )
            learned = "-- & -- & --"
        table.append(f"{label} & {cells(row, 'fixed')} & {learned} & {r2} " + r"\\")
    table.extend([r"\bottomrule", r"\end{tabular}"])
    (TABS / "table2_stage2.tex").write_text("\n".join(table) + "\n")

    other = read("sensitivity")
    validation = read("validation")
    macro("ValidationHits", int(validation["pivot_covered"].sum()))
    table = [
        r"\begin{tabular}{@{}l rr rr rr rr@{}}",
        r"\toprule",
        r"& & & \multicolumn{2}{c}{Stage 2 only}"
        r" & \multicolumn{2}{c}{Delta method}"
        r" & \multicolumn{2}{c}{Gaussian simulation} \\",
        r"\cmidrule(lr){4-5}\cmidrule(lr){6-7}\cmidrule(lr){8-9}",
        r"Sample & Pairs & Bias & Cov. (\%) & Width"
        r" & Cov. (\%) & Width & Cov. (\%) & Width \\",
        r"\midrule",
    ]

    def interval_row(label, row):
        count = row["pairs"][0]
        b, _, c = stats(row, "fixed")
        delta = 100 * row["joint_covered"].mean()
        pivot = 100 * row["pivot_covered"].mean()
        width = (row["pivot_high"] - row["pivot_low"]).mean()
        return (
            f"{label} & {count:,} & {b:+.3f} & {c:.2f} & {3.92*row['se'].mean():.3f}"
            f" & {delta:.2f} & {3.92*row['joint_se'].mean():.3f} & {pivot:.2f}"
            f" & {width:.3f} " + r"\\"
        )

    table.append(interval_row("Table 2", original))
    table.append(r"\midrule")
    for size in np.unique(other["pairs"]):
        table.append(interval_row("Sensitivity", other[other["pairs"] == size]))
    table.extend(
        [
            r"\midrule",
            interval_row("Validation", validation),
            r"\bottomrule",
            r"\end{tabular}",
        ]
    )
    (TABS / "intervals.tex").write_text("\n".join(table) + "\n")
    (TABS / "macros_sim.tex").write_text("\n".join(macros) + "\n")
    plot_simulation(stage1_rows, labels_s1, groups, METHODS)


if __name__ == "__main__":
    simulation_exhibits()
