"""Shared labels and vector exhibits for the paper."""

from pathlib import Path

import altair as alt
import numpy as np

FIGS = Path(__file__).resolve().parents[1] / "figs"
INK = "#233342"
BLUE = "#175884"
EMPIRICAL_LABELS = {
    "ols_pol": "Unadjusted OLS",
    "dml_pol": "5-fold DML (minimal pairs)",
    "dml_obl": "Multi-concept DML (politeness given urgency)",
    "dml_probe": "Cross-corpus supervised probe (DML)",
    "dml_implicit": "No listed keywords (DML)",
    "ols_plu": "Plurality (OLS)",
    "dml_plu": "Plurality (DML)",
}


def panel(rows, title, xlabel, domain, width, reference=0, labels=True):
    data = alt.Data(values=rows)
    scale = alt.Scale(domain=domain, nice=False)
    order = [r["label"] for r in rows]
    y = alt.Y(
        "label:N",
        sort=order,
        title=None,
        axis=alt.Axis(labels=labels, ticks=False, domain=False, labelLimit=400),
    )
    axis = alt.Axis(tickCount=6, grid=True, titlePadding=8)
    x = alt.X("value:Q", title=xlabel, scale=scale, axis=axis)
    base = alt.Chart(data)
    rule = (
        alt.Chart(alt.Data(values=[{"ref": reference}]))
        .mark_rule(color="#6B727A", strokeDash=[4, 3])
        .encode(x=alt.X("ref:Q", scale=scale, title=xlabel, axis=axis))
    )
    dots = base.mark_circle(size=64, color=BLUE, opacity=1).encode(x=x, y=y)
    layers = [rule]
    if "low" in rows[0]:
        layers.append(
            base.mark_rule(color=BLUE, strokeWidth=2).encode(
                y=y, x=alt.X("low:Q", scale=scale, title=xlabel, axis=axis), x2="high:Q"
            )
        )
    layers.append(dots)
    return alt.layer(*layers).properties(title=title, width=width, height=alt.Step(26))


def save(chart, file):
    (
        chart.configure_view(stroke=None)
        .configure_title(anchor="start", fontSize=15, offset=10, color=INK)
        .configure_axis(
            gridColor="#E3E8ED",
            domainColor="#9AA7B0",
            labelFontSize=13,
            titleFontSize=13,
            labelColor=INK,
            titleColor=INK,
            labelPadding=6,
            titleFontWeight="normal",
        )
        .save(FIGS / file)
    )


def plot_simulation(stage1, regimes, groups, methods):
    a = [
        dict(label=label, value=stage1[k]["split_mean"].mean())
        for k, label in regimes.items()
    ]
    b = []
    for key, label in methods.items():
        errors = groups[key]["fixed_error"]
        low, high = np.quantile(errors, [0.025, 0.975])
        b.append(dict(label=label, value=errors.mean(), low=low, high=high))
    gate = panel(
        a,
        "A. Stage 1",
        "Split-half stability of the mean direction",
        [-0.02, 1.02],
        410,
        reference=0.70,
    )
    error = panel(
        b,
        "B. Stage 2",
        "Estimation error relative to the fixed concept",
        limits(b),
        410,
    )
    save(
        alt.vconcat(gate, error, spacing=22).resolve_scale(y="independent"),
        "fig1_simulation.pdf",
    )


def limits(rows):
    # Include zero and both endpoints even when a specification changes.
    low = min(0, min(r["low"] for r in rows))
    high = max(0, max(r["high"] for r in rows))
    pad = 0.04 * (high - low)
    return [low - pad, high + pad]


def plot_empirical(wiki, stack, n_wiki, n_stack):
    def rows(results):
        out = []
        for key, label in EMPIRICAL_LABELS.items():
            b, se = [float(np.ravel(v)[0]) for v in results[key][:2]]
            out.append(
                dict(label=label, value=b, low=b - 1.96 * se, high=b + 1.96 * se)
            )
        return out

    a, b = rows(wiki), rows(stack)
    both = limits(a + b)
    units = "Rating SD per SD in the score"
    wiki_plot = panel(a, f"A. Wikipedia (N = {n_wiki:,})", units, both, 220)
    stack_plot = panel(
        b, f"B. Stack Exchange (N = {n_stack:,})", units, both, 220, labels=False
    )
    save(alt.hconcat(wiki_plot, stack_plot, spacing=18), "fig2_empirical.pdf")
