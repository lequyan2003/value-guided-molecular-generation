"""Figures of the report, generated from the shipped run records (no hand-made numbers).

usage: python scripts/make_report_figures.py [logs_dir=release_results/logs] [out_dir=docs/report/figures]
fig_main.pdf    reward against forward passes per molecule (SA and QED): every method of the comparison
fig_diag.pdf    (a) validity of SVDD-MLP against M, (b) value-function rank correlation against time
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from vgmg.eval.comparison import load_runs, runs_to_rows, summarize  # noqa: E402

INK, MUTED = "#0b0b0b", "#52514e"
# method label -> (colour, marker, legend text)
STYLE = {
    "unguided": ("#52514e", "o", "B1 unguided"),
    "best_of_n": ("#2a78d6", "s", "B2 best-of-$N$ (oracle)"),
    "svdd_pm": ("#1baf7a", "D", "SVDD-PM (no learned value)"),
    "svdd_value": ("#eb6834", "^", "SVDD-MLP, argmax ($M{=}10$)"),
    "svdd_value_gnn": ("#9a4fd1", "P", "SVDD-GNN"),
    "svdd_value_softmax_a0.1": ("#c9a227", "v", r"SVDD-MLP softmax $\alpha{=}0.1$"),
    "svdd_value_h4r2": ("#7a5230", "X", "SVDD-MLP refit (H4)"),
}


def _style_axes(ax) -> None:
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", color="#e5e4df", lw=0.8)
    ax.tick_params(colors=MUTED, labelsize=8)


def fig_main(table, out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.6), sharey=False)
    for ax, reward in zip(axes, ["sa", "qed"]):
        _style_axes(ax)
        for method, (color, marker, label) in STYLE.items():
            g = table[(table.reward == reward) & (table.method == method)]
            if method == "svdd_value":
                g = g[g.M == 10]
            elif method == "best_of_n":
                g = g.sort_values("nfe_per_molecule")
            if g.empty:
                continue
            ax.errorbar(g.nfe_per_molecule, g.reward_mean, yerr=g.reward_mean_std, color=color, marker=marker,
                        ms=6, lw=1.5 if method == "best_of_n" else 0, capsize=2, mec="white", mew=0.8, label=label)
        b1 = table[(table.reward == reward) & (table.method == "unguided")].iloc[0].reward_mean
        ax.axhline(b1, color=MUTED, lw=0.8, ls=":")
        ax.set_xscale("log")
        ax.set_xlabel("network forward passes per molecule", color=MUTED, fontsize=8)
        ax.set_title(f"{reward.upper()} reward", loc="left", fontsize=9, color=INK)
        ax.set_ylim(-0.04, 0.95 if reward == "sa" else 0.7)
    axes[0].set_ylabel("mean reward (invalid = 0)", color=MUTED, fontsize=8)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=3, frameon=False, fontsize=7, bbox_to_anchor=(0.5, -0.02))
    fig.tight_layout(rect=(0, 0.2, 1, 1))
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def fig_diag(table, runs, out: Path) -> None:
    fig, (a, b) = plt.subplots(1, 2, figsize=(3.4, 2.5))
    for ax in (a, b):
        _style_axes(ax)
    for reward, color, marker in [("sa", "#eb6834", "^"), ("qed", "#2a78d6", "o")]:
        g = table[(table.reward == reward) & (table.method == "svdd_value")].sort_values("M")
        a.errorbar(g.M, g.validity, yerr=g.validity_std, color=color, marker=marker, ms=5, lw=1.3, capsize=2,
                   label=reward.upper())
    a.axhline(table[table.method == "unguided"].validity.mean(), color=MUTED, ls=":", lw=0.8)
    a.set_xscale("log")
    a.set_xticks([1, 5, 10, 20])
    a.set_xticklabels(["1", "5", "10", "20"])
    a.set_xlabel("candidates $M$", fontsize=8, color=MUTED)
    a.set_ylabel("validity of SVDD-MLP", fontsize=8, color=MUTED)
    a.set_title("(a)", loc="left", fontsize=9)
    a.legend(frameon=False, fontsize=7)
    # (b) validation Spearman per time bin, mean over seeds, MLP value functions
    for reward, color, marker in [("sa", "#eb6834", "^"), ("qed", "#2a78d6", "o")]:
        curves = []
        for r in runs:
            if (r["method"] == "svdd_value" and r["reward"] == reward and r["M"] == 10 and r["selection"] != "softmax"
                    and "_gnn_" not in r["run_id"] and "_tag-" not in r["run_id"] and "_h4r" not in r["run_id"]
                    and "val" in r.get("value_fn", {})):
                curves.append([x["spearman"] for x in r["value_fn"]["val"]["by_time"]])
        c = np.array(curves)
        mid = np.array([0.1, 0.3, 0.5, 0.7, 0.9])
        b.errorbar(mid, c.mean(0), yerr=c.std(0, ddof=1), color=color, marker=marker, ms=5, lw=1.3, capsize=2,
                   label=f"{reward.upper()} ($n{{=}}{len(c)}$)")
    b.axhline(0, color=INK, lw=0.6)
    b.set_xticks([0.1, 0.5, 0.9])
    b.set_xlabel("noise level $t/T$", fontsize=8, color=MUTED)
    b.set_ylabel("Spearman($\\hat v$, realised reward)", fontsize=8, color=MUTED)
    b.set_title("(b)", loc="left", fontsize=9)
    b.legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    logs = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("release_results/logs")
    out = Path(sys.argv[2]) if len(sys.argv) > 2 else Path("docs/report/figures")
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(logs)
    table = summarize(runs_to_rows(runs))
    fig_main(table, out / "fig_main.pdf")
    fig_diag(table, runs, out / "fig_diag.pdf")
    print(json.dumps({"runs": len(runs), "out": str(out)}))


if __name__ == "__main__":
    main()
