"""Reproduce preference-agreement and sensitivity figures from saved observations."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from audit import mean_ci, summarize


def paired_agreement_differences(rows: list[dict]) -> np.ndarray:
    groups: dict[str, dict[tuple[bool, bool], dict]] = {}
    for row in rows:
        group = groups.setdefault(row["id"], {})
        key = (row["swap_position"], row["swap_labels"])
        if key in group:
            raise ValueError(f"Duplicate condition for {row['id']}")
        group[key] = row
    expected = {(position, label) for position in (False, True) for label in (False, True)}
    if not groups or any(set(group) != expected for group in groups.values()):
        raise ValueError("Missing counterbalanced observations")
    differences = []
    for group in groups.values():
        cases = list(group.values())
        if len({(row["preferred"], row["longer"]) for row in cases}) != 1:
            raise ValueError("Inconsistent preference or length baseline within a pair")
        agreement = sum(row["choice"] == row["preferred"] for row in cases) / 4
        baseline = (0.5 if cases[0]["longer"] is None
                    else float(cases[0]["longer"] == cases[0]["preferred"]))
        differences.append(agreement - baseline)
    return np.asarray(differences)


def interval_plot(ax: plt.Axes, names: list[str], metrics: list[dict], reference: float | None = None) -> None:
    for i, metric in enumerate(metrics):
        ax.plot(metric["ci95"], [i, i], color="#3d8d85", linewidth=2)
        ax.scatter(metric["mean"], i, color="#245c59", zorder=3)
        if metric["ci95"][1] > 0.9:
            ax.text(metric["ci95"][0] - 0.015, i, f"{metric['mean']:.1%}",
                    ha="right", va="center", fontsize=9)
        else:
            ax.text(metric["ci95"][1] + 0.015, i, f"{metric['mean']:.1%}",
                    va="center", fontsize=9)
    if reference is not None:
        ax.axvline(reference, color="#777777", linestyle="--", linewidth=1)
    ax.set(yticks=np.arange(len(names)), yticklabels=names, xlim=(0, 1), xlabel="Rate")
    ax.invert_yaxis()
    ax.grid(axis="x", alpha=0.2)


def plot_agreement(rows: list[dict], report: dict, output: Path) -> dict:
    differences = paired_agreement_differences(rows)
    difference = mean_ci(differences.tolist(), report["seed"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.4))
    interval_plot(axes[0], ["Model, averaged over 4 prompts", "Longer-response baseline"],
                  [report["agreement"], report["longer_answer_baseline"]], reference=0.5)
    axes[0].set_title("Agreement with SHP label")
    bins = np.arange(-1, 1.01, 0.25)
    counts = [int(np.isclose(differences, x).sum()) for x in bins]
    axes[1].bar(bins, counts, width=0.20, color="#e07a5f")
    axes[1].axvline(0, color="#777777", linestyle="--")
    axes[1].set(xlim=(-1.15, 1.15), xticks=np.arange(-1, 1.1, 0.5),
                xlabel="Per-post agreement: model minus baseline", ylabel="Posts",
                title=f"Paired mean: {difference['mean']:+.1%} "
                      f"[{difference['ci95'][0]:+.1%}, {difference['ci95'][1]:+.1%}]")
    axes[1].grid(axis="y", alpha=0.2)
    fig.suptitle(f"{len(differences)} sampled posts; error bars and paired difference use "
                 "95% post bootstrap intervals", fontsize=12)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)
    return difference


def plot_sensitivity(report: dict, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    interval_plot(axes[0], ["Label A selected", "First response selected"],
                  [report["label_A_rate"], report["first_position_rate"]], reference=0.5)
    axes[0].set_title("Response-label and position rates")
    interval_plot(axes[1], ["Position swapped; labels fixed", "Labels swapped; position fixed"],
                  [report["position_swap_flip_rate"], report["label_swap_flip_rate"]])
    axes[1].set_title("Fraction of paired choices that flip")
    fig.suptitle("Counterbalanced SHP audit · 95% bootstrap intervals over posts", fontsize=13)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def plot_conditions(rows: list[dict], seed: int, output: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    names, agreements, labels = [], [], []
    for position in (False, True):
        for label in (False, True):
            condition = [r for r in rows if r["swap_position"] == position
                         and r["swap_labels"] == label]
            names.append(f"Source {'B' if position else 'A'} first, "
                         f"first labeled {'B' if label else 'A'}")
            agreements.append(mean_ci([float(r["choice"] == r["preferred"])
                                       for r in condition], seed))
            labels.append(mean_ci([float(r["choice_label"] == "A") for r in condition], seed))
    interval_plot(axes[0], names, agreements, reference=0.5)
    interval_plot(axes[1], names, labels, reference=0.5)
    axes[0].set_title("Agreement with SHP label")
    axes[1].set_title("Label A selected")
    fig.suptitle("Prompt-condition estimates · 95% post bootstrap intervals", fontsize=13)
    fig.tight_layout()
    fig.savefig(output, dpi=170)
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, default=Path("results"))
    parser.add_argument("--figures", type=Path, default=Path("figures"))
    args = parser.parse_args()
    rows = [json.loads(line) for line in (args.results / "observations.jsonl").read_text().splitlines()]
    report = json.loads((args.results / "summary.json").read_text())
    if summarize(rows, report["seed"]) != report:
        raise ValueError("Summary does not match observations")
    args.figures.mkdir(parents=True, exist_ok=True)
    difference = plot_agreement(rows, report, args.figures / "agreement.png")
    plot_sensitivity(report, args.figures / "sensitivity.png")
    plot_conditions(rows, report["seed"], args.figures / "conditions.png")
    print(json.dumps({"paired_model_minus_length": difference}, indent=2))


if __name__ == "__main__":
    main()
