"""Verify and analyze the held-out expansion against the preserved pilot."""
from __future__ import annotations

import json
from pathlib import Path

from audit import load_sample, make_case, mean_ci, summarize
from visualize import paired_agreement_differences


def read_run(path: Path) -> tuple[list[dict], dict]:
    rows = [json.loads(line) for line in (path / "observations.jsonl").read_text().splitlines()]
    summary = json.loads((path / "summary.json").read_text())
    if summarize(rows, summary["seed"]) != summary:
        raise ValueError(f"Summary does not match observations: {path}")
    return rows, summary


def analyze(pilot: list[dict], rows: list[dict], seed: int) -> dict:
    if {r["id"] for r in pilot} & {r["id"] for r in rows}:
        raise ValueError("Pilot and expansion overlap")
    conditions = {}
    for position in (False, True):
        for label in (False, True):
            condition = [r for r in rows if r["swap_position"] == position
                         and r["swap_labels"] == label]
            conditions[f"position_swap={position},label_swap={label}"] = {
                "agreement": mean_ci([float(r["choice"] == r["preferred"]) for r in condition], seed),
                "label_A_rate": mean_ci([float(r["choice_label"] == "A") for r in condition], seed),
            }
    return {
        "pilot_posts": len({r["id"] for r in pilot}),
        "expansion_posts": len({r["id"] for r in rows}),
        "overlapping_pair_ids": 0,
        "paired_model_minus_length": mean_ci(paired_agreement_differences(rows).tolist(), seed),
        "conditions": conditions,
    }


def main() -> None:
    pilot, _ = read_run(Path("results"))
    rows, summary = read_run(Path("results-expansion"))
    run = json.loads(Path("results-expansion/run.json").read_text())
    if (run["seed"], run["offset"], run["items"]) != (2026, 32, 128):
        raise ValueError("Unexpected expansion configuration")
    sample = load_sample(Path("data/test.parquet"), 160, 2026)
    if len({item["post_id"] for item in sample}) != 160:
        raise ValueError("Duplicate posts in sampled dataset")
    expected_pilot = {make_case(item, False, False)["id"] for item in sample[:32]}
    expected_expansion = {make_case(item, False, False)["id"] for item in sample[32:]}
    if ({r["id"] for r in pilot} != expected_pilot
            or {r["id"] for r in rows} != expected_expansion):
        raise ValueError("Observations do not match sampled dataset")
    result = analyze(pilot, rows, summary["seed"])
    result["dataset_selection_verified"] = True
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
