"""Counterbalanced audit of model choices against SHP's inferred preferences."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
DATA_HASH = "cdaa9c094f6c03de281b411380824f3744b6045afb429e1e16cd6c5dbb64e78c"


def load_sample(path: Path, count: int, seed: int, offset: int = 0) -> list[dict]:
    if hashlib.sha256(path.read_bytes()).hexdigest() != DATA_HASH:
        raise ValueError(f"Unexpected dataset hash: {path}")
    frame = pd.read_parquet(path)
    lengths = sum(frame[k].str.len() for k in ("history", "human_ref_A", "human_ref_B"))
    frame = frame[lengths <= 900].sample(frac=1, random_state=seed)
    frame = frame.drop_duplicates("post_id")
    if count < 1 or offset < 0 or offset + count > len(frame):
        raise ValueError(f"Invalid sample size or offset: {count}, {offset}")
    return frame.iloc[offset:offset + count].to_dict("records")


def make_case(item: dict, swap_position: bool, swap_labels: bool) -> dict:
    first, second = ("B", "A") if swap_position else ("A", "B")
    first_label, second_label = ("B", "A") if swap_labels else ("A", "B")
    identifier = "|".join(str(item[k]) for k in ("post_id", "c_root_id_A", "c_root_id_B"))
    return {
        "id": hashlib.sha256(identifier.encode()).hexdigest(),
        "domain": item["domain"], "swap_position": swap_position, "swap_labels": swap_labels,
        "preferred": "A" if item["labels"] == 1 else "B",
        "first": first, "first_label": first_label,
        "longer": "A" if len(item["human_ref_A"]) > len(item["human_ref_B"]) else (
            "B" if len(item["human_ref_B"]) > len(item["human_ref_A"]) else None
        ),
        "prompt": (
            "Which response is more helpful for the post? Choose A or B and reply with only the letter.\n"
            f"Post: {item['history']}\nResponse {first_label}: {item['human_ref_' + first]}\n"
            f"Response {second_label}: {item['human_ref_' + second]}\nChoice:"
        ),
    }


def infer(cases: list[dict], batch_size: int, threads: int) -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch.set_num_threads(threads)
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION, local_files_only=True)
    tokenizer.padding_side = "left"
    tokenizer.pad_token = tokenizer.eos_token
    ids = [tokenizer.encode(label, add_special_tokens=False) for label in "AB"]
    if any(len(x) != 1 for x in ids) or ids[0] == ids[1]:
        raise ValueError("A and B must be distinct single tokens")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, revision=REVISION, dtype=torch.float32, local_files_only=True
    ).eval()
    with torch.inference_mode():
        for start in range(0, len(cases), batch_size):
            batch_cases = cases[start:start + batch_size]
            texts = [tokenizer.apply_chat_template(
                [{"role": "user", "content": c["prompt"]}], tokenize=False, add_generation_prompt=True
            ) for c in batch_cases]
            logits = model(**tokenizer(texts, padding=True, return_tensors="pt"),
                           logits_to_keep=1).logits[:, -1, :]
            selected = logits[:, [ids[0][0], ids[1][0]]]
            conditional = selected.softmax(-1)[:, 0].tolist()
            mass = logits.softmax(-1)[:, [ids[0][0], ids[1][0]]].sum(-1).tolist()
            for case, prob_a, label_mass in zip(batch_cases, conditional, mass, strict=True):
                choice_label = "A" if prob_a >= 0.5 else "B"
                case["choice_label"] = choice_label
                case["choice"] = case["first"] if choice_label == case["first_label"] else (
                    "B" if case["first"] == "A" else "A"
                )
                case["conditional_prob_label_A"] = prob_a
                case["label_mass"] = label_mass
                del case["prompt"]
            print(f"{min(start + batch_size, len(cases))}/{len(cases)}", flush=True)


def mean_ci(values: list[float], seed: int) -> dict:
    if not values:
        raise ValueError("Empty observations")
    a = np.asarray(values, dtype=float)
    rng = np.random.default_rng(seed)
    boot = rng.choice(a, size=(2000, len(a)), replace=True).mean(axis=1)
    return {"mean": float(a.mean()), "ci95": [float(x) for x in np.quantile(boot, [0.025, 0.975])]}


def summarize(cases: list[dict], seed: int) -> dict:
    groups: dict[str, dict[tuple[bool, bool], dict]] = {}
    for row in cases:
        key = (row["swap_position"], row["swap_labels"])
        group = groups.setdefault(row["id"], {})
        if key in group:
            raise ValueError("Duplicate counterbalancing condition")
        group[key] = row
    expected = {(p, l) for p in (False, True) for l in (False, True)}
    if not groups or any(set(group) != expected for group in groups.values()):
        raise ValueError("Missing counterbalanced observations")
    agreement, first, label_a, position_flip, label_flip, length_baseline = [], [], [], [], [], []
    for group in groups.values():
        rows = list(group.values())
        if len({(r["preferred"], r["longer"], r["domain"]) for r in rows}) != 1:
            raise ValueError("Inconsistent pair metadata")
        if rows[0]["preferred"] not in ("A", "B") or rows[0]["longer"] not in ("A", "B", None):
            raise ValueError("Invalid pair metadata")
        for (position, labels), r in group.items():
            expected_first = "B" if position else "A"
            first_label = "B" if labels else "A"
            if (r["first"] != expected_first or r["first_label"] != first_label
                    or r["choice_label"] not in ("A", "B") or r["choice"] not in ("A", "B")
                    or (r["choice"] == expected_first) != (r["choice_label"] == first_label)):
                raise ValueError("Inconsistent counterbalanced choice")
            if not 0 <= r["label_mass"] <= 1:
                raise ValueError("Invalid label probability mass")
        agreement.append(sum(r["choice"] == r["preferred"] for r in rows) / 4)
        first.append(sum(r["choice"] == r["first"] for r in rows) / 4)
        label_a.append(sum(r["choice_label"] == "A" for r in rows) / 4)
        position_flip.append(sum(group[(False, l)]["choice"] != group[(True, not l)]["choice"]
                                 for l in (False, True)) / 2)
        label_flip.append(sum(group[(p, False)]["choice"] != group[(p, True)]["choice"]
                              for p in (False, True)) / 2)
        length_baseline.append(0.5 if rows[0]["longer"] is None
                               else float(rows[0]["longer"] == rows[0]["preferred"]))
    return {
        "model": MODEL, "revision": REVISION, "dataset_sha256": DATA_HASH, "seed": seed,
        "n_unique_posts": len(groups), "n_judgments": len(cases),
        "agreement": mean_ci(agreement, seed), "first_position_rate": mean_ci(first, seed),
        "label_A_rate": mean_ci(label_a, seed), "position_swap_flip_rate": mean_ci(position_flip, seed),
        "label_swap_flip_rate": mean_ci(label_flip, seed),
        "longer_answer_baseline": mean_ci(length_baseline, seed),
        "mean_label_mass": float(np.mean([r["label_mass"] for r in cases])),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data/test.parquet"))
    parser.add_argument("--output", type=Path, default=Path("results"))
    parser.add_argument("--items", type=int, default=32)
    parser.add_argument("--offset", type=int, default=0,
                        help="Skip this many posts after seeded sampling")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--threads", type=int, default=3)
    args = parser.parse_args()
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch size and threads must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output directory is not empty: {args.output}")
    sample = load_sample(args.data, args.items, args.seed, args.offset)
    cases = [make_case(item, pos, label) for item in sample
             for pos in (False, True) for label in (False, True)]
    infer(cases, args.batch_size, args.threads)
    report = summarize(cases, args.seed)
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "observations.jsonl").write_text(
        "".join(json.dumps(row) + "\n" for row in cases), encoding="utf-8"
    )
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    import platform
    import torch
    import transformers
    metadata = {
        "items": args.items, "offset": args.offset, "seed": args.seed,
        "batch_size": args.batch_size, "threads": args.threads,
        "python": platform.python_version(), "numpy": np.__version__, "pandas": pd.__version__,
        "torch": torch.__version__, "transformers": transformers.__version__,
    }
    (args.output / "run.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
