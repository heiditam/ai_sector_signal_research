#!/usr/bin/env python3
"""Score the 200 human-labeled sentences with the repo's fixed-threshold NLI model.

Input CSV must contain: id, sentence, and six binary topic columns.
Writes one row per sentence-topic pair and a JSON metrics summary.
The 0.8 threshold is fixed; this script does not tune it.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

MODEL_ID = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"
THRESHOLD = 0.8
TOPICS = {
    "ai_demand_up": "The company reports growing customer demand for its AI products or services.",
    "ai_demand_down": "The company reports weakening demand for its AI products or services.",
    "capex_up": "The company is increasing its capital spending or investment.",
    "capex_down": "The company is reducing or delaying its capital spending or investment.",
    "competition": "The company faces competition from rival chips or alternative suppliers.",
    "supply_limited": "The company is constrained by limited supply of chips, GPUs, or capacity.",
}


def load_rows(path: Path) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    seen: set[str] = set()
    with path.open(newline="", encoding="utf-8-sig") as f:
        reader = csv.DictReader(f)
        needed = {"id", "sentence", *TOPICS.keys()}
        missing = sorted(needed - set(reader.fieldnames or []))
        if missing:
            raise ValueError(f"Input CSV is missing columns: {', '.join(missing)}")
        for line, row in enumerate(reader, start=2):
            item_id = (row.get("id") or "").strip()
            sentence = (row.get("sentence") or "").strip()
            if not item_id or not sentence:
                raise ValueError(f"Missing id or sentence on CSV line {line}")
            if item_id in seen:
                raise ValueError(f"Duplicate id {item_id!r} on CSV line {line}")
            seen.add(item_id)
            clean = {"id": item_id, "sentence": sentence}
            for topic in TOPICS:
                value = (row.get(topic) or "").strip()
                if value not in {"0", "1"}:
                    raise ValueError(f"{topic} must be 0 or 1 on line {line}; got {value!r}")
                clean[topic] = value
            rows.append(clean)
    if not rows:
        raise ValueError("Input CSV has no data rows")
    return rows


def binary_metrics(gold: list[int], pred: list[int]) -> dict[str, Any]:
    tp = sum(g == 1 and p == 1 for g, p in zip(gold, pred))
    fp = sum(g == 0 and p == 1 for g, p in zip(gold, pred))
    fn = sum(g == 1 and p == 0 for g, p in zip(gold, pred))
    tn = sum(g == 0 and p == 0 for g, p in zip(gold, pred))
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "n": len(gold), "gold_positive": sum(gold), "predicted_positive": sum(pred),
        "accuracy": (tp + tn) / len(gold), "precision": precision, "recall": recall, "f1": f1,
        "confusion_matrix": {"gold_1_pred_1": tp, "gold_0_pred_1": fp,
                             "gold_1_pred_0": fn, "gold_0_pred_0": tn},
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Corrected 200-row labeled CSV")
    parser.add_argument("--scores", type=Path, default=Path("nli_fixed_08_scores.csv"), help="Per-pair results CSV")
    parser.add_argument("--summary", type=Path, default=Path("nli_fixed_08_summary.json"), help="Metrics JSON")
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if not 1 <= args.batch_size <= 128:
        parser.error("--batch-size must be between 1 and 128")

    rows = load_rows(args.input)
    try:
        import torch
        from transformers import pipeline
    except ImportError as exc:
        parser.error("Install the NLI dependencies in this environment: python -m pip install torch transformers")
        raise exc

    device = 0 if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else -1)
    nli = pipeline("zero-shot-classification", model=MODEL_ID, device=device)
    outputs = nli(
        [r["sentence"] for r in rows],
        candidate_labels=list(TOPICS.values()),
        hypothesis_template="{}",
        multi_label=True,
        batch_size=args.batch_size,
        truncation=True,
    )

    label_to_topic = {hyp: topic for topic, hyp in TOPICS.items()}
    per_topic_gold: dict[str, list[int]] = {t: [] for t in TOPICS}
    per_topic_pred: dict[str, list[int]] = {t: [] for t in TOPICS}
    result_rows = []
    for row, output in zip(rows, outputs):
        score_by_topic = {label_to_topic[label]: float(score)
                          for label, score in zip(output["labels"], output["scores"])}
        for topic in TOPICS:
            gold = int(row[topic])
            score = score_by_topic[topic]
            pred = int(score >= THRESHOLD)
            per_topic_gold[topic].append(gold)
            per_topic_pred[topic].append(pred)
            result_rows.append({
                "id": row["id"], "topic": topic, "sentence": row["sentence"],
                "hypothesis": TOPICS[topic], "gold_label": gold,
                "entailment_score": score, "threshold": THRESHOLD,
                "predicted_label": pred, "correct": int(gold == pred),
            })

    args.scores.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)
    with args.scores.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(result_rows[0]))
        writer.writeheader()
        writer.writerows(result_rows)

    summary = {
        "run_timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": MODEL_ID,
        "threshold": THRESHOLD,
        "threshold_tuned": False,
        "input_file": str(args.input.resolve()),
        "scores_file": str(args.scores.resolve()),
        "n_sentences": len(rows),
        "n_sentence_topic_pairs": len(result_rows),
        "metrics_by_topic": {
            t: binary_metrics(per_topic_gold[t], per_topic_pred[t]) for t in TOPICS
        },
        "macro_f1": sum(binary_metrics(per_topic_gold[t], per_topic_pred[t])["f1"] for t in TOPICS) / len(TOPICS),
        "note": "Metrics are agreement with the supplied human binary labels; 0 means not labeled present, not contradiction.",
    }
    args.summary.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"Scored {len(rows)} sentences across {len(TOPICS)} topics at fixed threshold {THRESHOLD}.")
    print(f"Wrote {args.scores} and {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
