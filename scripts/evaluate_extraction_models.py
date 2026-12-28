#!/usr/bin/env python3
"""Compare two pinned LLM extraction models against fixed gold labels.

Input JSONL, one object per line:
  {"item_id":"s001", "sentence":"...", "hypothesis":"...", "gold_label":"entailment"}

Environment variables:
  OPENAI_API_KEY       required for gpt-5.4-mini
  DEEPSEEK_API_KEY    required for DeepSeek API

Outputs a JSONL with item-level predictions and a JSON summary. This script
scores the supplied labels; it does not tune prompts, thresholds, or models.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROMPT_VERSION = "extraction-comparison-v1"
OPENAI_MODEL = "gpt-6-luna"
DEEPSEEK_MODEL = "deepseek-flash"
DEEPSEEK_BASE_URL = "https://api.deepseek.com"
LABELS = ("entailment", "neutral", "contradiction")
SYSTEM_PROMPT = """You classify the relationship between a supplied SEC 8-K Item 2.02 earnings-release sentence and a supplied hypothesis. Use only the sentence and hypothesis. Do not use outside knowledge, company familiarity, or assumptions about what likely happened.

Return exactly one label:
- entailment: the sentence supports the hypothesis
- neutral: the sentence neither supports nor contradicts the hypothesis
- contradiction: the sentence contradicts the hypothesis

Read carefully for negation, direction of change, hedging, and whether a statement describes an actual event or only a possibility, expectation, or plan. A topic mention alone does not support a directional claim. Do not infer details absent from the sentence.

Return only a JSON object with this exact shape: {\"label\":\"entailment\"}
The label value must be exactly one of: entailment, neutral, contradiction. If the sentence or hypothesis is missing or unusable, return neutral."""


def parse_label(text: str) -> str:
    """Parse the required JSON label, allowing harmless surrounding whitespace."""
    try:
        payload = json.loads(text)
        label = str(payload.get("label", "")).strip().lower()
        if label in LABELS:
            return label
    except (json.JSONDecodeError, AttributeError, TypeError):
        pass
    raise ValueError(f"Model did not return a valid label JSON object: {text[:300]!r}")


def classify_openai(client: Any, sentence: str, hypothesis: str) -> str:
    response = client.chat.completions.create(
        model=OPENAI_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sentence:\n{sentence}\n\nHypothesis:\n{hypothesis}"},
        ],
    )
    return parse_label(response.choices[0].message.content or "")


def classify_deepseek(client: Any, sentence: str, hypothesis: str) -> str:
    response = client.chat.completions.create(
        model=DEEPSEEK_MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": f"Sentence:\n{sentence}\n\nHypothesis:\n{hypothesis}"},
        ],
    )
    return parse_label(response.choices[0].message.content or "")


def load_items(path: Path) -> list[dict[str, Any]]:
    items: list[dict[str, Any]] = []
    seen: set[str] = set()
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON on line {line_number}: {exc}") from exc
            required = ("item_id", "sentence", "hypothesis", "gold_label")
            missing = [key for key in required if key not in row]
            if missing:
                raise ValueError(f"Line {line_number} missing fields: {', '.join(missing)}")
            item_id = str(row["item_id"])
            if item_id in seen:
                raise ValueError(f"Duplicate item_id {item_id!r} on line {line_number}")
            seen.add(item_id)
            gold = str(row["gold_label"]).strip().lower()
            if gold not in LABELS:
                raise ValueError(f"Invalid gold_label {gold!r} on line {line_number}")
            if not isinstance(row["sentence"], str) or not isinstance(row["hypothesis"], str):
                raise ValueError(f"sentence and hypothesis must be strings on line {line_number}")
            items.append({
                "item_id": item_id,
                "sentence": row["sentence"],
                "hypothesis": row["hypothesis"],
                "gold_label": gold,
            })
    if not items:
        raise ValueError("Input contains no labeled items")
    return items


def confusion(golds: list[str], preds: list[str]) -> dict[str, dict[str, int]]:
    return {gold: {pred: sum(g == gold and p == pred for g, p in zip(golds, preds)) for pred in LABELS} for gold in LABELS}


def metrics(golds: list[str], preds: list[str]) -> dict[str, Any]:
    correct = sum(g == p for g, p in zip(golds, preds))
    per_label: dict[str, dict[str, float | int]] = {}
    for label in LABELS:
        tp = sum(g == label and p == label for g, p in zip(golds, preds))
        fp = sum(g != label and p == label for g, p in zip(golds, preds))
        fn = sum(g == label and p != label for g, p in zip(golds, preds))
        support = sum(g == label for g in golds)
        per_label[label] = {
            "support": support,
            "precision": tp / (tp + fp) if tp + fp else 0.0,
            "recall": tp / (tp + fn) if tp + fn else 0.0,
            "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        }
    return {
        "n": len(golds),
        "accuracy": correct / len(golds),
        "correct": correct,
        "gold_counts": dict(Counter(golds)),
        "prediction_counts": dict(Counter(preds)),
        "per_label": per_label,
        "confusion_matrix_rows_gold_columns_prediction": confusion(golds, preds),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="Labeled input JSONL")
    parser.add_argument("--predictions", type=Path, default=Path("predictions.jsonl"), help="Item results JSONL")
    parser.add_argument("--summary", type=Path, default=Path("summary.json"), help="Metrics JSON")
    parser.add_argument("--pause-seconds", type=float, default=0.0, help="Optional delay between items")
    args = parser.parse_args()

    if not os.getenv("OPENAI_API_KEY") or not os.getenv("DEEPSEEK_API_KEY"):
        parser.error("Set OPENAI_API_KEY and DEEPSEEK_API_KEY before running")

    try:
        from openai import OpenAI
    except ImportError as exc:
        parser.error("Install dependency first: python -m pip install openai")
        raise exc

    items = load_items(args.input)
    openai_client = OpenAI()
    deepseek_client = OpenAI(api_key=os.environ["DEEPSEEK_API_KEY"], base_url=DEEPSEEK_BASE_URL)
    timestamp = datetime.now(timezone.utc).isoformat()
    golds: list[str] = []
    openai_preds: list[str] = []
    deepseek_preds: list[str] = []
    args.predictions.parent.mkdir(parents=True, exist_ok=True)
    args.summary.parent.mkdir(parents=True, exist_ok=True)

    with args.predictions.open("w", encoding="utf-8") as output:
        for index, item in enumerate(items, start=1):
            # One call per model per item; no retries that could silently change the run.
            pred_openai = classify_openai(openai_client, item["sentence"], item["hypothesis"])
            pred_deepseek = classify_deepseek(deepseek_client, item["sentence"], item["hypothesis"])
            result = {
                "item_id": item["item_id"],
                "gold_label": item["gold_label"],
                "openai_model": OPENAI_MODEL,
                "openai_label": pred_openai,
                "openai_correct": pred_openai == item["gold_label"],
                "deepseek_model": DEEPSEEK_MODEL,
                "deepseek_label": pred_deepseek,
                "deepseek_correct": pred_deepseek == item["gold_label"],
                "prompt_version": PROMPT_VERSION,
                "temperature": 0,
                "timestamp_utc": timestamp,
            }
            output.write(json.dumps(result, ensure_ascii=False) + "\n")
            output.flush()
            golds.append(item["gold_label"])
            openai_preds.append(pred_openai)
            deepseek_preds.append(pred_deepseek)
            print(f"Scored {index}/{len(items)}: {item['item_id']}", file=sys.stderr)
            if args.pause_seconds > 0 and index < len(items):
                time.sleep(args.pause_seconds)

    summary = {
        "run_timestamp_utc": timestamp,
        "prompt_version": PROMPT_VERSION,
        "models": {"openai": OPENAI_MODEL, "deepseek": DEEPSEEK_MODEL},
        "deepseek_base_url": DEEPSEEK_BASE_URL,
        "temperature": 0,
        "input_file": str(args.input.resolve()),
        "predictions_file": str(args.predictions.resolve()),
        "metrics": {
            "openai": metrics(golds, openai_preds),
            "deepseek": metrics(golds, deepseek_preds),
        },
        "paired_correctness": {
            "both_correct": sum(a == g and b == g for g, a, b in zip(golds, openai_preds, deepseek_preds)),
            "openai_only_correct": sum(a == g and b != g for g, a, b in zip(golds, openai_preds, deepseek_preds)),
            "deepseek_only_correct": sum(a != g and b == g for g, a, b in zip(golds, openai_preds, deepseek_preds)),
            "both_wrong": sum(a != g and b != g for g, a, b in zip(golds, openai_preds, deepseek_preds)),
        },
        "nli_threshold": 0.8,
        "note": "NLI threshold is recorded as a separate protocol setting; this script does not run NLI or use the threshold.",
    }
    args.summary.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"Wrote {args.predictions} and {args.summary}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
