 
import json
import argparse
from pathlib import Path

from sklearn.metrics import accuracy_score, classification_report


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def evaluate(gold_path, predictions_path):

    gold = load_jsonl(gold_path)
    predictions = load_jsonl(predictions_path)

    pred_map = {
        row["id"]: row["predicted"]
        for row in predictions
    }

    gold_map = {row["id"]: row for row in gold}

    missing = set(gold_map) - set(pred_map)
    extra = set(pred_map) - set(gold_map)

    if missing or extra:
        raise ValueError(
            f"Missing predictions: {missing}; "
            f"Unexpected predictions: {extra}"
        )

    for field in ["event_status", "direction"]:

        y_true = [
            gold_map[cid]["expected"][field]
            for cid in gold_map
        ]

        y_pred = [
            pred_map[cid].get(field)
            for cid in gold_map
        ]

        if any(value is None for value in y_pred):
            raise ValueError(f"Missing prediction field: {field}")

        print(f"\n--- {field.upper()} ---")

        print("Accuracy:", accuracy_score(y_true, y_pred))

        print(
            classification_report(
                y_true,
                y_pred,
                zero_division=0
            )
        )

    correct = 0
    total = 0

    for cid, row in gold_map.items():
        for field in ["event_status", "direction"]:
            total += 1
            correct += (
                pred_map[cid][field]
                == row["expected"][field]
            )

    print("\n--- OVERALL ---")
    print("Field-level accuracy:", correct / total)
    print("Cases evaluated:", len(gold))


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("--gold", required=True)
    parser.add_argument("--predictions", required=True)

    args = parser.parse_args()

    evaluate(args.gold, args.predictions)
