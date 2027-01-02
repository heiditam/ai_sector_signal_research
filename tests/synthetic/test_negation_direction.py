
import json
from pathlib import Path

DATASET = (
    Path(__file__).parent / "negation_direction.jsonl"
)

ALLOWED_STATUS = {
    "asserted",
    "negated",
    "pending",
    "denied",
}

ALLOWED_DIRECTION = {
    "positive",
    "negative",
    "mixed",
    "neutral",
    "uncertain",
}


def load_dataset():
    with DATASET.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def test_unique_ids():
    cases = load_dataset()
    ids = [case["id"] for case in cases]
    assert len(ids) == len(set(ids))


def test_required_fields():
    for case in load_dataset():
        assert case["id"]
        assert case["category"]
        assert case["text"]
        assert "expected" in case


def test_valid_labels():
    for case in load_dataset():
        expected = case["expected"]

        assert expected["event_status"] in ALLOWED_STATUS
        assert expected["direction"] in ALLOWED_DIRECTION


def test_dataset_size():
    assert len(load_dataset()) >= 16


def test_paired_examples_exist():
    cases = load_dataset()

    pairs = {}
    for case in cases:
        pair_id = case.get("pair_id")
        if pair_id:
            pairs.setdefault(pair_id, []).append(case)

    assert all(len(pair) == 2 for pair in pairs.values())


def test_evidence_text_present():
    for case in load_dataset():
        assert case["text"].strip()


def test_all_event_status_classes_present():
    cases = load_dataset()
    observed = {
        case["expected"]["event_status"]
        for case in cases
    }

    assert observed == ALLOWED_STATUS


def test_all_direction_classes_present():
    cases = load_dataset()
    observed = {
        case["expected"]["direction"]
        for case in cases
    }

    assert observed == ALLOWED_DIRECTION