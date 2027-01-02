
import os
import json
import argparse
from pathlib import Path

from openai import OpenAI

from dotenv import load_dotenv
load_dotenv()


MODEL = "deepseek-flash"
BASE_URL = "https://api.deepseek.com"

SYSTEM_PROMPT = """
You are a financial event extraction system.

Analyze the supplied financial statement and classify two independent fields.

1. event_status:
- asserted: the event or condition is stated as having occurred or currently existing.
- negated: the statement explicitly says the event or condition did not occur or does not exist.
- pending: the event is possible, expected, planned, proposed, or not yet completed.
- denied: the statement explicitly rejects or denies a claim, allegation, or reported event.

2. direction:
- positive: favorable financial or business implication.
- negative: unfavorable financial or business implication.
- mixed: both favorable and unfavorable implications.
- neutral: no meaningful positive or negative implication.
- uncertain: insufficient information to determine the implication.

Important:
- Negation does not automatically mean negative direction.
- A pending event is not an asserted completed event.
- Distinguish the event's status from its financial implication.
- Use only the supplied text.
- Do not infer facts that are not stated.

Return only valid JSON in this exact format:
{
  "event_status": "asserted",
  "direction": "positive"
}
"""

ALLOWED_STATUS = {
    "asserted", "negated", "pending", "denied"
}

ALLOWED_DIRECTION = {
    "positive", "negative", "mixed", "neutral", "uncertain"
}


def load_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def classify(client, text):
    response = client.chat.completions.create(
        model=MODEL,
        temperature=0,
        response_format={"type": "json_object"},
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": text},
        ],
    )

    result = json.loads(response.choices[0].message.content)

    status = result.get("event_status")
    direction = result.get("direction")

    if status not in ALLOWED_STATUS:
        raise ValueError(f"Invalid event_status: {status}")

    if direction not in ALLOWED_DIRECTION:
        raise ValueError(f"Invalid direction: {direction}")

    return {
        "event_status": status,
        "direction": direction,
    }


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default="tests/synthetic/negation_direction.jsonl"
    )

    parser.add_argument(
        "--output",
        default="outputs/v3/synthetic/predictions.jsonl"
    )

    args = parser.parse_args()

    api_key = os.getenv("DEEPSEEK_API_KEY")

    if not api_key:
        raise EnvironmentError(
            "DEEPSEEK_API_KEY environment variable is missing."
        )

    client = OpenAI(
        api_key=api_key,
        base_url=BASE_URL,
    )

    cases = load_jsonl(args.input)

    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    predictions = []

    for i, case in enumerate(cases, start=1):
        print(f"[{i}/{len(cases)}] Processing {case['id']}")

        predicted = classify(client, case["text"])

        predictions.append({
            "id": case["id"],
            "predicted": predicted,
        })

    with output_path.open("w", encoding="utf-8") as f:
        for prediction in predictions:
            f.write(json.dumps(prediction) + "\n")

    print(f"\nSaved {len(predictions)} predictions to {output_path}")


if __name__ == "__main__":
    main()
