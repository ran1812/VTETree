"""Extract multiple-choice answers using the GPT-4.1 repeat-run evaluation protocol."""

import argparse
import json
import re
from pathlib import Path

from dotenv import load_dotenv
from openai import OpenAI


def score(client, row, model):
    prompt = f"Conclude the following answer of the given with and ONLY with 'ANSWER:(A)', 'ANSWER:(B)','ANSWER:(C)', 'ANSWER:(D)'. \n Question: {row['query']} Answer:{row['final_output'].strip()}"
    response = client.chat.completions.create(
        model=model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [{"type": "text", "text": prompt}]},
        ],
        temperature=0,
        max_tokens=32,
        seed=42,
    )
    text = response.choices[0].message.content or ""
    match = re.fullmatch(r"\s*ANSWER:\s*\(([A-D])\)\s*", text, re.I)
    if not match:
        raise ValueError(f"Invalid judge response for {row['sample_id']}")
    return match[1].upper()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    parser.add_argument("--model", default="gpt-4o-mini")
    parser.add_argument("--expected", type=int, default=191)
    args = parser.parse_args()
    rows = [
        json.loads(p.read_text()) for p in sorted(args.results.glob("output_*.json"))
    ]
    if (
        not rows
        or len(rows) != args.expected
        or len({row["sample_id"] for row in rows}) != args.expected
    ):
        parser.error("Expected one result per sample. For the demo, use --expected 2.")
    if not all(
        re.match(r"\([A-D]\)", r["answer"]) and r["final_output"].strip() for r in rows
    ):
        parser.error("Missing answer key or model output")
    load_dotenv(Path(".env"))
    client = OpenAI()
    correct = 0
    for row in rows:
        pred = score(client, row, args.model)
        expected = row["answer"][1]
        print(row["sample_id"], pred, expected)
        correct += pred == expected
    print(f"Accuracy: {correct}/{len(rows)} ({correct / len(rows):.1%})")


if __name__ == "__main__":
    main()
