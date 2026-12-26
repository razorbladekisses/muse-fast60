"""Print the verified prompts from a local GPQA Diamond CSV."""
import csv
import hashlib
import json
import random
import sys
from pathlib import Path

if __name__ == "__main__":
    with Path(sys.argv[1]).open(encoding="utf-8-sig", newline="") as f:
        rows = list(csv.DictReader(f))
    manifest = json.loads(Path(__file__).with_name("questions.json").read_bytes())
    result = {}
    for key, item in manifest.items():
        i = int(key)
        row = rows[i]
        choices = [row["Correct Answer"]] + [row[f"Incorrect Answer {j}"] for j in range(1, 4)]
        random.Random(i + 170).shuffle(choices)
        question = row["Question"] + "\n"
        question += "\n".join(f"{letter}. {value}" for letter, value in zip("ABCD", choices))
        question += "\nEnd with a separate line in the format Answer: X where X is the correct option letter."
        if hashlib.sha256(question.encode()).hexdigest() != item["prompt_sha256"]:
            raise ValueError(f"Dataset mismatch for row {key}")
        result[key] = question
    print(json.dumps(result, indent=2))
