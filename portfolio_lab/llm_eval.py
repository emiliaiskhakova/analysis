"""Score paired numeric answers and report accuracy by language and difficulty."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import dataclass
from fractions import Fraction
import json
from math import sqrt
from pathlib import Path
import re

NUMBER = re.compile(r"[+-]?(?:[0-9]+(?:[.,][0-9]+)?|[0-9]+/[1-9][0-9]*)")
PREFIX = re.compile(r"^(?:ответ|answer)\s*:\s*", re.I)


@dataclass(frozen=True)
class Answer:
    task: str
    language: str
    difficulty: str
    expected: Fraction
    baseline: str
    candidate: str


def parse_number(text: str) -> Fraction | None:
    cleaned = PREFIX.sub("", text.strip()).replace("−", "-")
    if len(cleaned) > 80 or not NUMBER.fullmatch(cleaned):
        return None
    return Fraction(cleaned.replace(",", "."))


def read_answers(path: Path, baseline: str, candidate: str) -> list[Answer]:
    if baseline == candidate or {baseline, candidate} & {"id", "lang", "level", "expected"}:
        raise ValueError("Baseline and candidate must be distinct prediction columns")
    required = {"id", "lang", "level", "expected", baseline, candidate}
    answers = []
    keys = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not required.issubset(reader.fieldnames or ()):
            raise ValueError("Missing CSV columns: " + ", ".join(sorted(required - set(reader.fieldnames or ()))))
        for line, row in enumerate(reader, start=2):
            if any(row.get(field) is None for field in required):
                raise ValueError(f"Missing cell on line {line}")
            task, language, difficulty = (row[c].strip() for c in ("id", "lang", "level"))
            expected = parse_number(row["expected"])
            key = (task, language)
            if not all((task, language, difficulty)) or expected is None or key in keys:
                raise ValueError(f"Invalid task, expected value, or duplicate task/language on line {line}")
            answers.append(Answer(task, language, difficulty, expected, row[baseline], row[candidate]))
            keys.add(key)
    if not answers:
        raise ValueError("CSV has no examples")
    return answers


def status(prediction: str, expected: Fraction) -> str:
    if not prediction.strip():
        return "missing"
    value = parse_number(prediction)
    if value is None:
        return "invalid"
    return "correct" if value == expected else "incorrect"


def wilson95(successes: int, count: int) -> tuple[float, float]:
    p = successes / count
    z = 1.959963984540054
    denominator = 1 + z**2 / count
    center = (p + z**2 / (2 * count)) / denominator
    span = z * sqrt(p * (1 - p) / count + z**2 / (4 * count**2)) / denominator
    return max(0.0, center - span), min(1.0, center + span)


def summarize(predictions: list[tuple[str, str]]) -> dict:
    count = len(predictions)
    baseline = Counter(a for a, _ in predictions)
    candidate = Counter(b for _, b in predictions)
    improvements = sum(a != "correct" and b == "correct" for a, b in predictions)
    regressions = sum(a == "correct" and b != "correct" for a, b in predictions)

    def model(counts: Counter) -> dict:
        return {**{category: counts[category] for category in ("correct", "incorrect", "invalid", "missing")},
                "accuracy": counts["correct"] / count,
                "wilson_interval_95": wilson95(counts["correct"], count)}

    return {"examples": count, "baseline": model(baseline), "candidate": model(candidate),
            "delta_accuracy": (improvements - regressions) / count,
            "paired": {"improved": improvements, "regressed": regressions,
                       "unchanged_correctness": count - improvements - regressions}}


def evaluate(answers: list[Answer]) -> dict:
    if not answers:
        raise ValueError("At least one example is required")
    groups = defaultdict(list)
    for row in answers:
        pair = status(row.baseline, row.expected), status(row.candidate, row.expected)
        for group in ("overall", f"language/{row.language}", f"difficulty/{row.difficulty}",
                      f"language/{row.language}/difficulty/{row.difficulty}"):
            groups[group].append(pair)
    return {group: summarize(rows) for group, rows in sorted(groups.items())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("answers", type=Path)
    parser.add_argument("--baseline", default="baseline")
    parser.add_argument("--candidate", default="with_tools")
    args = parser.parse_args()
    answers = read_answers(args.answers, args.baseline, args.candidate)
    print(json.dumps(evaluate(answers), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
