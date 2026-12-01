"""Estimate conversion lift, diagnose allocation, and compare CUPED sensitivity."""

from __future__ import annotations

import argparse
import csv
from dataclasses import asdict, dataclass
import json
from math import erfc, isfinite, sqrt
from pathlib import Path
from random import Random
from statistics import mean, variance


@dataclass(frozen=True)
class Observation:
    user: str
    arm: str
    before: float
    converted: int


@dataclass(frozen=True)
class Estimate:
    lift: float
    standard_error: float
    confidence_interval_95: tuple[float, float]
    p_value: float | None


def read_observations(path: Path) -> list[Observation]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"user", "arm", "before", "converted"}.issubset(reader.fieldnames or ()):
            raise ValueError("CSV requires user, arm, before, converted")
        observations = []
        for line, row in enumerate(reader, start=2):
            try:
                observations.append(Observation(row["user"].strip(), row["arm"].strip().upper(),
                                                float(row["before"]), int(row["converted"])))
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid observation on line {line}") from error
    return observations


def split_arms(observations: list[Observation]) -> dict[str, list[Observation]]:
    arms = {"A": [], "B": []}
    seen = set()
    for row in observations:
        if row.arm not in arms or row.converted not in (0, 1) or not isfinite(row.before):
            raise ValueError("Expected arms A/B, binary conversion, and a finite pre-period metric")
        if not row.user or row.user in seen:
            raise ValueError("Every user needs exactly one row")
        arms[row.arm].append(row)
        seen.add(row.user)
    if any(len(arm) < 2 for arm in arms.values()):
        raise ValueError("Each arm needs at least two users")
    return arms


def difference(control: list[float], treatment: list[float]) -> Estimate:
    lift = mean(treatment) - mean(control)
    se = sqrt(variance(control) / len(control) + variance(treatment) / len(treatment))
    p_value = erfc(abs(lift) / (sqrt(2) * se)) if se else None
    return Estimate(lift, se, (lift - 1.96 * se, lift + 1.96 * se), p_value)


def adjustment_coefficient(arms: dict[str, list[Observation]]) -> float:
    covariance = sum_squares = 0.0
    for rows in arms.values():
        x_mean = mean(row.before for row in rows)
        y_mean = mean(row.converted for row in rows)
        covariance += sum((row.before - x_mean) * (row.converted - y_mean) for row in rows)
        sum_squares += sum((row.before - x_mean) ** 2 for row in rows)
    return covariance / sum_squares if sum_squares else 0.0


def analyze(observations: list[Observation], expected_treatment_share: float = 0.5) -> dict:
    if not 0 < expected_treatment_share < 1:
        raise ValueError("Expected treatment share must be between zero and one")
    arms = split_arms(observations)
    raw = difference([row.converted for row in arms["A"]], [row.converted for row in arms["B"]])
    theta = adjustment_coefficient(arms)
    before_mean = mean(row.before for row in observations)
    adjusted = {
        arm: [row.converted - theta * (row.before - before_mean) for row in rows]
        for arm, rows in arms.items()
    }
    cuped = difference(adjusted["A"], adjusted["B"])
    assigned = len(arms["B"])
    total = len(observations)
    expected = total * expected_treatment_share
    allocation_se = sqrt(total * expected_treatment_share * (1 - expected_treatment_share))
    srm_p_value = erfc(abs(assigned - expected) / (sqrt(2) * allocation_se))
    return {
        "users": {arm: len(rows) for arm, rows in arms.items()},
        "conversion": {arm: mean(row.converted for row in rows) for arm, rows in arms.items()},
        "allocation": {"expected_treatment_share": expected_treatment_share,
                       "observed_treatment_share": assigned / total, "srm_p_value": srm_p_value},
        "raw": asdict(raw),
        "cuped": asdict(cuped),
        "theta": theta,
        "variance_reduction": (
            1 - (cuped.standard_error / raw.standard_error) ** 2 if raw.standard_error else None
        ),
    }


def demo_observations(seed: int = 2026, size: int = 20_000, treatment_effect: float = .025) -> list[Observation]:
    if not -.04 <= treatment_effect <= .40:
        raise ValueError("Treatment effect must keep all synthetic probabilities between zero and one")
    rng = Random(seed)
    observations = []
    for index in range(size):
        propensity = 0.04 + 0.56 * rng.betavariate(1.3, 2.6)
        before = sum(rng.random() < propensity for _ in range(12)) / 12
        treatment = rng.randrange(2)
        converted = int(rng.random() < propensity + treatment_effect * treatment)
        observations.append(Observation(str(index), "B" if treatment else "A", before, converted))
    return observations


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--observations", type=Path)
    parser.add_argument("--expected-treatment-share", type=float, default=0.5)
    args = parser.parse_args()
    observations = demo_observations() if args.demo else read_observations(args.observations)
    print(json.dumps(analyze(observations, args.expected_treatment_share), indent=2))


if __name__ == "__main__":
    main()
