"""Compare a single regressor and gated income regressors on synthetic data."""

import argparse
from dataclasses import dataclass
import json

import numpy as np
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

FEATURES = ("turnover", "transaction_count", "tenure", "balance", "regular_payments", "season_sin", "season_cos")
ROUTE_THRESHOLDS = (.25, .30, .35, .40, .45, .50, .55, .60, .65, .70, .75)


@dataclass(frozen=True)
class Sample:
    features: np.ndarray
    income: np.ndarray
    weights: np.ndarray
    month: np.ndarray

    def select(self, mask: np.ndarray) -> "Sample":
        return Sample(self.features[mask], self.income[mask], self.weights[mask], self.month[mask])

    def __len__(self) -> int:
        return len(self.income)


def generate(seed: int = 2026, rows_per_month: int = 500) -> Sample:
    if rows_per_month < 100:
        raise ValueError("Use at least 100 rows per month for the segment comparisons")
    rng = np.random.default_rng(seed)
    month = np.repeat(np.arange(1, 13), rows_per_month)
    count = len(month)
    turnover = rng.lognormal(3.7, .50, count)
    tenure = rng.gamma(2, 1.7, count)
    transaction_count = rng.poisson(15 + .12 * turnover)
    balance = turnover / 2 + rng.lognormal(2.9, .8, count)
    regular = rng.binomial(1, .65, count)
    angle = 2 * np.pi * month / 12

    log_odds = -.9 + (turnover - 35) / 30 + .34 * regular + .10 * tenure
    high_regime = rng.random(count) < 1 / (1 + np.exp(-log_odds))
    low_income = 17_000 + 400 * turnover + 210 * transaction_count
    high_income = 35_000 + 870 * turnover + 460 * transaction_count + 160 * balance
    seasonal_shift = 900 * month + 2200 * np.sin(angle)
    noise = rng.normal(0, np.where(high_regime, 10_500, 4_000))
    income = np.maximum(4_000, np.where(high_regime, high_income, low_income) + seasonal_shift + noise)
    weights = 1.0 + .012 * np.minimum(transaction_count, 65)
    features = np.column_stack((turnover, transaction_count, tenure, balance, regular, np.sin(angle), np.cos(angle)))
    return Sample(features, income, weights, month)


def chronological_split(sample: Sample) -> tuple[Sample, Sample, Sample]:
    train = sample.select(sample.month <= 8)
    validation = sample.select((9 <= sample.month) & (sample.month <= 10))
    test = sample.select(sample.month >= 11)
    return train, validation, test


def wmae(y: np.ndarray, pred: np.ndarray, weights: np.ndarray) -> float:
    y, pred, weights = map(np.asarray, (y, pred, weights))
    if y.ndim != 1 or y.shape != pred.shape or y.shape != weights.shape or not len(y):
        raise ValueError("Expected three non-empty aligned vectors")
    if not all(np.isfinite(vector).all() for vector in (y, pred, weights)):
        raise ValueError("Income, predictions and weights must be finite")
    if (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("The weights must be nonnegative with a positive total")
    return float(np.average(np.abs(y - pred), weights=weights))


def weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    location = np.searchsorted(np.cumsum(weights[order]), weights.sum() / 2)
    return float(values[order[location]])


def hard_route(probability: np.ndarray, low: np.ndarray, high: np.ndarray, threshold: float) -> np.ndarray:
    return np.where(probability >= threshold, high, low)


def choose_threshold(validation: Sample, probability: np.ndarray, low: np.ndarray, high: np.ndarray) -> tuple[float, dict]:
    losses = {
        threshold: wmae(validation.income, hard_route(probability, low, high, threshold), validation.weights)
        for threshold in ROUTE_THRESHOLDS
    }
    selected = min(losses, key=lambda threshold: (losses[threshold], abs(.5 - threshold)))
    return selected, losses


class Cascade:
    def __init__(self, train: Sample, seed: int) -> None:
        self.income_cutoff = float(np.quantile(train.income, .75))
        self.median = weighted_median(train.income, train.weights)
        is_high = train.income >= self.income_cutoff
        config = dict(max_iter=100, max_leaf_nodes=20, min_samples_leaf=24,
                      early_stopping=False, random_state=seed)
        self.router = HistGradientBoostingClassifier(**config).fit(
            train.features, is_high, sample_weight=train.weights
        )
        self.global_model = self._regressor(train, config)
        self.low = self._regressor(train.select(~is_high), config)
        self.high = self._regressor(train.select(is_high), config)

    @staticmethod
    def _regressor(sample: Sample, config: dict) -> HistGradientBoostingRegressor:
        return HistGradientBoostingRegressor(loss="absolute_error", **config).fit(
            sample.features, sample.income, sample_weight=sample.weights
        )

    def route_predictions(self, sample: Sample) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        probability = self.router.predict_proba(sample.features)[:, 1]
        low = self.low.predict(sample.features)
        high = self.high.predict(sample.features)
        return probability, low, high

    def predict(self, sample: Sample, threshold: float) -> dict[str, np.ndarray]:
        probability, low, high = self.route_predictions(sample)
        return {
            "weighted_median": np.full(len(sample), self.median),
            "single_regressor": self.global_model.predict(sample.features),
            "hard_cascade": hard_route(probability, low, high, threshold),
            "soft_cascade": (1 - probability) * low + probability * high,
        }


def measured(sample: Sample, estimates: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, float]:
    return {name: wmae(sample.income[mask], prediction[mask], sample.weights[mask])
            for name, prediction in estimates.items()}


def run_experiment(seed: int = 2026, rows_per_month: int = 500) -> dict:
    train, validation, test = chronological_split(generate(seed, rows_per_month))
    model = Cascade(train, seed)
    selected, losses = choose_threshold(validation, *model.route_predictions(validation))
    predictions = model.predict(test, selected)
    all_test = np.ones(len(test), dtype=bool)
    actual_high = test.income >= model.income_cutoff
    probability, _, _ = model.route_predictions(test)
    auc = roc_auc_score(actual_high, probability, sample_weight=test.weights)
    return {
        "data": "synthetic",
        "seed": seed,
        "features": list(FEATURES),
        "split": {name: {"rows": len(sample), "months": [int(sample.month.min()), int(sample.month.max())]}
                  for name, sample in (("train", train), ("validation", validation), ("test", test))},
        "target_segment_cutoff_train_p75": model.income_cutoff,
        "routing": {
            "chosen_probability_threshold": selected,
            "validation_wmae_by_threshold": {f"{threshold:.2f}": loss for threshold, loss in losses.items()},
            "test_weighted_roc_auc": float(auc),
            "predicted_high_share_test": float(np.mean(probability >= selected)),
            "actual_high_share_test": float(np.mean(actual_high)),
        },
        "test_wmae": measured(test, predictions, all_test),
        "test_by_month": {str(month): measured(test, predictions, test.month == month)
                          for month in np.unique(test.month)},
        "test_by_actual_segment": {
            "below_train_p75": measured(test, predictions, ~actual_high),
            "above_or_at_train_p75": measured(test, predictions, actual_high),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--rows-per-month", type=int, default=500)
    args = parser.parse_args()
    print(json.dumps(run_experiment(args.seed, args.rows_per_month), indent=2))


if __name__ == "__main__":
    main()
