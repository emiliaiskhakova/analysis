"""Evaluate popularity and ItemKNN on a chronological interaction split."""

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
from itertools import combinations
import json
from math import log2, sqrt
from pathlib import Path
from random import Random
from typing import Callable


@dataclass(frozen=True)
class Event:
    user: str
    item: str
    timestamp: int


@dataclass
class Split:
    histories: dict[str, set[str]]
    targets: dict[str, str]
    catalog: set[str]
    new_users: int
    users_without_novel_items: int
    cold_items: int


@dataclass(frozen=True)
class RankingMetrics:
    recall: float
    ndcg: float
    catalog_coverage: float
    evaluated_users: int


def read_events(path: Path) -> list[Event]:
    with path.open(encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)
        if not {"user", "item", "timestamp"}.issubset(reader.fieldnames or ()):
            raise ValueError("CSV requires user, item, timestamp")
        events = []
        for line, row in enumerate(reader, start=2):
            try:
                user, item = row["user"].strip(), row["item"].strip()
                if not user or not item:
                    raise ValueError("empty ID")
                events.append(Event(user, item, int(row["timestamp"])))
            except (AttributeError, TypeError, ValueError) as error:
                raise ValueError(f"Invalid event on line {line}") from error
    return events


def chronological_split(events: list[Event], cutoff: int) -> Split:
    histories = defaultdict(set)
    future = defaultdict(list)
    catalog = set()
    for event in events:
        if event.timestamp <= cutoff:
            histories[event.user].add(event.item)
            catalog.add(event.item)
        else:
            future[event.user].append(event)

    targets = {}
    new_users = users_without_novel_items = cold_items = 0
    for user, interactions in sorted(future.items()):
        if user not in histories:
            new_users += 1
            continue
        ordered = sorted(interactions, key=lambda event: (event.timestamp, event.item))
        target = next((event.item for event in ordered if event.item not in histories[user]), None)
        if target is None:
            users_without_novel_items += 1
        elif target not in catalog:
            cold_items += 1
        else:
            targets[user] = target
    return Split(dict(histories), targets, catalog, new_users, users_without_novel_items, cold_items)


def rankers(split: Split, minimum_support: int = 3, max_neighbors: int = 40):
    if minimum_support < 1 or max_neighbors < 1:
        raise ValueError("Support and maximum neighbors must be positive")
    popularity = Counter()
    pairs = Counter()
    for items in split.histories.values():
        popularity.update(items)
        pairs.update(combinations(sorted(items), 2))

    popular = sorted(popularity, key=lambda item: (-popularity[item], item))
    neighbors = defaultdict(list)
    for (left, right), support in pairs.items():
        if support >= minimum_support:
            similarity = support / sqrt(popularity[left] * popularity[right])
            neighbors[left].append((right, similarity))
            neighbors[right].append((left, similarity))
    for item, matches in neighbors.items():
        neighbors[item] = sorted(matches, key=lambda pair: (-pair[1], pair[0]))[:max_neighbors]

    def popular_items(seen: set[str], k: int) -> list[str]:
        return [item for item in popular if item not in seen][:k]

    def item_knn(seen: set[str], k: int) -> list[str]:
        scores = defaultdict(float)
        for item in sorted(seen):
            for neighbor, similarity in neighbors.get(item, ()):
                if neighbor not in seen:
                    scores[neighbor] += similarity
        ranked = sorted(scores, key=lambda item: (-scores[item], item))
        if len(ranked) < k:
            ranked += popular_items(seen | set(ranked), k - len(ranked))
        return ranked[:k]

    return {"popularity": popular_items, "itemknn": item_knn}


def evaluate(split: Split, rank: Callable[[set[str], int], list[str]], k: int) -> RankingMetrics:
    if k < 1 or not split.targets:
        raise ValueError("A positive k and at least one eligible target are required")
    hits = 0
    discounted_hits = 0.0
    recommended = set()
    for user, target in split.targets.items():
        seen = split.histories[user]
        candidates = rank(seen, k)
        candidate_set = set(candidates)
        if (len(candidates) > k or len(candidates) != len(candidate_set)
                or seen & candidate_set or not candidate_set <= split.catalog):
            raise ValueError("Ranking must return unique unseen items from the training catalog")
        if target in candidate_set:
            hits += 1
            discounted_hits += 1 / log2(candidates.index(target) + 2)
        recommended.update(candidate_set)
    count = len(split.targets)
    return RankingMetrics(hits / count, discounted_hits / count, len(recommended) / len(split.catalog), count)


def demo_events(seed: int = 2026) -> list[Event]:
    rng = Random(seed)
    catalog = [f"item-{i:03}" for i in range(112)]
    topics = [catalog[i:i + 14] for i in range(0, len(catalog), 14)]
    events = []
    for index in range(450):
        user = f"user-{index:03}"
        topic = rng.choices(topics, weights=[11, 9, 8, 6, 5, 4, 3, 2])[0]
        in_topic = rng.sample(topic, 8)
        other = rng.sample([item for item in catalog if item not in topic], 3)
        history = in_topic[:7] + other[:2]
        target = in_topic[-1] if rng.random() < 0.8 else other[-1]
        events.extend(Event(user, item, day) for day, item in enumerate(history))
        events.append(Event(user, target, 10))
    return events


def report(events: list[Event], cutoff: int, k: int, minimum_support: int = 3) -> dict:
    split = chronological_split(events, cutoff)
    return {
        "cutoff_inclusive": cutoff,
        "k": k,
        "training_catalog": len(split.catalog),
        "training_users": len(split.histories),
        "excluded": {
            "new_users": split.new_users,
            "no_novel_item": split.users_without_novel_items,
            "cold_item": split.cold_items,
        },
        "models": {name: asdict(evaluate(split, rank, k))
                   for name, rank in rankers(split, minimum_support).items()},
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--demo", action="store_true")
    source.add_argument("--events", type=Path)
    parser.add_argument("--cutoff", type=int, default=8)
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--min-support", type=int, default=3)
    args = parser.parse_args()
    events = demo_events() if args.demo else read_events(args.events)
    print(json.dumps(report(events, args.cutoff, args.k, args.min_support), indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
