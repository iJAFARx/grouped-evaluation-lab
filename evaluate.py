"""Compare two regressors on fictional slides grouped by presentation."""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
import statistics
import sys
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

COLUMNS = ("presentation", "slide", "split", "target", "baseline", "candidate")
SPLITS = {"train", "validation", "test"}


@dataclass(frozen=True)
class Prediction:
    presentation: str
    slide: str
    split: str
    target: float
    baseline: float
    candidate: float


def load_predictions(path: Path) -> list[Prediction]:
    rows = []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"Expected CSV columns in order: {', '.join(COLUMNS)}.")
        for raw in reader:
            line = reader.line_num
            if None in raw or any(value is None for value in raw.values()):
                raise ValueError(f"Line {line}: expected exactly six fields.")
            values = []
            for key in ("target", "baseline", "candidate"):
                try:
                    value = float(raw[key])
                except ValueError as error:
                    raise ValueError(f"Line {line}: {key} must be a number.") from error
                if not math.isfinite(value):
                    raise ValueError(f"Line {line}: {key} must be finite.")
                values.append(value)
            rows.append(Prediction(raw["presentation"].strip(), raw["slide"].strip(),
                                   raw["split"].strip(), *values))
    return rows


def evaluate(rows: list[Prediction], samples: int = 2000, seed: int = 1729) -> dict:
    if samples < 100:
        raise ValueError("Use at least 100 bootstrap samples.")
    splits_by_deck = {}
    seen_slides = set()
    test_by_deck = defaultdict(list)
    for row in rows:
        if not row.presentation or not row.slide or row.split not in SPLITS:
            raise ValueError("Each row needs presentation and slide IDs and a valid split.")
        if not all(math.isfinite(x) for x in (row.target, row.baseline, row.candidate)):
            raise ValueError("Targets and predictions must be finite.")
        if splits_by_deck.setdefault(row.presentation, row.split) != row.split:
            raise ValueError(f"Presentation {row.presentation!r} crosses splits.")
        key = (row.presentation, row.slide)
        if key in seen_slides:
            raise ValueError(f"Duplicate slide {row.slide!r} in {row.presentation!r}.")
        seen_slides.add(key)
        if row.split == "test":
            test_by_deck[row.presentation].append(row)

    if len(test_by_deck) < 2:
        raise ValueError("Use at least two held-out presentations.")

    # Collapse each resampling unit once. Every selected deck contributes all its slides.
    summaries = []
    for deck in sorted(test_by_deck):
        group = test_by_deck[deck]
        baseline = math.fsum(abs(row.target - row.baseline) for row in group)
        candidate = math.fsum(abs(row.target - row.candidate) for row in group)
        summaries.append((len(group), baseline, candidate))

    count = sum(size for size, _, _ in summaries)
    baseline_mae = math.fsum(score for _, score, _ in summaries) / count
    candidate_mae = math.fsum(score for _, _, score in summaries) / count

    rng = random.Random(seed)
    differences = []
    for _ in range(samples):
        draw = rng.choices(summaries, k=len(summaries))
        difference = math.fsum(candidate - baseline for _, baseline, candidate in draw)
        differences.append(difference / sum(size for size, _, _ in draw))
    cuts = statistics.quantiles(differences, n=40, method="inclusive")

    return {
        "test_presentations": len(summaries),
        "test_slides": count,
        "baseline_mae": baseline_mae,
        "candidate_mae": candidate_mae,
        "candidate_minus_baseline_mae": candidate_mae - baseline_mae,
        "bootstrap_95_percent_interval": [cuts[0], cuts[-1]],
        "bootstrap_samples": samples,
        "seed": seed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("csv", type=Path)
    parser.add_argument("--samples", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=1729)
    args = parser.parse_args(argv)
    try:
        result = evaluate(load_predictions(args.csv), args.samples, args.seed)
    except (OSError, ValueError, csv.Error) as error:
        print(f"Evaluation failed: {error}", file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, allow_nan=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
