"""Evaluate recipe rankings on a shared set of sampled candidates."""

import argparse
import csv
import json
import math
from collections import Counter
from collections.abc import Callable
from pathlib import Path


def mostpop_scores(train_path: Path) -> Counter[int]:
    """Count positive training interactions for each recipe index."""
    with train_path.open(encoding="utf-8", newline="") as source:
        return Counter(int(row["i"]) for row in csv.DictReader(source))


def evaluate_candidates(
    candidates_path: Path,
    score_items: Callable[[int, list[int]], list[float]],
    k: int = 10,
    *,
    tie_break: str = "item-index",
) -> tuple[dict[str, int | float], list[dict[str, int]]]:
    """Rank positives by score, breaking ties by item index or putting positives last."""
    if k < 1:
        raise ValueError("k must be positive")
    if tie_break not in ("item-index", "positive-last"):
        raise ValueError(f"Unknown tie break: {tie_break}")
    ranks = []
    hits = 0
    ndcg = 0.0
    with candidates_path.open(encoding="utf-8") as source:
        for line_number, line in enumerate(source, start=1):
            query = json.loads(line)
            user, positive = query["u"], query["pos_i"]
            items = [positive, *query["neg_i"]]
            if len(set(items)) != len(items):
                raise ValueError(f"Duplicate candidates at {candidates_path}:{line_number}")
            scores = [float(score) for score in score_items(user, items)]
            if len(scores) != len(items) or not all(map(math.isfinite, scores)):
                raise ValueError(f"Expected one finite score per candidate for user {user}")
            if tie_break == "positive-last":
                rank = 1 + sum(score >= scores[0] for score in scores[1:])
            else:
                positive_key = (-scores[0], positive)
                rank = 1 + sum((-score, item) < positive_key for item, score in zip(items, scores))
            ranks.append({"u": user, "pos_i": positive, "rank": rank})
            if rank <= k:
                hits += 1
                ndcg += 1 / math.log2(rank + 1)

    if not ranks:
        raise ValueError(f"No evaluation queries in {candidates_path}")
    count = len(ranks)
    return {"queries": count, f"HR@{k}": hits / count, f"NDCG@{k}": ndcg / count}, ranks


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate MostPop on validation candidates.")
    parser.add_argument("--data-dir", type=Path, default=Path("data/processed_sec4"))
    parser.add_argument("--out-dir", type=Path, default=Path("outputs/mostpop_valid"))
    parser.add_argument("--k", type=int, default=10)
    parser.add_argument("--tie-break", choices=["item-index", "positive-last"], default="item-index",
                        help="Use positive-last to match the LightFM evaluation")
    args = parser.parse_args()
    train_path = args.data_dir / "train.csv"
    candidates_path = args.data_dir / "valid_negatives.jsonl"
    popularity = mostpop_scores(train_path)

    def score_items(_user: int, items: list[int]) -> list[float]:
        return [popularity[item] for item in items]

    metrics, ranks = evaluate_candidates(candidates_path, score_items, args.k, tie_break=args.tie_break)
    summary = {
        "model": "MostPop",
        "train": str(train_path),
        "candidates": str(candidates_path),
        "tie_break": ("positive ranked after tied negatives" if args.tie_break == "positive-last"
                      else "ascending item index"),
        **metrics,
    }
    args.out_dir.mkdir(parents=True, exist_ok=True)
    with (args.out_dir / "ranks.csv").open("w", encoding="utf-8", newline="") as target:
        writer = csv.DictWriter(target, fieldnames=["u", "pos_i", "rank"], lineterminator="\n")
        writer.writeheader()
        writer.writerows(ranks)
    summary_json = json.dumps(summary, indent=2)
    (args.out_dir / "metrics.json").write_text(summary_json + "\n", encoding="utf-8")
    print(summary_json)


if __name__ == "__main__":
    main()
