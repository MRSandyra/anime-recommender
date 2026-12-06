"""Evaluate recommendation ranking with genre-based relevance proxies."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from src.build_artifacts import content_embeddings, validate_source

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT_DIR / "data" / "demo_anime.csv"


def genre_tags(value: object) -> set[str]:
    return {tag.strip().casefold() for tag in str(value).split(",") if tag.strip()}


def evaluate_catalog(catalog: pd.DataFrame, *, k: int = 10) -> dict[str, Any]:
    """Evaluate every catalog title as a leave-one-out query.

    Genre overlap is a relevance proxy, not observed user preference. Content
    cosine is the same ordering signal used by the single-title API query.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    rows = catalog.reset_index(drop=True)
    vectors = content_embeddings(rows).astype(np.float64)
    norms = np.linalg.norm(vectors, axis=1)
    normalized = np.divide(
        vectors,
        norms[:, None],
        out=np.zeros_like(vectors),
        where=norms[:, None] != 0,
    )
    tags = [genre_tags(value) for value in rows["genres"]]
    actual_k = min(k, max(0, len(rows) - 1))
    precisions: list[float] = []
    recalls: list[float] = []
    ndcgs: list[float] = []
    diversities: list[float] = []
    recommended_indexes: set[int] = set()
    weak_queries: list[dict[str, Any]] = []

    for query_index, query_tags in enumerate(tags):
        similarities = normalized @ normalized[query_index]
        order = np.argsort(-similarities, kind="stable")
        ranked = [int(index) for index in order if index != query_index][:actual_k]
        recommended_indexes.update(ranked)
        relevant = [
            index
            for index, candidate_tags in enumerate(tags)
            if index != query_index and query_tags & candidate_tags
        ]
        relevance = [int(bool(query_tags & tags[index])) for index in ranked]
        precision = sum(relevance) / actual_k if actual_k else 0.0
        recall = sum(relevance) / len(relevant) if relevant else 0.0
        dcg = sum(value / np.log2(position + 2) for position, value in enumerate(relevance))
        ideal_count = min(len(relevant), actual_k)
        idcg = sum(1 / np.log2(position + 2) for position in range(ideal_count))
        precisions.append(precision)
        recalls.append(recall)
        ndcgs.append(dcg / idcg if idcg else 0.0)
        if len(ranked) > 1:
            pairwise = [
                1.0 - float(normalized[left] @ normalized[right])
                for position, left in enumerate(ranked)
                for right in ranked[position + 1 :]
            ]
            diversities.append(float(np.mean(pairwise)))
        else:
            diversities.append(0.0)
        if not any(relevance):
            weak_queries.append(
                {
                    "title": str(rows.iloc[query_index]["title"]),
                    "issue": "no_genre_match_in_top_k",
                }
            )

    titles = rows["title"].astype(str).str.strip().str.casefold()
    duplicate_title_mask = titles.duplicated(keep=False)
    duplicates = sorted(rows.loc[duplicate_title_mask, "title"].astype(str).unique().tolist())
    missing_metadata: list[dict[str, str]] = []
    for index, row in rows.iterrows():
        missing = [
            column for column in ("synopsis", "genres")
            if not str(row.get(column, "")).strip()
        ]
        if missing:
            missing_metadata.append({"title": str(row["title"]), "missing": missing})
    zero_vectors = [
        str(rows.iloc[index]["title"])
        for index, norm in enumerate(norms)
        if norm == 0
    ]

    return {
        "k": actual_k,
        "query_count": len(rows),
        "metrics": {
            f"precision@{actual_k}": float(np.mean(precisions)) if precisions else 0.0,
            f"recall@{actual_k}": float(np.mean(recalls)) if recalls else 0.0,
            f"ndcg@{actual_k}": float(np.mean(ndcgs)) if ndcgs else 0.0,
            "catalog_coverage": len(recommended_indexes) / len(rows) if len(rows) else 0.0,
            f"intra_list_diversity@{actual_k}": float(np.mean(diversities)) if diversities else 0.0,
        },
        "detection": {
            "weak_queries": weak_queries,
            "duplicate_titles": duplicates,
            "missing_metadata": missing_metadata,
            "zero_embedding_titles": zero_vectors,
        },
        "evaluation_note": (
            "Genre overlap is a proxy for relevance; this is offline validation, "
            "not a measure of observed user satisfaction."
        ),
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source", type=Path, default=DEFAULT_SOURCE, help="Catalog CSV to evaluate."
    )
    parser.add_argument("--k", type=int, default=10, help="Top-k cutoff for ranking metrics.")
    parser.add_argument("--output", type=Path, help="Optional JSON report path.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    catalog = validate_source(args.source.resolve())
    report = evaluate_catalog(catalog, k=args.k)
    serialized = json.dumps(report, indent=2, ensure_ascii=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(serialized + "\n", encoding="utf-8")
        print(f"Report written to {args.output.resolve()}")
    else:
        print(serialized)


if __name__ == "__main__":
    main()
