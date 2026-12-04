"""Build deterministic TF-IDF artifacts and a Qdrant index for the API."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_SOURCE = ROOT_DIR / "data" / "demo_anime.csv"
DEFAULT_OUTPUT = ROOT_DIR / "artifacts"
COLLECTION_NAME = "anime"
MAX_FEATURES = 512
UPSERT_BATCH_SIZE = 2048
REQUIRED_COLUMNS = {"anime_id", "title", "synopsis", "genres", "score", "members"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def content_embeddings(rows: pd.DataFrame) -> np.ndarray:
    """Create reproducible normalized TF-IDF word-and-bigram content vectors."""
    corpus = [
        f"{row.title} {row.synopsis} {row.genres}".casefold()
        for row in rows.itertuples(index=False)
    ]
    vectorizer = TfidfVectorizer(
        dtype=np.float32,
        lowercase=False,
        max_features=MAX_FEATURES,
        ngram_range=(1, 2),
        norm="l2",
        strip_accents="unicode",
    )
    return vectorizer.fit_transform(corpus).toarray().astype(np.float32, copy=False)


def validate_source(source: Path) -> pd.DataFrame:
    if not source.is_file():
        raise ValueError(f"Source catalog does not exist: {source}")
    catalog = pd.read_csv(source).fillna("").reset_index(drop=True)
    missing = sorted(REQUIRED_COLUMNS - set(catalog.columns))
    if missing:
        raise ValueError(f"Source catalog is missing required columns: {', '.join(missing)}")
    if catalog.empty:
        raise ValueError("Source catalog must contain at least one row")
    if catalog["anime_id"].duplicated().any():
        raise ValueError("Source catalog contains duplicate anime_id values")
    if catalog["title"].astype(str).str.strip().eq("").any():
        raise ValueError("Source catalog contains blank titles")
    return catalog


def build_artifacts(
    source: Path,
    output: Path,
    *,
    qdrant_url: str | None = None,
    collection_name: str = COLLECTION_NAME,
    replace: bool = False,
) -> dict[str, object]:
    catalog = validate_source(source)
    embeddings = content_embeddings(catalog)
    output.mkdir(parents=True, exist_ok=True)
    catalog_path = output / "anime.csv"
    embeddings_path = output / "embeddings.npy"
    catalog.to_csv(catalog_path, index=False, lineterminator="\n")
    np.save(embeddings_path, embeddings, allow_pickle=False)

    qdrant_path = output / "qdrant_db"
    if qdrant_url:
        client = QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
        qdrant_metadata: dict[str, str] = {"mode": "remote", "url": qdrant_url}
    else:
        if qdrant_path.exists():
            shutil.rmtree(qdrant_path)
        client = QdrantClient(path=str(qdrant_path))
        qdrant_metadata = {"mode": "local", "path": "qdrant_db"}
    try:
        if client.collection_exists(collection_name):
            if qdrant_url and not replace:
                raise ValueError(
                    f"Collection '{collection_name}' already exists at {qdrant_url}. "
                    "Pass --replace to recreate it explicitly."
                )
            client.delete_collection(collection_name)
        client.create_collection(
            collection_name=collection_name,
            vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
        )
        for start in range(0, len(catalog), UPSERT_BATCH_SIZE):
            batch = catalog.iloc[start : start + UPSERT_BATCH_SIZE]
            points = [
                PointStruct(
                    id=index,
                    vector=embeddings[index].tolist(),
                    payload={
                        "anime_id": int(row.anime_id),
                        "title": str(row.title),
                        "genres": str(row.genres),
                        "image_url": str(getattr(row, "image_url", "") or ""),
                    },
                )
                for index, row in zip(batch.index, batch.itertuples(index=False), strict=True)
            ]
            client.upsert(collection_name=collection_name, points=points, wait=True)
    finally:
        client.close()

    manifest = {
        "artifact_version": 1,
        "encoder": "tfidf-word-bigram-v1",
        "max_features": MAX_FEATURES,
        "vector_size": int(embeddings.shape[1]),
        "row_count": len(catalog),
        "source": str(source.resolve()),
        "source_sha256": sha256(source),
        "catalog_sha256": sha256(catalog_path),
        "embeddings_sha256": sha256(embeddings_path),
        "qdrant": {"collection": collection_name, **qdrant_metadata},
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--demo",
        action="store_true",
        help="Build the tracked, small demo catalog (the default source).",
    )
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE, help="CSV catalog to index.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Artifact directory.")
    parser.add_argument("--qdrant-url", help="Optional external Qdrant URL.")
    parser.add_argument("--collection", default=COLLECTION_NAME, help="Qdrant collection name.")
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Allow replacement of an existing collection when using --qdrant-url.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = DEFAULT_SOURCE if args.demo else args.source
    manifest = build_artifacts(
        source.resolve(),
        args.output.resolve(),
        qdrant_url=args.qdrant_url,
        collection_name=args.collection,
        replace=args.replace,
    )
    print(
        f"Built {manifest['row_count']} rows in {args.output.resolve()} "
        f"with {manifest['encoder']}."
    )


if __name__ == "__main__":
    main()
