# Development guide

This guide contains the implementation and reproducibility details kept out of
the portfolio-focused README.

## Architecture

The Streamlit frontend sends selected titles to a FastAPI service. The service
validates input, averages TF-IDF word-bigram vectors, retrieves candidates from
local Qdrant, and ranks results with 70 percent vector search plus 30 percent
average vector similarity. If no semantic candidate is available, it ranks by
catalog score and member count.

```text
data/demo_anime.csv --> build_artifacts --> artifacts/anime.csv + embeddings.npy
                                            Qdrant local index
Streamlit --> ANIME_API_URL --> FastAPI --> validated artifacts
```

`src/build_artifacts.py` uses pinned dependencies and deterministic input order.
Given the same CSV, it produces matching catalog and embedding checksums.

## Data and artifacts

`data/demo_anime.csv` is a tracked 12-title demo fixture. It is sufficient for
a fresh clone. Full Tenrai exports, indexes, embeddings, models, caches, local
databases, environment files, and credentials are ignored by Git.

Artifacts contain `anime.csv`, `embeddings.npy`, `qdrant_db/`, and
`manifest.json`. Startup validates the files and checksums. If they are absent
or invalid, build the demo again:

```powershell
python src/build_artifacts.py --demo
```

## Setup

Python 3.11 is required.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/build_artifacts.py --demo
```

## Run locally

Start the API:

```powershell
python -m uvicorn app.main:create_app --factory --reload
```

In another terminal, start the frontend:

```powershell
$env:ANIME_API_URL = "http://127.0.0.1:8000"
$env:ANIME_CATALOG_PATH = "data/demo_anime.csv"
python -m streamlit run frontend/app.py
```

`ANIME_API_URL` changes the frontend endpoint without a code change. For a
custom catalog, set `ANIME_CATALOG_PATH` to the CSV used to build the artifacts
and set `ANIME_ARTIFACT_DIR` for the API.

## Build a larger Tenrai catalog

The fetcher is strict SFW by default and handles public rate limits. A server
key is optional and must remain in the environment.

```powershell
$env:TENRAI_SERVER_KEY = "do-not-commit-this-value"
python src/fetch_tenrai.py --pages 10 --output data/tenrai_anime.csv
python src/build_artifacts.py --source data/tenrai_anime.csv
```

Use `--no-strict-sfw` only when the product policy allows it. Do not commit the
generated CSV or artifacts.

## External Qdrant

For multiple API instances, use the included Compose service:

```powershell
docker compose up -d qdrant
python src/build_artifacts.py --demo --qdrant-url http://127.0.0.1:6333 --replace
$env:ANIME_QDRANT_URL = "http://127.0.0.1:6333"
python -m uvicorn app.main:create_app --factory
```

Pass `QDRANT_API_KEY` through an environment variable when required. The
builder requires `--replace` before replacing a remote collection.

## Evaluate recommendation quality

Run an offline leave-one-out evaluation against the catalog. Each anime is a
query in turn, and shared genres serve as a relevance proxy:

```powershell
python -m src.evaluate_recommendations --source data/demo_anime.csv --k 5
python -m src.evaluate_recommendations --source data/tenrai_anime.csv --k 10 --output evaluation.json
```

The JSON report includes Precision@K, Recall@K, NDCG@K, catalog coverage, and
intra-list diversity. Its detection section lists queries whose top K have no
shared genre, duplicate titles, missing synopsis or genre metadata, and
zero-vector titles. Genre overlap is only a proxy; without user ratings or
watch history, these metrics do not measure observed satisfaction.

## Verification

```powershell
ruff check app src frontend tests
pytest -q
python src/build_artifacts.py --demo
```

Tests cover input validation, duplicate and unknown titles, empty results,
fallback behavior, ranking, deterministic artifacts, Tenrai normalization, and
startup validation. GitHub Actions runs lint, tests, a demo build, and an API
startup smoke test on Python 3.11.

## Limitations

- The recommender is content based and does not learn from user accounts,
  watch history, or ratings.
- Full-catalog quality depends on Tenrai metadata and the licensing rights for
  the selected data source.
