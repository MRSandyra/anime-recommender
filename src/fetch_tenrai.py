"""Fetch a reproducible local anime catalog from the Tenrai public API."""

from __future__ import annotations

import argparse
import os
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import pandas as pd
import requests

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_API_BASE_URL = "https://api.tenrai.org/v1"
DEFAULT_OUTPUT = ROOT_DIR / "data" / "tenrai_anime.csv"
CATALOG_COLUMNS = ["anime_id", "title", "synopsis", "genres", "score", "members", "image_url"]


def get_headers() -> dict[str, str]:
    """Read the optional higher-throughput key without persisting it."""
    server_key = os.getenv("TENRAI_SERVER_KEY")
    return {"X-Server-Key": server_key} if server_key else {}


def names(values: Any) -> list[str]:
    if not isinstance(values, list):
        return []
    return [str(value["name"]) for value in values if isinstance(value, dict) and value.get("name")]


def normalize_anime(record: dict[str, Any]) -> dict[str, Any] | None:
    """Map Tenrai's Jikan-v4-compatible response to the build input contract."""
    anime_id = record.get("mal_id")
    title = record.get("title") or record.get("title_english")
    if not isinstance(anime_id, int) or not isinstance(title, str) or not title.strip():
        return None
    tags: list[str] = []
    for field in ("genres", "explicit_genres", "themes", "demographics"):
        tags.extend(names(record.get(field)))
    images = record.get("images")
    image_url = ""
    if isinstance(images, dict):
        jpg = images.get("jpg")
        if isinstance(jpg, dict):
            image_url = str(
                jpg.get("large_image_url")
                or jpg.get("image_url")
                or jpg.get("small_image_url")
                or ""
            )
    return {
        "anime_id": anime_id,
        "title": title.strip(),
        "synopsis": str(record.get("synopsis") or ""),
        "genres": ", ".join(dict.fromkeys(tags)),
        "score": float(record.get("score") or 0.0),
        "members": int(record.get("members") or 0),
        "image_url": image_url,
    }


def fetch_page(
    session: requests.Session,
    api_base_url: str,
    page: int,
    limit: int,
    strict_sfw: bool,
    letter: str | None = None,
    retries: int = 3,
) -> dict[str, Any]:
    """Fetch one page and obey retry-after when Tenrai rate-limits the client."""
    params: dict[str, str | int] = {"page": page, "limit": limit}
    if strict_sfw:
        params["sfw-strict"] = "true"
    if letter:
        params["letter"] = letter
    for attempt in range(retries):
        response = session.get(
            f"{api_base_url.rstrip('/')}/anime",
            params=params,
            headers=get_headers(),
            timeout=30,
        )
        if response.status_code == 200:
            payload = response.json()
            if not isinstance(payload, dict):
                raise ValueError("Tenrai returned a non-object JSON response")
            return payload
        if response.status_code == 429 or response.status_code >= 500:
            retry_after = response.headers.get("Retry-After")
            delay = float(retry_after) if retry_after else 2**attempt
            time.sleep(delay)
            continue
        response.raise_for_status()
    raise RuntimeError(f"Tenrai request failed after {retries} attempts for page {page}")


def fetch_catalog(
    session: requests.Session,
    api_base_url: str,
    pages: int,
    limit: int,
    strict_sfw: bool,
    pause_seconds: float,
    letter: str | None = None,
    checkpoint: Callable[[pd.DataFrame], None] | None = None,
    start_page: int = 1,
) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for page in range(start_page, start_page + pages):
        payload = fetch_page(session, api_base_url, page, limit, strict_sfw, letter)
        data = payload.get("data", [])
        if not isinstance(data, list):
            raise ValueError("Tenrai response does not contain a data array")
        rows.extend(row for item in data if (row := normalize_anime(item)) is not None)
        if checkpoint:
            checkpoint(pd.DataFrame(rows, columns=CATALOG_COLUMNS))
        if page % 25 == 0:
            print(f"Fetched {len(rows)} raw anime rows through page {page}.", flush=True)
        pagination = payload.get("pagination", {})
        if not isinstance(pagination, dict) or not pagination.get("has_next_page", False):
            break
        if pause_seconds:
            time.sleep(pause_seconds)
    catalog = pd.DataFrame(rows, columns=CATALOG_COLUMNS)
    return catalog.drop_duplicates(subset="anime_id", keep="first").reset_index(drop=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pages", type=int, default=10, help="Maximum pages to fetch.")
    parser.add_argument("--start-page", type=int, default=1, help="First page to fetch.")
    parser.add_argument("--limit", type=int, default=25, help="Records per request (1-25).")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT, help="Destination CSV.")
    parser.add_argument("--letter", help="Restrict the catalog query to one initial letter.")
    parser.add_argument(
        "--append", action="store_true", help="Merge fetched rows into an existing output CSV."
    )
    parser.add_argument(
        "--api-base-url",
        default=os.getenv("TENRAI_API_BASE_URL", DEFAULT_API_BASE_URL),
        help="Tenrai API base URL; defaults to the public v1 endpoint.",
    )
    parser.add_argument(
        "--no-strict-sfw", action="store_true", help="Include non-SFW catalog entries."
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.pages < 1:
        raise ValueError("--pages must be at least 1")
    if args.start_page < 1:
        raise ValueError("--start-page must be at least 1")
    if not 1 <= args.limit <= 25:
        raise ValueError("--limit must be between 1 and 25")
    if args.letter and (len(args.letter) != 1 or not args.letter.isalpha()):
        raise ValueError("--letter must be exactly one alphabetic character")

    existing = pd.DataFrame(columns=CATALOG_COLUMNS)
    if args.append and args.output.exists():
        existing = pd.read_csv(args.output)

    def checkpoint(catalog: pd.DataFrame) -> None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        merged = pd.concat([existing, catalog], ignore_index=True)
        merged.drop_duplicates(subset="anime_id", keep="first").to_csv(
            args.output, index=False, lineterminator="\n"
        )

    # Public Tenrai permits four requests per second; stay below that rate.
    catalog = fetch_catalog(
        requests.Session(),
        args.api_base_url,
        args.pages,
        args.limit,
        strict_sfw=not args.no_strict_sfw,
        pause_seconds=0.3,
        letter=args.letter,
        checkpoint=checkpoint,
        start_page=args.start_page,
    )
    if catalog.empty:
        raise RuntimeError("Tenrai returned no indexable anime")
    checkpoint(catalog)
    total = len(pd.read_csv(args.output))
    print(f"Fetched {len(catalog)} anime this batch; {total} total in {args.output.resolve()}.")


if __name__ == "__main__":
    main()
