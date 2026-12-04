"""FastAPI application for the reproducible Anime Recommender demo."""

from __future__ import annotations

import hashlib
import json
import os
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, field_validator
from qdrant_client import QdrantClient

ROOT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_ARTIFACT_DIR = ROOT_DIR / "artifacts"
COLLECTION_NAME = "anime"


class ArtifactValidationError(RuntimeError):
    """Raised when generated runtime assets are not usable."""


class RecommendRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    liked_anime: list[str] = Field(min_length=1, max_length=3)

    @field_validator("liked_anime")
    @classmethod
    def normalise_and_validate_titles(cls, titles: list[str]) -> list[str]:
        cleaned: list[str] = []
        seen: set[str] = set()
        for title in titles:
            normalized = title.strip()
            if not normalized:
                raise ValueError("liked_anime cannot contain blank titles")
            key = normalized.casefold()
            if key in seen:
                raise ValueError("liked_anime cannot contain duplicate titles")
            seen.add(key)
            cleaned.append(normalized)
        return cleaned


@dataclass(frozen=True)
class Recommendation:
    title: str
    score: float
    image_url: str
    reasons: list[str]


def artifact_build_command() -> str:
    return "python src/build_artifacts.py --demo"


def artifact_paths(artifact_dir: Path) -> dict[str, Path]:
    return {
        "catalog": artifact_dir / "anime.csv",
        "embeddings": artifact_dir / "embeddings.npy",
        "manifest": artifact_dir / "manifest.json",
        "qdrant": artifact_dir / "qdrant_db",
    }


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class RecommendationService:
    """Loads validated artifacts and serves deterministic hybrid recommendations."""

    def __init__(
        self,
        catalog: pd.DataFrame,
        embeddings: np.ndarray,
        client: QdrantClient,
        collection_name: str,
        qdrant_mode: str,
    ):
        self.catalog = catalog.reset_index(drop=True)
        self.embeddings = embeddings
        self.client = client
        self.collection_name = collection_name
        self.qdrant_mode = qdrant_mode
        self.title_to_index: dict[str, int] = {}
        self.anime_id_to_index: dict[int, int] = {}
        for index, row in self.catalog.iterrows():
            # First entry wins so duplicate catalog titles resolve consistently.
            self.title_to_index.setdefault(str(row.title).casefold(), index)
            self.anime_id_to_index[int(row.anime_id)] = index

    @classmethod
    def from_artifacts(cls, artifact_dir: Path) -> RecommendationService:
        paths = artifact_paths(artifact_dir)
        qdrant_url = os.getenv("ANIME_QDRANT_URL")
        required_paths = {name: path for name, path in paths.items() if name != "qdrant"}
        if not qdrant_url:
            required_paths["qdrant"] = paths["qdrant"]
        missing = [name for name, path in required_paths.items() if not path.exists()]
        if missing:
            joined = ", ".join(missing)
            raise ArtifactValidationError(
                f"Missing required artifacts: {joined}. Run `{artifact_build_command()}` "
                f"from the repository root (artifact directory: {artifact_dir})."
            )

        try:
            manifest = json.loads(paths["manifest"].read_text(encoding="utf-8"))
            catalog = pd.read_csv(paths["catalog"])
            embeddings = np.load(paths["embeddings"], allow_pickle=False)
        except (OSError, ValueError, json.JSONDecodeError) as error:
            raise ArtifactValidationError(
                f"Could not read artifacts in {artifact_dir}: {error}. "
                f"Rebuild them with `{artifact_build_command()}`."
            ) from error

        required_columns = {"anime_id", "title", "genres", "score", "members"}
        absent_columns = sorted(required_columns - set(catalog.columns))
        errors: list[str] = []
        if absent_columns:
            errors.append(f"catalog columns missing: {', '.join(absent_columns)}")
        if embeddings.ndim != 2 or len(catalog) != len(embeddings):
            errors.append("catalog row count does not match the embedding matrix")
        if manifest.get("catalog_sha256") != sha256(paths["catalog"]):
            errors.append("catalog checksum does not match manifest")
        if manifest.get("embeddings_sha256") != sha256(paths["embeddings"]):
            errors.append("embedding checksum does not match manifest")
        if errors:
            raise ArtifactValidationError(
                f"Invalid artifacts: {'; '.join(errors)}. "
                f"Rebuild them with `{artifact_build_command()}`."
            )

        qdrant_metadata = manifest.get("qdrant", {})
        if not isinstance(qdrant_metadata, dict):
            qdrant_metadata = {}
        collection_name = os.getenv(
            "ANIME_QDRANT_COLLECTION", str(qdrant_metadata.get("collection", COLLECTION_NAME))
        )
        if qdrant_url:
            client = QdrantClient(url=qdrant_url, api_key=os.getenv("QDRANT_API_KEY"))
            qdrant_mode = "remote"
        else:
            # FastAPI's TestClient (and some ASGI servers) starts lifespan in a
            # worker thread; allow Qdrant's embedded SQLite connection there.
            client = QdrantClient(
                path=str(paths["qdrant"]), force_disable_check_same_thread=True
            )
            qdrant_mode = "local"
        try:
            exists = client.collection_exists(collection_name)
        except AttributeError:  # Compatibility with older qdrant-client releases.
            try:
                client.get_collection(collection_name)
                exists = True
            except Exception:  # pragma: no cover - compatibility guard
                exists = False
        if not exists:
            client.close()
            raise ArtifactValidationError(
                f"Qdrant collection '{collection_name}' is missing. "
                f"Rebuild it with `{artifact_build_command()}`."
            )
        return cls(catalog, embeddings, client, collection_name, qdrant_mode)

    def close(self) -> None:
        self.client.close()

    def resolve_titles(self, titles: list[str]) -> tuple[list[int], list[str]]:
        indexes: list[int] = []
        unknown: list[str] = []
        for title in titles:
            index = self.title_to_index.get(title.casefold())
            if index is None:
                unknown.append(title)
            else:
                indexes.append(index)
        return indexes, unknown

    def _search(self, query_vector: np.ndarray) -> list[Any]:
        response = self.client.query_points(
            collection_name=self.collection_name,
            query=query_vector.tolist(),
            limit=min(100, len(self.catalog)),
        )
        return list(response.points)

    @staticmethod
    def _tags(row: pd.Series) -> dict[str, str]:
        """Return catalog tags keyed case-insensitively while retaining their labels."""
        tags: dict[str, str] = {}
        for raw_tag in str(row.get("genres", "")).split(","):
            tag = raw_tag.strip()
            if tag:
                tags[tag.casefold()] = tag
        return tags

    @staticmethod
    def _join_tags(tags: list[str]) -> str:
        if len(tags) == 1:
            return tags[0]
        if len(tags) == 2:
            return f"{tags[0]} dan {tags[1]}"
        return f"{', '.join(tags[:-1])}, dan {tags[-1]}"

    def _semantic_reasons(self, candidate_index: int, liked_indexes: list[int]) -> list[str]:
        candidate_tags = self._tags(self.catalog.iloc[candidate_index])
        liked_tags: dict[str, str] = {}
        for liked_index in liked_indexes:
            liked_tags.update(self._tags(self.catalog.iloc[liked_index]))
        shared_tags = [
            candidate_tags[key] for key in candidate_tags if key in liked_tags
        ][:3]

        if shared_tags:
            return [
                "Memiliki tag mirip dengan pilihan Anda: "
                f"{self._join_tags(shared_tags)}."
            ]
        return ["Cerita dan metadata anime ini mirip dengan pilihan Anda."]

    def _fallback(self, liked_indexes: set[int]) -> list[Recommendation]:
        candidates = self.catalog.loc[~self.catalog.index.isin(liked_indexes)].copy()
        if candidates.empty:
            return []
        ratings = pd.to_numeric(candidates["score"], errors="coerce").fillna(0.0)
        members = pd.to_numeric(candidates["members"], errors="coerce").fillna(0.0)
        rating_scale = max(float(ratings.max() - ratings.min()), 1e-9)
        member_scale = max(float(members.max() - members.min()), 1e-9)
        candidates["fallback_score"] = 0.8 * (ratings - ratings.min()) / rating_scale
        candidates["fallback_score"] += 0.2 * (members - members.min()) / member_scale
        candidates = candidates.sort_values(
            ["fallback_score", "title"], ascending=[False, True], kind="stable"
        )
        return [
            Recommendation(
                str(row.title),
                float(row.fallback_score),
                str(getattr(row, "image_url", "") or ""),
                ["Kandidat serupa terbatas, jadi dipilih dari rating dan popularitas katalog."],
            )
            for row in candidates.head(10).itertuples()
        ]

    def recommend(self, titles: list[str]) -> tuple[list[Recommendation], str]:
        liked_indexes, unknown_titles = self.resolve_titles(titles)
        if unknown_titles:
            raise KeyError(", ".join(unknown_titles))

        liked_index_set = set(liked_indexes)
        query_vector = np.mean(self.embeddings[liked_indexes], axis=0)
        hits = self._search(query_vector)
        scored: list[Recommendation] = []
        liked_vectors = self.embeddings[liked_indexes]
        for hit in hits:
            payload = hit.payload or {}
            anime_id = payload.get("anime_id")
            if anime_id is None:
                continue
            candidate_index = self.anime_id_to_index.get(int(anime_id))
            if candidate_index is None or candidate_index in liked_index_set:
                continue
            candidate = self.embeddings[candidate_index]
            denominator = np.linalg.norm(liked_vectors, axis=1) * np.linalg.norm(candidate)
            similarities = np.divide(
                liked_vectors @ candidate,
                denominator,
                out=np.zeros_like(denominator, dtype=float),
                where=denominator != 0,
            )
            collaborative_score = float((np.mean(similarities) + 1.0) / 2.0)
            content_score = float(np.clip((float(hit.score) + 1.0) / 2.0, 0.0, 1.0))
            hybrid_score = 0.7 * content_score + 0.3 * collaborative_score
            candidate_row = self.catalog.iloc[candidate_index]
            scored.append(
                Recommendation(
                    str(candidate_row.title),
                    hybrid_score,
                    str(candidate_row.get("image_url", "") or ""),
                    self._semantic_reasons(candidate_index, liked_indexes),
                )
            )

        if not scored:
            fallback = self._fallback(liked_index_set)
            return (fallback, "popularity_fallback" if fallback else "no_candidates")
        scored.sort(key=lambda item: (-item.score, item.title.casefold()))
        return scored[:10], "semantic_hybrid"


def configured_artifact_dir() -> Path:
    configured = os.getenv("ANIME_ARTIFACT_DIR")
    return Path(configured).expanduser().resolve() if configured else DEFAULT_ARTIFACT_DIR


def create_app(artifact_dir: Path | None = None, *, validate: bool = True) -> FastAPI:
    selected_artifact_dir = artifact_dir or configured_artifact_dir()
    service = RecommendationService.from_artifacts(selected_artifact_dir) if validate else None

    @asynccontextmanager
    async def lifespan(application: FastAPI):
        if service is None:
            raise ArtifactValidationError(
                "Application was created without artifact validation. Start the API with "
                "`python -m uvicorn app.main:create_app --factory`."
            )
        application.state.service = service
        try:
            yield
        finally:
            service.close()

    application = FastAPI(title="Anime Recommender API", version="1.0.0", lifespan=lifespan)

    @application.post("/recommend")
    def recommend(payload: RecommendRequest, request: Request) -> dict[str, Any]:
        service: RecommendationService = request.app.state.service
        try:
            recommendations, strategy = service.recommend(payload.liked_anime)
        except KeyError as error:
            unknown_titles = [title for title in str(error).strip("'").split(", ") if title]
            raise HTTPException(
                status_code=404,
                detail={"message": "Unknown anime title(s)", "titles": unknown_titles},
            ) from error
        return {
            "recommendations": [
                {
                    "title": item.title,
                    "score": round(item.score, 4),
                    "image_url": item.image_url,
                    "reasons": item.reasons,
                }
                for item in recommendations
            ],
            "strategy": strategy,
        }

    @application.get("/")
    def root(request: Request) -> dict[str, Any]:
        service: RecommendationService = request.app.state.service
        return {"status": "ok", "anime_count": len(service.catalog)}

    @application.get("/health")
    def health(request: Request) -> dict[str, Any]:
        service: RecommendationService = request.app.state.service
        return {
            "status": "ok",
            "anime_count": len(service.catalog),
            "embedding_dimensions": int(service.embeddings.shape[1]),
            "qdrant_mode": service.qdrant_mode,
        }

    return application


# Keep a conventional ASGI export for tooling, but use create_app as a Uvicorn
# factory so artifact validation happens before its asynchronous lifespan starts.
app = create_app(validate=False)
