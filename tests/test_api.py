from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
from pydantic import ValidationError

from app.main import RecommendationService, RecommendRequest
from src.build_artifacts import build_artifacts
from src.fetch_tenrai import fetch_catalog, normalize_anime


@pytest.fixture(scope="session")
def artifact_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    output = tmp_path_factory.mktemp("artifacts")
    source = Path(__file__).resolve().parents[1] / "data" / "demo_anime.csv"
    build_artifacts(source, output)
    return output


@pytest.fixture
def service(artifact_dir: Path):
    recommendation_service = RecommendationService.from_artifacts(artifact_dir)
    yield recommendation_service
    recommendation_service.close()


def test_startup_smoke(artifact_dir: Path) -> None:
    recommendation_service = RecommendationService.from_artifacts(artifact_dir)
    try:
        assert len(recommendation_service.catalog) == 12
    finally:
        recommendation_service.close()


def test_artifact_build_is_reproducible(tmp_path: Path) -> None:
    source = Path(__file__).resolve().parents[1] / "data" / "demo_anime.csv"
    first_manifest = build_artifacts(source, tmp_path / "first")
    second_manifest = build_artifacts(source, tmp_path / "second")
    assert first_manifest["encoder"] == "tfidf-word-bigram-v1"
    assert first_manifest["embeddings_sha256"] == second_manifest["embeddings_sha256"]
    assert first_manifest["catalog_sha256"] == second_manifest["catalog_sha256"]


def test_normalize_tenrai_anime_includes_richer_tags() -> None:
    normalized = normalize_anime(
        {
            "mal_id": 1,
            "title": "Cowboy Bebop",
            "synopsis": "Space western.",
            "genres": [{"name": "Action"}],
            "themes": [{"name": "Adult Cast"}],
            "demographics": [{"name": "Seinen"}],
            "images": {"jpg": {"large_image_url": "https://example.test/cowboy-bebop.jpg"}},
            "score": 8.75,
            "members": 2000000,
        }
    )
    assert normalized == {
        "anime_id": 1,
        "title": "Cowboy Bebop",
        "synopsis": "Space western.",
        "genres": "Action, Adult Cast, Seinen",
        "score": 8.75,
        "members": 2000000,
        "image_url": "https://example.test/cowboy-bebop.jpg",
    }


def test_fetch_tenrai_catalog_stops_at_last_page_and_deduplicates() -> None:
    class Response:
        status_code = 200
        headers: dict[str, str] = {}

        def __init__(self, payload: dict[str, object]):
            self.payload = payload

        def json(self) -> dict[str, object]:
            return self.payload

    class Session:
        def __init__(self) -> None:
            self.calls: list[dict[str, object]] = []
            self.payloads = [
                {
                    "data": [{"mal_id": 1, "title": "First"}],
                    "pagination": {"has_next_page": True},
                },
                {
                    "data": [
                        {"mal_id": 1, "title": "Duplicate"},
                        {"mal_id": 2, "title": "Second", "score": 9},
                    ],
                    "pagination": {"has_next_page": False},
                },
            ]

        def get(self, _: str, **kwargs: object) -> Response:
            self.calls.append(kwargs)
            return Response(self.payloads.pop(0))

    session = Session()
    catalog = fetch_catalog(
        session, "https://example.test/v1", pages=5, limit=25, strict_sfw=True, pause_seconds=0
    )
    assert catalog["anime_id"].tolist() == [1, 2]
    assert len(session.calls) == 2
    assert session.calls[0]["params"] == {"page": 1, "limit": 25, "sfw-strict": "true"}


@pytest.mark.parametrize(
    "payload",
    [
        {"liked_anime": []},
        {"liked_anime": ["  "]},
        {"liked_anime": ["Cowboy Bebop"] * 4},
        {"liked_anime": ["Cowboy Bebop"], "user_id": 1},
    ],
)
def test_rejects_invalid_input(payload: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        RecommendRequest.model_validate(payload)


def test_rejects_duplicate_titles_case_insensitively() -> None:
    with pytest.raises(ValidationError, match="duplicate"):
        RecommendRequest.model_validate(
            {"liked_anime": ["Cowboy Bebop", " cowboy bebop "]}
        )


def test_reports_unknown_titles(service: RecommendationService) -> None:
    with pytest.raises(KeyError, match="Not In The Catalog"):
        service.recommend(["Not In The Catalog"])


def test_returns_no_candidates_when_no_search_or_fallback_candidates(
    service: RecommendationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "_search", lambda _: [])
    monkeypatch.setattr(service, "_fallback", lambda _: [])
    recommendations, strategy = service.recommend(["Cowboy Bebop"])
    assert recommendations == []
    assert strategy == "no_candidates"


def test_uses_popularity_fallback_when_vector_search_is_empty(
    service: RecommendationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service, "_search", lambda _: [])
    recommendations, strategy = service.recommend(["Cowboy Bebop"])
    assert strategy == "popularity_fallback"
    assert recommendations[0].title == "Fullmetal Alchemist: Brotherhood"
    assert recommendations[0].reasons == [
        "Kandidat serupa terbatas, jadi dipilih dari rating dan popularitas katalog."
    ]


def test_hybrid_ranking_sorts_descending_and_excludes_liked_title(
    service: RecommendationService, monkeypatch: pytest.MonkeyPatch
) -> None:
    hits = [
        SimpleNamespace(payload={"anime_id": 4}, score=0.1),
        SimpleNamespace(payload={"anime_id": 3}, score=0.95),
        SimpleNamespace(payload={"anime_id": 1}, score=1.0),
    ]
    monkeypatch.setattr(service, "_search", lambda _: hits)
    recommendations, strategy = service.recommend(["Cowboy Bebop"])
    assert strategy == "semantic_hybrid"
    assert [item.title for item in recommendations] == [
        "Fullmetal Alchemist: Brotherhood",
        "Steins;Gate",
    ]
    assert all(item.title != "Cowboy Bebop" for item in recommendations)
    assert recommendations[0].reasons == [
        "Memiliki tag mirip dengan pilihan Anda: Action dan Adventure."
    ]
