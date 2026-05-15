from fastapi import FastAPI
from pydantic import BaseModel
from typing import List
import numpy as np
import pandas as pd
import pickle
from sentence_transformers import SentenceTransformer
from qdrant_client import QdrantClient

app = FastAPI(title="Anime Recommender API")

# ── Load all resources once at startup ─────────────────────────────────────────
model_sbert = SentenceTransformer("all-MiniLM-L6-v2")
client = QdrantClient(path="qdrant_db")
anime_df = pd.read_pickle("data/anime_enriched.pkl")
embeddings = np.load("models/embeddings.npy")           # shape: (n_items, 384)

with open("models/item_knn.pkl", "rb") as f:
    item_knn = pickle.load(f)
with open("models/anime_ids.pkl", "rb") as f:
    anime_id_list = pickle.load(f)                      # same order as embeddings

# anime_id → row index in embeddings / anime_id_list
anime_id_to_idx: dict[int, int] = {aid: i for i, aid in enumerate(anime_id_list)}

# Optional SVD
try:
    with open("models/svd_model.pkl", "rb") as f:
        svd = pickle.load(f)
    use_svd = True
except Exception:
    use_svd = False
    svd = None

# ── Request schema ──────────────────────────────────────────────────────────────
class RecommendRequest(BaseModel):
    liked_anime: List[str]   # anime titles
    user_id: int = 0         # optional; 0 means anonymous

# ── Helpers ─────────────────────────────────────────────────────────────────────
def get_index_by_title(title: str) -> int | None:
    matches = anime_df[anime_df["title"].str.lower() == title.lower()]
    return int(matches.index[0]) if not matches.empty else None


def collaborative_score(
    target_anime_id: int,
    liked_indices: list[int],   # row indices of the user's liked anime
    user_id: int = 0,
) -> float:
    """
    Hybrid CF score:
      • Item-item similarity  – average cosine similarity between the candidate
        and every anime the user liked, derived from the KNN-fitted embeddings.
      • SVD (optional)        – if a trained SVD model exists and user_id > 0.

    Both components are normalised to [0, 1] before blending.
    """
    item_sim_score = 0.0

    target_idx = anime_id_to_idx.get(target_anime_id)
    if target_idx is not None and liked_indices:
        # item_knn._fit_X is the (n_items, 384) embedding matrix used to fit the
        # model.  We compute cosine similarity manually so we can average across
        # all liked items without extra sklearn calls.
        target_vec = item_knn._fit_X[target_idx]           # shape: (384,)
        liked_vecs = item_knn._fit_X[liked_indices]        # shape: (k, 384)

        # Cosine similarity = dot / (||a|| * ||b||)
        dot = liked_vecs @ target_vec                      # shape: (k,)
        norms = np.linalg.norm(liked_vecs, axis=1) * np.linalg.norm(target_vec)
        norms = np.where(norms == 0, 1e-9, norms)         # avoid div-by-zero
        sims = dot / norms                                 # shape: (k,)
        item_sim_score = float(np.mean(sims))              # already in [-1, 1]
        item_sim_score = (item_sim_score + 1) / 2          # rescale to [0, 1]

    svd_score = 0.0
    if use_svd and user_id > 0:
        try:
            pred = svd.predict(user_id, target_anime_id).est
            svd_score = pred / 10.0                        # normalise to [0, 1]
        except Exception:
            pass

    # Blend: if SVD is available and the user is known, share weight equally;
    # otherwise fall back entirely to item-item similarity.
    if use_svd and user_id > 0:
        return 0.5 * item_sim_score + 0.5 * svd_score
    return item_sim_score


# ── Endpoints ───────────────────────────────────────────────────────────────────
@app.post("/recommend")
async def recommend(req: RecommendRequest):
    # Resolve liked titles → row indices in the embedding matrix
    liked_indices: list[int] = []
    for title in req.liked_anime:
        idx = get_index_by_title(title)
        if idx is not None:
            liked_indices.append(idx)

    if not liked_indices:
        return {"recommendations": []}

    # Content-based query vector: mean of liked embeddings
    query_vec = np.mean(embeddings[liked_indices], axis=0).tolist()

    # Retrieve top-100 candidates from Qdrant (content-based)
    search_result = client.query_points(
        collection_name="anime",
        query=query_vec,
        limit=100,
    ).points

    # Pre-compute the set of liked anime_ids to exclude from results
    liked_ids: set[int] = set(anime_df.loc[liked_indices, "anime_id"].values)

    # Convert liked row-indices to the indices used inside item_knn._fit_X.
    # anime_df.index may differ from anime_id_list order, so map via anime_id.
    liked_knn_indices: list[int] = []
    for idx in liked_indices:
        aid = int(anime_df.loc[idx, "anime_id"])
        knn_idx = anime_id_to_idx.get(aid)
        if knn_idx is not None:
            liked_knn_indices.append(knn_idx)

    # Hybrid reranking
    scored: list[tuple[str, float]] = []
    for hit in search_result:
        anime_id = hit.payload["anime_id"]
        if anime_id in liked_ids:
            continue

        content_sim = hit.score                             # cosine ∈ [0, 1]
        cf = collaborative_score(anime_id, liked_knn_indices, req.user_id)
        hybrid = 0.7 * content_sim + 0.3 * cf
        scored.append((hit.payload["title"], hybrid))

    scored.sort(key=lambda x: x[1], reverse=True)
    final = [{"title": t, "score": round(s, 4)} for t, s in scored[:10]]
    return {"recommendations": final}


@app.get("/")
def root():
    return {"status": "ok", "anime_count": len(anime_df)}