from qdrant_client import QdrantClient
from qdrant_client.models import Distance, VectorParams, PointStruct
import pandas as pd
import numpy as np

anime = pd.read_pickle("data/anime_enriched.pkl")
embeddings = np.load("models/embeddings.npy")

client = QdrantClient(path="qdrant_db")  # penyimpanan lokal di folder qdrant_db

# Buat ulang collection (hapus jika sudah ada)
client.recreate_collection(
    collection_name="anime",
    vectors_config=VectorParams(size=embeddings.shape[1], distance=Distance.COSINE),
)

points = []
for idx, row in anime.iterrows():
    points.append(PointStruct(
        id=idx,
        vector=embeddings[idx].tolist(),
        payload={
            "anime_id": int(row["anime_id"]),
            "title": row["title"],
            "genres": row["genres"],
            "score": float(row["score"]),
            "members": int(row["members"])
        }
    ))

client.upsert(collection_name="anime", points=points)
print(f"{len(points)} anime terindeks di Qdrant.")