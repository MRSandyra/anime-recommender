import pandas as pd
import numpy as np
import pickle
from sklearn.neighbors import NearestNeighbors

# Load embeddings (already computed in preprocess.py)
embeddings = np.load("models/embeddings.npy")   # shape: (n_items, 384)

# Fit KNN on item embeddings
knn = NearestNeighbors(metric="cosine", algorithm="brute", n_neighbors=30)
knn.fit(embeddings)   # each item is a 384-dim vector

with open("models/item_knn.pkl", "wb") as f:
    pickle.dump(knn, f)

# Save anime_id mapping (same order as in anime_db.csv)
df = pd.read_csv("data/anime_db.csv")
anime_ids = df["anime_id"].tolist()
with open("models/anime_ids.pkl", "wb") as f:
    pickle.dump(anime_ids, f)

print("✅ Item-based model saved using embeddings.")