import pandas as pd
import numpy as np
import re
from sklearn.feature_extraction.text import TfidfVectorizer
from sentence_transformers import SentenceTransformer

# Load database dinamis
df = pd.read_csv("data/anime_db.csv")
df["synopsis"] = df["synopsis"].fillna("")
df["genres"] = df["genres"].fillna("")

# Gabungkan sinopsis + genre untuk teks konten
df["combined_text"] = df["synopsis"] + " " + df["genres"]

# TF-IDF (opsional, bisa disimpan untuk eksplorasi)
tfidf = TfidfVectorizer(stop_words="english", max_features=5000)
tfidf_matrix = tfidf.fit_transform(df["combined_text"])
np.save("models/tfidf_matrix.npy", tfidf_matrix.toarray())

# Sentence-BERT embeddings
model = SentenceTransformer("all-MiniLM-L6-v2")
embeddings = model.encode(df["combined_text"].tolist(), show_progress_bar=True)
np.save("models/embeddings.npy", embeddings)

# Simpan dataframe yang sudah diproses
df.to_pickle("data/anime_enriched.pkl")
print("Preprocessing selesai. Embeddings shape:", embeddings.shape)