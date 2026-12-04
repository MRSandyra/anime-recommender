import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Anime Recommender", page_icon="🎌")
st.title("Anime Recommender dengan Konteks Budaya")

# Defaults support the tracked demo; deployments can point to their own API/catalog.
API_BASE_URL = os.getenv("ANIME_API_URL", "http://127.0.0.1:8000").rstrip("/")
CATALOG_PATH = os.getenv("ANIME_CATALOG_PATH", "data/demo_anime.csv")

try:
    df = pd.read_csv(CATALOG_PATH)
except (OSError, ValueError) as error:
    st.error(f"Catalog tidak dapat dibaca dari {CATALOG_PATH}: {error}")
    st.stop()
titles = sorted(df["title"].dropna().unique())

selected = st.multiselect(
    "Pilih 3 anime favorit kamu:",
    options=titles,
    max_selections=3
)

if st.button("🎯 Dapatkan Rekomendasi"):
    if not selected:
        st.warning("Pilih minimal satu anime!")
    else:
        with st.spinner("Mencari..."):
            try:
                resp = requests.post(
                    f"{API_BASE_URL}/recommend",
                    json={"liked_anime": selected},
                    timeout=10,
                )
            except requests.RequestException as error:
                st.error(f"Gagal terhubung ke API ({API_BASE_URL}): {error}")
                st.stop()
        if resp.status_code == 200:
            recs = resp.json()["recommendations"]
            st.subheader("🔥 Rekomendasi Untukmu")
            if not recs:
                st.info("Tidak ada kandidat selain pilihanmu.")
            for recommendation in recs:
                st.write(f"🎬 **{recommendation['title']}** (skor: {recommendation['score']})")
        else:
            detail = resp.json().get("detail", resp.text)
            st.error(f"API mengembalikan HTTP {resp.status_code}: {detail}")
