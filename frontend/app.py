import streamlit as st
import requests
import pandas as pd

st.set_page_config(page_title="Anime Recommender", page_icon="🎌")
st.title("Anime Recommender dengan Konteks Budaya")

# Muat daftar judul dari CSV dinamis
df = pd.read_csv("data/anime_db.csv")
titles = sorted(df["title"].dropna().unique())

selected = st.multiselect(
    "Pilih 3 anime favorit kamu:",
    options=titles,
    max_selections=3
)

user_id = st.number_input("User ID (opsional, 0 = anonim):", min_value=0, value=0)

if st.button("🎯 Dapatkan Rekomendasi"):
    if not selected:
        st.warning("Pilih minimal satu anime!")
    else:
        with st.spinner("Mencari..."):
            resp = requests.post(
                "http://127.0.0.1:8000/recommend",
                json={"liked_anime": selected, "user_id": user_id}
            )
        if resp.status_code == 200:
            recs = resp.json()["recommendations"]
            st.subheader("🔥 Rekomendasi Untukmu")
            for r in recs:
                st.write(f"🎬 **{r['title']}** (skor: {r['score']})")
        else:
            st.error("Gagal terhubung ke server.")