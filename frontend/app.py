"""Streamlit interface for the Anime Recommender."""

from __future__ import annotations

import os

import pandas as pd
import requests
import streamlit as st

st.set_page_config(page_title="Anime Recommender", layout="wide", initial_sidebar_state="collapsed")

st.markdown(
    """
    <style>
      :root { color-scheme: dark; }
      .stApp { background: #10141f; color: #f4f2ed; }
      .block-container { max-width: 1120px; padding-top: 4.2rem; padding-bottom: 5rem; }
      h1, h2, h3 { color: #fffaf2; letter-spacing: -0.025em; }
      h1 { font-size: clamp(2.35rem, 7vw, 4.8rem); line-height: 0.96; }
      p, .stCaption { color: #c9c7c1; }
      .intro { max-width: 66ch; font-size: 1.08rem; line-height: 1.65; }
      .catalog-note {
        color: #f6b26b; font-size: 0.86rem; letter-spacing: 0.04em;
        text-transform: uppercase; margin: 2.75rem 0 0.65rem;
      }
      div[data-testid="stForm"] {
        background: #1a2130; border: 1px solid #334158; border-radius: 18px;
        padding: 1.25rem 1.35rem 0.85rem; box-shadow: 0 16px 34px rgba(0, 0, 0, 0.22);
      }
      div[data-testid="stButton"] > button {
        background: #f6b26b; color: #172033; border: 0; border-radius: 10px;
        font-weight: 700; padding: 0.62rem 1.1rem;
        transition: transform 160ms ease-out, background 160ms ease-out;
      }
      div[data-testid="stButton"] > button:hover {
        background: #ffd1a0; transform: translateY(-1px);
      }
      div[data-testid="stButton"] > button:focus-visible {
        outline: 3px solid #72c7c0; outline-offset: 3px;
      }
      div[data-testid="stImage"] img { border-radius: 12px; object-fit: cover; }
      div[data-testid="stVerticalBlockBorderWrapper"] {
        background: #171e2c; border-color: #334158; border-radius: 16px;
      }
      .poster-empty {
        min-height: 155px; display: flex; align-items: end; padding: 0.75rem;
        background: #28344a; border-radius: 12px; color: #d3d6dc; font-size: 0.8rem;
      }
      ::selection { background: #f6b26b; color: #172033; }
    </style>
    """,
    unsafe_allow_html=True,
)

API_BASE_URL = os.getenv("ANIME_API_URL", "http://127.0.0.1:8000").rstrip("/")
CATALOG_PATH = os.getenv("ANIME_CATALOG_PATH", "data/demo_anime.csv")


@st.cache_data(show_spinner=False)
def load_catalog(path: str) -> pd.DataFrame:
    return pd.read_csv(path)


def image_url(row: pd.Series) -> str:
    value = row.get("image_url", "")
    return str(value) if pd.notna(value) else ""


try:
    catalog = load_catalog(CATALOG_PATH)
except (OSError, ValueError) as error:
    st.error(f"Katalog tidak dapat dibaca dari {CATALOG_PATH}: {error}")
    st.stop()

titles = sorted(catalog["title"].dropna().astype(str).unique())
st.title("Temukan anime berikutnya")
st.markdown(
    "<p class='intro'>Pilih hingga tiga judul yang Anda sukai. Sistem mencari kemiripan dari "
    "sinopsis, genre, tema, dan metadata katalog untuk menemukan tontonan selanjutnya.</p>",
    unsafe_allow_html=True,
)
st.markdown(
    f"<p class='catalog-note'>{len(titles):,} judul tersedia di katalog aktif</p>",
    unsafe_allow_html=True,
)

with st.form("recommendation-form"):
    selected = st.multiselect(
        "Anime yang Anda sukai",
        options=titles,
        max_selections=3,
        placeholder="Cari judul anime…",
        help="Pilih satu sampai tiga judul untuk membentuk rekomendasi.",
    )
    submitted = st.form_submit_button("Temukan rekomendasi")

if selected:
    previews = catalog[catalog["title"].isin(selected)].drop_duplicates(subset="title")
    preview_columns = st.columns(min(3, len(previews)))
    for column, (_, anime) in zip(preview_columns, previews.iterrows(), strict=False):
        with column:
            poster_url = image_url(anime)
            if poster_url:
                st.image(poster_url, use_container_width=True)
            else:
                st.markdown(
                    "<div class='poster-empty'>Poster belum tersedia</div>", unsafe_allow_html=True
                )
            st.caption(str(anime["title"]))

if submitted:
    if not selected:
        st.warning("Pilih setidaknya satu anime untuk memulai rekomendasi.")
    else:
        with st.spinner("Menyusun rekomendasi dari katalog…"):
            try:
                response = requests.post(
                    f"{API_BASE_URL}/recommend",
                    json={"liked_anime": selected},
                    timeout=15,
                )
                response.raise_for_status()
                st.session_state["recommendations"] = response.json()
                st.session_state.pop("recommendation_error", None)
            except (requests.RequestException, ValueError) as error:
                st.session_state.pop("recommendations", None)
                st.session_state["recommendation_error"] = (
                    f"Rekomendasi tidak dapat dimuat dari API ({API_BASE_URL}): {error}"
                )

if error_message := st.session_state.get("recommendation_error"):
    st.error(error_message)

if result := st.session_state.get("recommendations"):
    recommendations = result.get("recommendations", [])
    st.subheader("Rekomendasi untuk Anda")
    if not recommendations:
        st.info("Belum ada kandidat lain di katalog selain pilihan Anda.")
    else:
        st.caption("Dibandingkan dari cerita, genre, tema, dan metadata anime.")
        columns = st.columns(2)
        for index, recommendation in enumerate(recommendations):
            with columns[index % 2]:
                with st.container(border=True):
                    poster, details = st.columns([1, 2])
                    with poster:
                        poster_url = str(recommendation.get("image_url") or "")
                        if poster_url:
                            st.image(poster_url, use_container_width=True)
                        else:
                            st.markdown(
                                "<div class='poster-empty'>Poster belum tersedia</div>",
                                unsafe_allow_html=True,
                            )
                    with details:
                        st.markdown(f"### {recommendation['title']}")
                        reasons = recommendation.get("reasons", [])
                        if reasons:
                            st.markdown("**Mengapa direkomendasikan**")
                            for reason in reasons:
                                st.caption(reason)
