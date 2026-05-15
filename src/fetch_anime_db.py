import requests
import time
import pandas as pd
from tqdm import tqdm

def fetch_page(page: int, retries=3):
    url = f"https://api.jikan.moe/v4/anime?page={page}&limit=25"
    for attempt in range(retries):
        resp = requests.get(url)
        if resp.status_code == 200:
            return resp.json()
        elif resp.status_code == 429:
            wait = 2 ** attempt
            print(f"Rate limit, menunggu {wait} detik...")
            time.sleep(wait)
        else:
            return None
    return None

def fetch_all_anime():
    all_anime = []
    page = 1
    max_consecutive_empty = 3  # jika 3 halaman berturut-turut kosong, berhenti
    empty_count = 0

    while True:
        data = fetch_page(page)
        if not data or not data.get("data"):
            empty_count += 1
            if empty_count >= max_consecutive_empty:
                print("Tidak ada data lebih lanjut, berhenti.")
                break
            page += 1
            continue

        empty_count = 0
        for entry in data["data"]:
            all_anime.append({
                "anime_id": entry["mal_id"],
                "title": entry["title"],
                "synopsis": entry.get("synopsis", ""),
                "genres": ", ".join([g["name"] for g in entry.get("genres", [])]),
                "score": entry.get("score", 0) or 0,
                "members": entry.get("members", 0) or 0,
                "popularity": entry.get("popularity", 0) or 0,
                "type": entry.get("type", ""),
                "episodes": entry.get("episodes", 0) or 0,
                "aired_from": entry.get("aired", {}).get("from", ""),
                "image_url": entry["images"]["jpg"]["image_url"] if entry.get("images") else ""
            })

        page += 1
        if page % 50 == 0:
            print(f"{len(all_anime)} anime terkumpul (sampai halaman {page-1})")
        time.sleep(0.34)  # ≈ 3 request/detik, aman untuk rate limit

    df = pd.DataFrame(all_anime)
    df.to_csv("data/anime_db.csv", index=False)
    print(f"✅ Selesai! Total anime: {len(df)}")
    return df

if __name__ == "__main__":
    fetch_all_anime()