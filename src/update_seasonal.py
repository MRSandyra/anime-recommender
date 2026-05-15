import requests, pandas as pd, time

def fetch_season_now():
    resp = requests.get("https://api.jikan.moe/v4/seasons/now")
    data = resp.json().get("data", [])
    rows = []
    for item in data:
        rows.append({
            "anime_id": item["mal_id"],
            "title": item["title"],
            "synopsis": item.get("synopsis", ""),
            "genres": ", ".join([g["name"] for g in item.get("genres", [])]),
            "score": item.get("score", 0) or 0,
            "members": item.get("members", 0) or 0,
            "popularity": item.get("popularity", 0) or 0,
            "type": item.get("type", ""),
            "episodes": item.get("episodes", 0) or 0,
            "aired_from": item.get("aired", {}).get("from", ""),
            "image_url": item["images"]["jpg"]["image_url"] if item.get("images") else ""
        })
    return pd.DataFrame(rows)

db = pd.read_csv("data/anime_db.csv")
new = fetch_season_now()
merged = pd.concat([db, new]).drop_duplicates(subset="anime_id", keep="last")
merged.to_csv("data/anime_db.csv", index=False)
print(f"Updated with {len(new)} seasonal anime.")