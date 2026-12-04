# Anime Recommender

Portofolio recommender anime kecil dengan API FastAPI, pencarian vektor lokal
Qdrant, dan UI Streamlit. Repositori ini dapat dijalankan dari fresh clone:
catalog demo yang kecil terlacak di Git, sementara indeks dan embedding dibuat
lokal melalui satu perintah.

## Tampilan aplikasi

![Halaman utama Anime Recommender](docs/screenshots/anime-recommender.png)

## Tujuan dan arsitektur

Pengguna mengirim satu sampai tiga judul yang disukai. API memvalidasi dan
menormalkan judul, membuat rata-rata embedding TF-IDF word-bigram, mengambil
kandidat Qdrant, lalu merankingnya dengan 70% skor pencarian vektor dan 30%
kemiripan rata-rata terhadap judul yang disukai. Bila pencarian tidak
mengembalikan kandidat, API secara eksplisit memakai fallback popularitas
(`score` katalog dan `members`).

```text
data/demo_anime.csv ──build_artifacts──> artifacts/anime.csv + embeddings.npy
                                              └──────────────> Qdrant local index
Streamlit ── ANIME_API_URL ──> FastAPI ──> validated local artifacts
```

`src/build_artifacts.py` memakai TF-IDF dengan tokenizer dan versi
`scikit-learn` yang dipin. Dengan source CSV yang sama, embedding, urutan
input, dan checksum yang dihasilkan sama. Berkas Qdrant adalah output runtime
dan sengaja tidak dilacak.

## Data dan lisensi

`data/demo_anime.csv` adalah katalog demo 12 judul untuk menjalankan aplikasi,
bukan dataset pelatihan atau ekspor lengkap. Deskripsi fixture pendek dibuat
khusus untuk demo; judul anime tetap milik pemegang hak dan merek terkait.

Katalog penuh diambil melalui [Tenrai API](https://api.tenrai.org/documentation),
API publik tidak resmi dengan skema kompatibel Jikan v4. Fetcher memakai endpoint
`/v1/anime`, mode strict SFW secara default, retry `429`/`5xx`, dan jeda di bawah
batas publik 4 request/detik. `TENRAI_SERVER_KEY` bersifat opsional untuk limit
lebih tinggi dan hanya dibaca dari environment; nilainya tidak disimpan atau
di-commit. Tenrai menyatakan API-nya beta dan data katalog pihak ketiga tetap
berada pada pemiliknya, jadi penggunaan dataset penuh harus mematuhi [Terms of
Service Tenrai](https://tenrai.org/terms) serta hak/lisensi sumber data.

Untuk katalog Anda sendiri, sediakan CSV berlisensi yang Anda berhak gunakan
dengan kolom `anime_id,title,synopsis,genres,score,members`; jangan commit CSV
besar atau hasil turunannya ke repositori ini.

## Setup dan build artifact

Memerlukan Python 3.11. Buat virtual environment, pasang dependensi terkunci,
dan bangun artifact demo:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python src/build_artifacts.py --demo
```

Untuk membangun katalog lebih besar dari Tenrai, jalankan fetcher lalu builder:

```powershell
$env:TENRAI_SERVER_KEY = "opsional-jangan-commit"
python src/fetch_tenrai.py --pages 10 --output data/tenrai_anime.csv
python src/build_artifacts.py --source data/tenrai_anime.csv
```

Tanpa `TENRAI_SERVER_KEY`, fetcher tetap berjalan dengan limit publik. Gunakan
`--no-strict-sfw` hanya bila katalog dan kebijakan produk memang mengizinkannya.
`TENRAI_API_BASE_URL` dapat mengganti base URL untuk test atau proxy yang sah.

Output berada di `artifacts/`:

- `anime.csv`: salinan katalog yang dipakai API.
- `embeddings.npy`: vektor TF-IDF word-bigram.
- `qdrant_db/`: indeks pencarian lokal.
- `manifest.json`: versi encoder, jumlah baris, dan checksum SHA-256 source,
  katalog, serta embedding.

Untuk input milik Anda sendiri, gunakan `python src/build_artifacts.py --source
path\to\catalog.csv --output path\to\artifacts`. Arahkan API ke output lain
dengan `ANIME_ARTIFACT_DIR`. Folder artifact, model, cache, `.env`, dan database
lokal diabaikan Git; tidak ada artefak biner yang perlu diambil dari mesin
developer.

### Qdrant eksternal (opsional)

Untuk menjalankan API pada lebih dari satu instance, gunakan Qdrant server
bersama. Konfigurasi Compose yang dipin tersedia di repository:

```powershell
docker compose up -d qdrant
python src/build_artifacts.py --demo --qdrant-url http://127.0.0.1:6333 --replace
$env:ANIME_QDRANT_URL = "http://127.0.0.1:6333"
python -m uvicorn app.main:create_app --factory
```

Builder menolak menimpa koleksi remote kecuali `--replace` disebutkan. Untuk
Qdrant yang membutuhkan autentikasi, masukkan `QDRANT_API_KEY` melalui secret
deployment atau environment lokal; jangan commit nilainya. Koleksi dapat
diganti dengan `ANIME_QDRANT_COLLECTION`.

## Menjalankan API dan frontend

Bangun artifact dahulu. Startup API memvalidasi katalog, embedding, checksum,
dan koleksi Qdrant. Jika ada yang hilang/rusak, startup gagal dengan nama
artefak dan perintah `python src/build_artifacts.py --demo` untuk memperbaikinya.

```powershell
python -m uvicorn app.main:create_app --factory --reload
```

Di terminal lain:

```powershell
$env:ANIME_API_URL = "http://127.0.0.1:8000"
$env:ANIME_CATALOG_PATH = "data/demo_anime.csv"
python -m streamlit run frontend/app.py
```

`ANIME_API_URL` mengganti alamat API tanpa mengubah kode. Untuk katalog custom,
set `ANIME_CATALOG_PATH` ke CSV yang sama dengan input build Anda.

## Test dan CI

```powershell
ruff check app src frontend tests
pytest -q
python src/build_artifacts.py --demo
```

Test mencakup validasi input, judul duplikat, judul tidak dikenal, hasil kosong,
fallback popularitas, urutan ranking, determinisme artifact, dan startup smoke.
GitHub Actions menjalankan lint, unit test, build demo, lalu HTTP startup smoke
pada Python 3.11.

## Ruang lingkup

- Demo adalah recommender berbasis konten dan tidak menyimpan akun atau histori
  rating.
- Katalog demo kecil agar dapat direproduksi dari clean clone. Gunakan CSV
  berlisensi milik Anda untuk mengukur kualitas terhadap katalog skala penuh.
