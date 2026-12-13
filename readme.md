# Sistem Deteksi Penyakit Daun Kentang — Subak & Kelompok Tani Bali (PDTT Kasus 5)

Solusi *end-to-end* pengolahan data tidak terstruktur (citra daun kentang) dengan arsitektur:

`Input Citra → Preprocessing & Segmentasi HSV → Ekstraksi Fitur Warna & Tekstur (GLCM) → Model CNN MobileNetV2 & SVM → MongoDB (2 Koleksi + Aggregation Pipeline) → FastAPI (3 Endpoint + Middleware) → Streamlit Web & Dashboard`

## Struktur File Proyek

```text
agri-potato-kelompok8-pdtt/
├── .env.example                # Template variabel lingkungan (MONGO_URI, ALLOWED_ORIGINS, API_BASE_URL)
├── .gitignore                  # Mengabaikan venv, log, .env, dan artefak biner hasil ekspor Colab
├── .streamlit/
│   └── config.toml             # Konfigurasi tema minimalis antarmuka Agri Potato
├── PDTT_Kasus5_Kentang.ipynb   # Notebook Colab (Cell 1–7, Cell 4B Tuning SVM, Cell 6B Error Analysis)
├── database.py                 # Koneksi MongoDB, 2 koleksi, seeder 60 data historis Subak Bali, & aggregation pipeline
├── api.py                      # REST API FastAPI (RotatingFileHandler, CORS, validasi tanggal/MIME, 4 endpoint)
├── app.py                      # Antarmuka web & dashboard Streamlit Agri Potato (terhubung ke api.py via requests)
├── tests/
│   └── test_api.py             # Suite pengujian otomatis pytest untuk REST API, fitur 113-D, & segmentasi HSV
├── requirements.txt            # Daftar dependensi Python
├── readme.md                   # Panduan instalasi & Rencana Pemeliharaan Sistem (Bab 7)
│
├── # Artefak hasil ekspor Cell 7 Colab (diabaikan oleh .gitignore, unduh & letakkan lokal saat menjalankan API):
├── model_cnn_kentang.keras
├── model_svm_kentang.pkl
├── scaler_svm.pkl
└── class_names.json
```

## Sumber & Lisensi Dataset

- **Dataset:** PlantVillage Dataset — Subset Daun Kentang (`emmarex/plantdisease` via Kaggle)
- **Kelas:** `Potato___Early_blight`, `Potato___Late_blight`, `Potato___Healthy` (> 2.100 citra)
- **Lisensi:** CC0: Public Domain

## Panduan Instalasi & Menjalankan Sistem

### 1. Latih & Unduh Artefak Model di Google Colab
1. Buka `PDTT_Kasus5_Kentang.ipynb` di Google Colab (aktifkan GPU T4 via *Runtime → Change runtime type*).
2. Jalankan seluruh sel secara berurutan dari **Cell 1 hingga Cell 7**.
3. Setelah **Cell 7** selesai, letakkan 4 file hasil unduhan (`model_cnn_kentang.keras`, `model_svm_kentang.pkl`, `scaler_svm.pkl`, `class_names.json`) ke dalam folder proyek yang sama dengan `api.py`.

### 2. Siapkan Virtual Environment & Instal Dependensi
```bash
python -m venv venv

# Aktifkan virtual environment (Windows)
venv\Scripts\activate

# Aktifkan virtual environment (macOS / Linux)
source venv/bin/activate

# Instal seluruh library
pip install -r requirements.txt
```

### 3. Jalankan Layanan MongoDB
Pilih salah satu opsi berikut:

- **Opsi A — MongoDB Lokal (Ubuntu/Linux):**
  ```bash
  sudo systemctl start mongod
  sudo systemctl status mongod
  ```
- **Opsi B — MongoDB Lokal (macOS via Homebrew):**
  ```bash
  brew services start mongodb-community
  ```
- **Opsi C — MongoDB via Docker:**
  ```bash
  docker run -d --name mongodb-pdtt -p 27017:27017 mongo:7
  ```
- **Opsi D — MongoDB Atlas (Cloud):**
  ```bash
  # Linux / macOS
  export MONGO_URI="mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority"

  # Windows PowerShell
  $env:MONGO_URI="mongodb+srv://<username>:<password>@<cluster>.mongodb.net/?retryWrites=true&w=majority"
  ```

*(Opsional)* Uji koneksi dan seeder 60 data historis awal:
```bash
python database.py
```

### 4. Jalankan Backend REST API (Terminal 1)
```bash
uvicorn api:app --reload --host 0.0.0.0 --port 8000
```
Dokumentasi interaktif Swagger UI tersedia di `http://127.0.0.1:8000/docs`.

### 5. Jalankan Frontend Streamlit (Terminal 2)
```bash
streamlit run app.py
```
Aplikasi web & dashboard terbuka di `http://localhost:8501`.

### 6. Jalankan Pengujian Otomatis (`pytest`)
```bash
pytest -v tests/
```

---

## Rencana Pemeliharaan Sistem (Untuk Bab 7 Laporan Akhir)

### 1. Strategi Penanganan *Model Drift* & *Data Drift*
- **Pengumpulan Data Lapangan (*Human-in-the-Loop*):** Citra PlantVillage diambil pada latar belakang seragam laboratorium, sedangkan foto lapangan petani Subak di Bali (Bedugul, Kintamani, Baturiti, Pelaga, Pancasari) memiliki variasi pencahayaan kabut, latar belakang tanah, dan embun air. Penyuluh Pertanian Lapangan (PPL) memverifikasi sampel dengan `skor_keyakinan < 80%` untuk dimasukkan ke dataset pelatihan baru.
- **Retraining Berkala:** Jadwalkan pelatihan ulang (*fine-tuning* 20–30 layer teratas MobileNetV2 dan pelatihan ulang SVM) setiap **1 musim tanam (3–4 bulan)** atau otomatis ketika rata-rata *confidence score* bulanan turun di bawah ambang batas `85%`.
- **Versioning Artefak Model:** Simpan model dengan penomoran versi (`model_cnn_kentang_v1.1.keras`, `model_svm_kentang_v1.1.pkl`) dan lakukan pengujian regresi akurasi pada *golden test set* sebelum mengganti model produksi.

### 2. Jadwal *Backup* & Pemulihan Basis Data MongoDB
- **Backup Harian Otomatis (`mongodump`):** Jalankan *cron job* setiap pukul `02.00 WITA` untuk mencadangkan database `pdtt_kentang_db` dalam format terkompresi:
  ```bash
  0 2 * * * mongodump --uri="mongodb://localhost:27017/pdtt_kentang_db" --archive="/backup/mongo/pdtt_$(date +\%Y\%m\%d).gz" --gzip
  ```
- **Kebijakan Retensi & Offsite Storage:** Simpan arsip harian selama 14 hari, arsip mingguan selama 3 bulan, dan sinkronkan ke penyimpanan cloud terenkripsi (Google Cloud Storage / AWS S3).
- **Uji Pemulihan (*Restore Drill*):** Lakukan simulasi pemulihan sebulan sekali pada lingkungan *staging* menggunakan `mongorestore --gzip --archive=<file>.gz` untuk memastikan integritas indeks dan relasi `input_id`.

### 3. Keamanan REST API (`api.py`)
- **Validasi Input Ketat:** Sudah diterapkan validasi MIME-type (`image/jpeg`, `image/png`), verifikasi decode OpenCV (*anti-corrupt/anti-spoofing*), dan batas ukuran file maksimal `5 MB` (HTTP 400).
- **Autentikasi API Key Header:** Pada tahap produksi, tambahkan middleware pemeriksaan header `X-API-Key` yang disimpan pada environment variable (`.env`) agar hanya klien resmi Streamlit/aplikasi mobile PPL yang dapat mengakses `/api/predict`.
- **Rate Limiting & Enkripsi Transport:** Terapkan pembatasan trafik menggunakan `slowapi` (misalnya `30 request/menit` per IP untuk `/api/predict`) untuk mencegah penyalahgunaan komputasi GPU/CPU, serta jalankan di balik reverse proxy Nginx dengan sertifikat HTTPS/TLS dan pembatasan `allow_origins` CORS khusus domain frontend.

### 4. Pemantauan Log API & Kesehatan Sistem
- **Audit Log Terpusat (`api_server.log`):** Middleware FastAPI mencatat setiap permintaan (`method`, `endpoint`, `status_code`, `durasi_proses_ms`). Konfigurasikan `RotatingFileHandler` atau `logrotate` (rotasi per 10 MB, simpan 7 arsip) agar disk server tidak penuh.
- **Metrik Pemantauan & Peringatan (*Alerting*):** Pantau lonjakan HTTP `4xx`/`5xx`, latensi inferensi (`durasi_proses_ms > 2000 ms`), ketersediaan koneksi MongoDB melalui endpoint `GET /`, serta penggunaan RAM/CPU server secara berkala.
