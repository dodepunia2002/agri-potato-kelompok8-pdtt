"""
api.py: REST API FastAPI untuk Deteksi Penyakit Daun Kentang (Kasus 5)
Arsitektur: Upload Citra -> Validasi -> Segmentasi HSV -> Inferensi CNN/SVM -> MongoDB -> JSON
"""

from __future__ import annotations

import base64
import json
import logging
from logging.handlers import RotatingFileHandler
import os
import time
from contextlib import asynccontextmanager
from datetime import date
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import joblib
import numpy as np
from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from skimage.feature import graycomatrix, graycoprops

from database import (
    PENYAKIT_INFO,
    get_dashboard_aggregation,
    get_records,
    init_db,
    save_prediction_record,
)

# ==============================================================================
# KONFIGURASI LOGGING (Console + File api_server.log)
# ==============================================================================
LOG_FILE = os.getenv("API_LOG_FILE", "api_server.log")

logger = logging.getLogger("pdtt_kentang_api")
logger.setLevel(logging.INFO)
logger.propagate = False

if not logger.handlers:
    formatter = logging.Formatter(
        "%(asctime)s | %(levelname)s | %(message)s", datefmt="%Y-%m-%d %H:%M:%S"
    )
    file_handler = RotatingFileHandler(
        LOG_FILE,
        maxBytes=10 * 1024 * 1024,
        backupCount=7,
        encoding="utf-8",
    )
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)

# ==============================================================================
# KONFIGURASI ARTEFAK MODEL & VALIDASI FILE
# ==============================================================================
MODEL_DIR = Path(os.getenv("MODEL_DIR", "."))
CNN_MODEL_PATH = MODEL_DIR / "model_cnn_kentang.keras"
SVM_MODEL_PATH = MODEL_DIR / "model_svm_kentang.pkl"
SCALER_PATH = MODEL_DIR / "scaler_svm.pkl"
CLASS_NAMES_PATH = MODEL_DIR / "class_names.json"

ALLOWED_MIME_TYPES = {"image/jpeg", "image/png"}
MAX_FILE_SIZE_BYTES = 5 * 1024 * 1024  # 5 MB

DEFAULT_CLASS_NAMES = [
    "Potato___Early_blight",
    "Potato___Healthy",
    "Potato___Late_blight",
]

# Registry model global (dimuat saat startup)
MODEL_STATE: Dict[str, Any] = {
    "cnn_model": None,
    "svm_model": None,
    "scaler_svm": None,
    "class_names": DEFAULT_CLASS_NAMES,
    "db_ready": False,
}


# ==============================================================================
# FUNGSI SEGMENTASI & EKSTRAKSI FITUR (100% IDENTIK DENGAN GOOGLE COLAB)
# ==============================================================================
def segment_infected_area(
    image_bgr: np.ndarray,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """
    Memisahkan daun kentang dari background menggunakan HSV thresholding +
    operasi morfologi, menyoroti area bercak penyakit dengan overlay merah,
    dan menghitung persentase luas area terinfeksi.
    """
    hsv = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2HSV)

    # Masking seluruh area daun (hijau + kuning/cokelat bercak, mengecualikan background netral)
    lower_leaf = np.array([10, 25, 25], dtype=np.uint8)
    upper_leaf = np.array([95, 255, 255], dtype=np.uint8)
    leaf_mask = cv2.inRange(hsv, lower_leaf, upper_leaf)

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_CLOSE, kernel, iterations=2)
    leaf_mask = cv2.morphologyEx(leaf_mask, cv2.MORPH_OPEN, kernel, iterations=1)

    # Masking area terinfeksi (bercak kuning, cokelat, nekrotik gelap pada daun)
    lower_infected_1 = np.array([10, 35, 20], dtype=np.uint8)
    upper_infected_1 = np.array([32, 255, 225], dtype=np.uint8)
    infected_mask = cv2.inRange(hsv, lower_infected_1, upper_infected_1)
    infected_mask = cv2.bitwise_and(infected_mask, leaf_mask)

    kernel_small = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    infected_mask = cv2.morphologyEx(
        infected_mask, cv2.MORPH_OPEN, kernel_small, iterations=1
    )
    infected_mask = cv2.morphologyEx(
        infected_mask, cv2.MORPH_CLOSE, kernel_small, iterations=1
    )

    leaf_pixels = int(np.count_nonzero(leaf_mask))
    infected_pixels = int(np.count_nonzero(infected_mask))
    infected_pct = (
        round((infected_pixels / leaf_pixels) * 100.0, 2) if leaf_pixels > 0 else 0.0
    )

    # Buat overlay merah transparan pada area terinfeksi
    overlay = image_bgr.copy()
    red_layer = np.zeros_like(image_bgr, dtype=np.uint8)
    red_layer[:, :] = (0, 0, 255)  # BGR Merah

    mask_bool = infected_mask > 0
    if np.any(mask_bool):
        blended = cv2.addWeighted(image_bgr, 0.45, red_layer, 0.55, 0)
        overlay[mask_bool] = blended[mask_bool]
        contours, _ = cv2.findContours(
            infected_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
        )
        cv2.drawContours(overlay, contours, -1, (0, 0, 220), 1)

    return overlay, leaf_mask, infected_mask, infected_pct


def extract_features(image_bgr: np.ndarray) -> np.ndarray:
    """
    Mengekstrak vektor fitur 113-dimensi (100% identik dengan Cell 4 Colab):
    - Resize 128x128
    - Fitur Warna (108 fitur): Mean (3), Std (3), Histogram 16-bin ternormalisasi (48)
      pada masing-masing ruang warna RGB dan HSV.
    - Fitur Tekstur GLCM (5 fitur): contrast, dissimilarity, homogeneity, energy, correlation.
    """
    img_resized = cv2.resize(image_bgr, (128, 128), interpolation=cv2.INTER_AREA)
    img_rgb = cv2.cvtColor(img_resized, cv2.COLOR_BGR2RGB)
    img_hsv = cv2.cvtColor(img_resized, cv2.COLOR_BGR2HSV)

    features: List[float] = []

    # 1. Fitur Warna RGB: Mean, Std, Histogram 16 bins ternormalisasi
    for ch in range(3):
        channel_data = img_rgb[:, :, ch]
        features.append(float(np.mean(channel_data)))
        features.append(float(np.std(channel_data)))
        hist = cv2.calcHist([img_rgb], [ch], None, [16], [0, 256]).flatten()
        hist_sum = float(np.sum(hist))
        hist_norm = hist / hist_sum if hist_sum > 0 else hist
        features.extend(hist_norm.astype(float).tolist())

    # 2. Fitur Warna HSV: Mean, Std, Histogram 16 bins ternormalisasi
    hsv_ranges = [[0, 180], [0, 256], [0, 256]]
    for ch in range(3):
        channel_data = img_hsv[:, :, ch]
        features.append(float(np.mean(channel_data)))
        features.append(float(np.std(channel_data)))
        hist = cv2.calcHist([img_hsv], [ch], None, [16], hsv_ranges[ch]).flatten()
        hist_sum = float(np.sum(hist))
        hist_norm = hist / hist_sum if hist_sum > 0 else hist
        features.extend(hist_norm.astype(float).tolist())

    # 3. Fitur Tekstur GLCM (kuantisasi 32 level untuk efisiensi & stabilitas)
    gray = cv2.cvtColor(img_resized, cv2.COLOR_BGR2GRAY)
    gray_q = (gray // 8).astype(np.uint8)
    glcm = graycomatrix(
        gray_q,
        distances=[1, 2],
        angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
        levels=32,
        symmetric=True,
        normed=True,
    )
    for prop in ["contrast", "dissimilarity", "homogeneity", "energy", "correlation"]:
        val = float(np.mean(graycoprops(glcm, prop)))
        features.append(val)

    return np.array(features, dtype=np.float32)


def _encode_image_to_base64(image_bgr: np.ndarray) -> str:
    """Mengonversi array OpenCV BGR menjadi string Base64 PNG."""
    ok, buffer = cv2.imencode(".png", image_bgr)
    if not ok:
        raise RuntimeError("Gagal mengonversi citra segmentasi ke PNG.")
    return base64.b64encode(buffer.tobytes()).decode("utf-8")


# ==============================================================================
# LIFESPAN STARTUP (MUAT MODEL CNN, SVM, SCALER & INISIALISASI MONGODB)
# ==============================================================================
@asynccontextmanager
async def lifespan(app: FastAPI):
    # 1. Muat class_names.json
    if CLASS_NAMES_PATH.exists():
        with open(CLASS_NAMES_PATH, "r", encoding="utf-8") as f:
            MODEL_STATE["class_names"] = json.load(f)
        logger.info("Berhasil memuat class_names: %s", MODEL_STATE["class_names"])
    else:
        logger.warning(
            "File %s tidak ditemukan. Menggunakan default: %s",
            CLASS_NAMES_PATH,
            DEFAULT_CLASS_NAMES,
        )

    # 2. Muat model CNN MobileNetV2
    if CNN_MODEL_PATH.exists():
        try:
            import tensorflow as tf

            MODEL_STATE["cnn_model"] = tf.keras.models.load_model(str(CNN_MODEL_PATH))
            logger.info("Model CNN berhasil dimuat dari %s", CNN_MODEL_PATH)
        except Exception as exc:
            logger.error("Gagal memuat model CNN: %s", exc)
    else:
        logger.warning("File model CNN tidak ditemukan di %s", CNN_MODEL_PATH)

    # 3. Muat model SVM & StandardScaler
    if SVM_MODEL_PATH.exists() and SCALER_PATH.exists():
        try:
            MODEL_STATE["svm_model"] = joblib.load(str(SVM_MODEL_PATH))
            MODEL_STATE["scaler_svm"] = joblib.load(str(SCALER_PATH))
            logger.info("Model SVM & Scaler berhasil dimuat.")
        except Exception as exc:
            logger.error("Gagal memuat model SVM/Scaler: %s", exc)
    else:
        logger.warning(
            "File model SVM (%s) atau Scaler (%s) tidak ditemukan.",
            SVM_MODEL_PATH,
            SCALER_PATH,
        )

    # 4. Inisialisasi MongoDB + Auto Seeder
    try:
        db_info = init_db(auto_seed=True)
        MODEL_STATE["db_ready"] = True
        logger.info("MongoDB siap: %s", db_info)
    except Exception as exc:
        MODEL_STATE["db_ready"] = False
        logger.error("Koneksi MongoDB gagal saat startup: %s", exc)

    yield
    logger.info("FastAPI server dimatikan.")


app = FastAPI(
    title="API Deteksi Penyakit Daun Kentang Subak Bali (PDTT Kasus 5)",
    description=(
        "REST API end-to-end berbasis FastAPI untuk segmentasi area infeksi HSV, "
        "klasifikasi CNN MobileNetV2 & SVM (Warna + Tekstur GLCM), serta penyimpanan "
        "dan agregasi analitik pada MongoDB."
    ),
    version="1.0.0",
    lifespan=lifespan,
)

RAW_ALLOWED_ORIGINS = os.getenv("ALLOWED_ORIGINS", "*").strip()
ALLOWED_ORIGINS: List[str] = (
    ["*"]
    if RAW_ALLOWED_ORIGINS == "*" or not RAW_ALLOWED_ORIGINS
    else [origin.strip() for origin in RAW_ALLOWED_ORIGINS.split(",") if origin.strip()]
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=ALLOWED_ORIGINS != ["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ==============================================================================
# MIDDLEWARE LOGGING HTTP (Catat method, endpoint, status_code, durasi_proses_ms)
# ==============================================================================
@app.middleware("http")
async def request_logging_middleware(request: Request, call_next):
    start_time = time.perf_counter()
    response = await call_next(request)
    duration_ms = round((time.perf_counter() - start_time) * 1000.0, 2)

    logger.info(
        "method=%s | endpoint=%s | status_code=%d | durasi_proses_ms=%.2f",
        request.method,
        request.url.path,
        response.status_code,
        duration_ms,
    )
    response.headers["X-Process-Time-Ms"] = str(duration_ms)
    return response


# ==============================================================================
# ENDPOINT HEALTH CHECK
# ==============================================================================
@app.get("/", tags=["Health"])
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "service": "PDTT Kasus 5 - Deteksi Penyakit Daun Kentang Bali",
        "cnn_loaded": MODEL_STATE["cnn_model"] is not None,
        "svm_loaded": MODEL_STATE["svm_model"] is not None
        and MODEL_STATE["scaler_svm"] is not None,
        "mongodb_ready": MODEL_STATE["db_ready"],
        "class_names": MODEL_STATE["class_names"],
    }


# ==============================================================================
# ENDPOINT 1: POST /api/predict
# ==============================================================================
@app.post("/api/predict", tags=["Prediksi"])
async def predict_disease(
    file: UploadFile = File(..., description="File citra daun kentang (JPG/PNG, maks 5 MB)"),
    wilayah_subak: str = Form(..., description="Nama wilayah subak atau kelompok tani"),
    tanggal: str = Form(
        default_factory=lambda: date.today().isoformat(),
        description="Tanggal pemeriksaan (YYYY-MM-DD)",
    ),
    model_type: str = Form("cnn", description="Pilihan model: 'cnn' atau 'svm'"),
) -> Dict[str, Any]:
    # 1. Validasi MIME Type
    if file.content_type not in ALLOWED_MIME_TYPES:
        raise HTTPException(
            status_code=400,
            detail=(
                f"Format file tidak didukung ('{file.content_type}'). "
                "Hanya menerima file gambar bertipe image/jpeg atau image/png."
            ),
        )

    # 2. Baca bytes & validasi ukuran maksimal 5 MB
    file_bytes = await file.read()
    file_size_bytes = len(file_bytes)
    if file_size_bytes == 0:
        raise HTTPException(status_code=400, detail="File gambar kosong (0 byte).")
    if file_size_bytes > MAX_FILE_SIZE_BYTES:
        size_mb = round(file_size_bytes / (1024 * 1024), 2)
        raise HTTPException(
            status_code=400,
            detail=(
                f"Ukuran file terlalu besar ({size_mb} MB). "
                "Batas maksimal ukuran file yang diperbolehkan adalah 5 MB."
            ),
        )

    # 3. Validasi & decode gambar menggunakan OpenCV
    np_arr = np.frombuffer(file_bytes, np.uint8)
    image_bgr = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
    if image_bgr is None:
        raise HTTPException(
            status_code=400,
            detail="File tidak dapat dibaca sebagai citra JPEG/PNG yang valid (corrupt atau bukan gambar).",
        )

    # 4. Validasi model_type, wilayah_subak, dan format tanggal (YYYY-MM-DD)
    model_choice = model_type.strip().lower()
    if model_choice not in {"cnn", "svm"}:
        raise HTTPException(
            status_code=400,
            detail="Parameter model_type harus bernilai 'cnn' atau 'svm'.",
        )

    wilayah_clean = wilayah_subak.strip()
    if not wilayah_clean:
        raise HTTPException(
            status_code=400,
            detail="Parameter wilayah_subak tidak boleh kosong.",
        )

    tanggal_clean = tanggal.strip()
    try:
        date.fromisoformat(tanggal_clean)
    except ValueError:
        raise HTTPException(
            status_code=400,
            detail="Format tanggal tidak valid. Gunakan format ISO YYYY-MM-DD (contoh: 2026-12-13).",
        )

    height, width = image_bgr.shape[:2]
    resolusi_asli = f"{width}x{height}"
    ukuran_kb = round(file_size_bytes / 1024.0, 2)
    class_names: List[str] = MODEL_STATE["class_names"]

    # 5. Segmentasi area daun terinfeksi (HSV Thresholding)
    overlay_bgr, _, _, persentase_bercak = segment_infected_area(image_bgr)
    segmented_b64 = _encode_image_to_base64(overlay_bgr)

    # 6. Inferensi Model (CNN MobileNetV2 atau SVM Warna+Tekstur)
    infer_start = time.perf_counter()
    if model_choice == "cnn":
        cnn_model = MODEL_STATE["cnn_model"]
        if cnn_model is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model CNN ({CNN_MODEL_PATH.name}) belum tersedia di server. "
                    "Pastikan file artefak dari Google Colab telah diletakkan di folder proyek."
                ),
            )
        img_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        img_224 = cv2.resize(img_rgb, (224, 224), interpolation=cv2.INTER_AREA)
        img_batch = np.expand_dims(img_224.astype(np.float32), axis=0)
        probs = cnn_model.predict(img_batch, verbose=0)[0]
        algoritma_label = "CNN MobileNetV2"
    else:
        svm_model = MODEL_STATE["svm_model"]
        scaler_svm = MODEL_STATE["scaler_svm"]
        if svm_model is None or scaler_svm is None:
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model SVM ({SVM_MODEL_PATH.name}) atau Scaler ({SCALER_PATH.name}) "
                    "belum tersedia di server."
                ),
            )
        feat_vec = extract_features(image_bgr).reshape(1, -1)
        feat_scaled = scaler_svm.transform(feat_vec)
        probs = svm_model.predict_proba(feat_scaled)[0]
        algoritma_label = "SVM Warna+Tekstur"

    infer_ms = round((time.perf_counter() - infer_start) * 1000.0, 2)

    pred_idx = int(np.argmax(probs))
    kelas_prediksi = class_names[pred_idx]
    skor_keyakinan = round(float(probs[pred_idx]) * 100.0, 2)

    info = PENYAKIT_INFO.get(
        kelas_prediksi,
        {
            "nama_penyakit": kelas_prediksi,
            "rekomendasi": ["Lakukan pemeriksaan lanjutan oleh petugas penyuluh pertanian."],
        },
    )
    nama_penyakit = info["nama_penyakit"]
    rekomendasi_penanganan = info["rekomendasi"]

    probabilitas_kelas = {
        PENYAKIT_INFO.get(cls_name, {}).get("nama_penyakit", cls_name): round(
            float(probs[idx]) * 100.0, 2
        )
        for idx, cls_name in enumerate(class_names)
    }

    # 7. Simpan ke MongoDB (2 Koleksi: data_input & hasil_prediksi)
    try:
        saved_ids = save_prediction_record(
            nama_file=file.filename or "upload_daun.jpg",
            wilayah_subak=wilayah_clean,
            tanggal_input=tanggal_clean,
            resolusi_asli=resolusi_asli,
            ukuran_kb=ukuran_kb,
            algoritma_model=algoritma_label,
            kelas_prediksi=kelas_prediksi,
            nama_penyakit=nama_penyakit,
            skor_keyakinan=skor_keyakinan,
            persentase_bercak=persentase_bercak,
            rekomendasi_penanganan=rekomendasi_penanganan,
        )
    except Exception as exc:
        logger.error("Gagal menyimpan hasil prediksi ke MongoDB: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Prediksi berhasil, namun gagal menyimpan ke MongoDB: {exc}",
        )

    return {
        "status": "success",
        "input_id": saved_ids["input_id"],
        "prediction_id": saved_ids["prediction_id"],
        "nama_file": file.filename or "upload_daun.jpg",
        "wilayah_subak": wilayah_clean,
        "tanggal_input": tanggal_clean,
        "resolusi_asli": resolusi_asli,
        "ukuran_kb": ukuran_kb,
        "algoritma_model": algoritma_label,
        "kelas_prediksi": kelas_prediksi,
        "nama_penyakit": nama_penyakit,
        "skor_keyakinan": skor_keyakinan,
        "persentase_bercak": persentase_bercak,
        "waktu_inferensi_ms": infer_ms,
        "probabilitas_kelas": probabilitas_kelas,
        "rekomendasi_penanganan": rekomendasi_penanganan,
        "segmented_image_base64": segmented_b64,
    }


# ==============================================================================
# ENDPOINT 2: GET /api/records
# ==============================================================================
@app.get("/api/records", tags=["Riwayat Data"])
def fetch_records(
    wilayah: Optional[str] = Query(None, description="Filter berdasarkan wilayah subak"),
    penyakit: Optional[str] = Query(None, description="Filter berdasarkan kelas/nama penyakit"),
    limit: int = Query(50, ge=1, le=500, description="Jumlah maksimal data yang ditampilkan"),
) -> Dict[str, Any]:
    try:
        records = get_records(wilayah=wilayah, penyakit=penyakit, limit=limit)
        return {
            "status": "success",
            "total": len(records),
            "filters": {"wilayah": wilayah, "penyakit": penyakit, "limit": limit},
            "data": records,
        }
    except Exception as exc:
        logger.error("Gagal mengambil data riwayat dari MongoDB: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal mengambil riwayat pemeriksaan dari MongoDB: {exc}",
        )


# ==============================================================================
# ENDPOINT 3: GET /api/statistics
# ==============================================================================
@app.get("/api/statistics", tags=["Statistik & Agregasi"])
def fetch_statistics() -> Dict[str, Any]:
    try:
        stats = get_dashboard_aggregation()
        return {
            "status": "success",
            **stats,
        }
    except Exception as exc:
        logger.error("Gagal menjalankan pipeline agregasi MongoDB: %s", exc)
        raise HTTPException(
            status_code=500,
            detail=f"Gagal menjalankan pipeline agregasi MongoDB: {exc}",
        )