"""
tests/test_api.py: Suite Pengujian Otomatis REST API & Ekstraksi Fitur Agri Potato
Menjalankan verifikasi endpoint (GET /, POST /api/predict valid & invalid, GET /api/records,
GET /api/statistics), konsistensi dimensi fitur 113-D, dan segmentasi HSV.
"""

from __future__ import annotations

import io
import os
import sys
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import api  # noqa: E402


def _make_dummy_leaf_png_bytes(width: int = 256, height: int = 256) -> bytes:
    """Membuat citra daun kentang sintetis (hijau dengan bercak cokelat) dalam format PNG."""
    img = np.full((height, width, 3), (200, 200, 200), dtype=np.uint8)
    cv2.circle(img, (width // 2, height // 2), 90, (45, 145, 55), -1)  # Daun hijau (BGR)
    cv2.circle(img, (width // 2 - 20, height // 2 + 10), 25, (30, 85, 140), -1)  # Bercak cokelat
    ok, buf = cv2.imencode(".png", img)
    assert ok
    return buf.tobytes()


def test_extract_features_shape_and_finite():
    """Memastikan ekstraksi fitur warna (RGB+HSV) + tekstur GLCM menghasilkan tepat 113 fitur numerik."""
    img = np.full((256, 256, 3), (50, 140, 60), dtype=np.uint8)
    feat = api.extract_features(img)
    assert feat.shape == (113,)
    assert feat.dtype == np.float32
    assert np.all(np.isfinite(feat))


def test_segment_infected_area_output():
    """Memastikan segmentasi HSV mengembalikan overlay BGR, mask daun, mask infeksi, dan persentase valid."""
    png_bytes = _make_dummy_leaf_png_bytes()
    img = cv2.imdecode(np.frombuffer(png_bytes, np.uint8), cv2.IMREAD_COLOR)
    overlay, leaf_mask, infected_mask, pct = api.segment_infected_area(img)
    assert overlay.shape == img.shape
    assert leaf_mask.shape == img.shape[:2]
    assert infected_mask.shape == img.shape[:2]
    assert 0.0 <= pct <= 100.0
    assert pct > 0.0  # Ada bercak cokelat sintetis pada citra uji


@pytest.fixture(scope="module")
def client():
    with TestClient(api.app) as test_client:
        yield test_client


def test_health_check(client: TestClient):
    resp = client.get("/")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert "cnn_loaded" in body
    assert "svm_loaded" in body
    assert "mongodb_ready" in body
    assert "X-Process-Time-Ms" in resp.headers


def test_predict_rejects_invalid_mime_type(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("catatan.txt", b"bukan gambar", "text/plain")},
        data={"wilayah_subak": "Subak Baturiti", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "Format file tidak didukung" in resp.json()["detail"]


def test_predict_rejects_corrupt_image(client: TestClient):
    resp = client.post(
        "/api/predict",
        files={"file": ("rusak.jpg", b"not-a-real-jpeg-binary", "image/jpeg")},
        data={"wilayah_subak": "Subak Baturiti", "tanggal": "2026-12-13", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "corrupt" in resp.json()["detail"].lower()


def test_predict_rejects_invalid_date_format(client: TestClient):
    png_bytes = _make_dummy_leaf_png_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("daun.png", png_bytes, "image/png")},
        data={"wilayah_subak": "Subak Bedugul", "tanggal": "13-12-2026", "model_type": "svm"},
    )
    assert resp.status_code == 400
    assert "Format tanggal tidak valid" in resp.json()["detail"]


def test_predict_rejects_invalid_model_type(client: TestClient):
    png_bytes = _make_dummy_leaf_png_bytes()
    resp = client.post(
        "/api/predict",
        files={"file": ("daun.png", png_bytes, "image/png")},
        data={"wilayah_subak": "Subak Bedugul", "tanggal": "2026-12-13", "model_type": "yolo"},
    )
    assert resp.status_code == 400
    assert "model_type" in resp.json()["detail"]


def test_predict_svm_and_cnn_mocked_db_save(client: TestClient):
    """Menguji endpoint POST /api/predict (CNN & SVM) tanpa mengotori koleksi produksi MongoDB."""
    png_bytes = _make_dummy_leaf_png_bytes()
    fake_ids = {"input_id": "650000000000000000000001", "prediction_id": "650000000000000000000002"}

    with patch("api.save_prediction_record", return_value=fake_ids):
        for model_choice in ("svm", "cnn"):
            resp = client.post(
                "/api/predict",
                files={"file": ("daun_uji.png", png_bytes, "image/png")},
                data={
                    "wilayah_subak": "Subak Bedugul",
                    "tanggal": "2026-12-13",
                    "model_type": model_choice,
                },
            )
            assert resp.status_code == 200, resp.text
            body = resp.json()
            assert body["status"] == "success"
            assert body["wilayah_subak"] == "Subak Bedugul"
            assert 0.0 <= body["skor_keyakinan"] <= 100.0
            assert 0.0 <= body["persentase_bercak"] <= 100.0
            assert len(body["rekomendasi_penanganan"]) >= 1
            assert len(body["segmented_image_base64"]) > 100


def test_records_endpoint(client: TestClient):
    resp = client.get("/api/records", params={"limit": 5})
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert isinstance(body["data"], list)
    assert len(body["data"]) <= 5

    # Pastikan karakter khusus regex pada filter penyakit tidak memicu HTTP 500
    resp_regex = client.get("/api/records", params={"penyakit": "(Late", "limit": 5})
    assert resp_regex.status_code == 200
    assert resp_regex.json()["status"] == "success"


def test_statistics_endpoint(client: TestClient):
    resp = client.get("/api/statistics")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "success"
    assert "ringkasan_kpi" in body
    assert "total_per_penyakit" in body
    assert "distribusi_per_wilayah" in body
    assert "tren_bulanan" in body
    assert "rekomendasi_prioritas" in body
