"""
database.py: Modul Basis Data NoSQL MongoDB
Proyek: Deteksi Penyakit Daun Kentang (Kasus 5) untuk Subak/Kelompok Tani di Bali
Mata Kuliah: Pengolahan Data Tidak Terstruktur (PDTT)
"""

from __future__ import annotations

import os
import random
import re
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional

from bson import ObjectId
from pymongo import ASCENDING, DESCENDING, MongoClient
from pymongo.collection import Collection
from pymongo.database import Database

# ==============================================================================
# KONFIGURASI KONEKSI MONGODB (Lokal & MongoDB Atlas via Environment Variable)
# ==============================================================================
MONGO_URI: str = os.getenv("MONGO_URI", "mongodb://localhost:27017")
DB_NAME: str = os.getenv("MONGO_DB_NAME", "pdtt_kentang_db")

WILAYAH_SUBAK_LIST: List[str] = [
    "Subak Baturiti",
    "Subak Bedugul",
    "Subak Kintamani",
    "Subak Pelaga",
    "Kelompok Tani Pancasari",
]

PENYAKIT_INFO: Dict[str, Dict[str, Any]] = {
    "Potato___Early_blight": {
        "nama_penyakit": "Bercak Kering (Early Blight)",
        "rekomendasi": [
            "Pangkas dan musnahkan daun bagian bawah yang menunjukkan bercak cincin konsentris (target spot) untuk menekan spora Alternaria solani.",
            "Aplikasikan fungisida berbahan aktif klorotalonil, mankozeb, atau azoksistrobin sesuai dosis anjuran pada pagi/sore hari.",
            "Lakukan rotasi tanaman dengan famili non-Solanaceae (seperti kubis atau bawang) minimal 2 musim tanam.",
            "Hindari penyiraman dari atas tajuk (overhead irrigation) agar permukaan daun tidak lembap terlalu lama.",
        ],
    },
    "Potato___Late_blight": {
        "nama_penyakit": "Hawar Daun (Late Blight)",
        "rekomendasi": [
            "SEGERA isolasi dan musnahkan tanaman/daun yang terinfeksi berat Phytophthora infestans (jangan dijadikan kompos) untuk mencegah penularan cepat saat kabut/hujan.",
            "Semprotkan fungisida sistemik dan protektan (bahan aktif metalaksil-M, simoksanil, atau dimetomorf) secara bergilir setiap 5 hingga 7 hari pada kondisi lembap.",
            "Perbaiki drainase bedengan sawah/ladang subak agar air tidak menggenang di sekitar perakaran.",
            "Laporkan peningkatan kasus ke PPL (Penyuluh Pertanian Lapangan) setempat untuk koordinasi pengendalian serentak satu hamparan subak.",
        ],
    },
    "Potato___Healthy": {
        "nama_penyakit": "Daun Sehat (Healthy)",
        "rekomendasi": [
            "Pertahankan pola pemupukan berimbang (NPK dan bahan organik) serta sanitasi gulma di sekitar bedengan.",
            "Lakukan pemantauan rutin minimal 2 kali seminggu terutama saat curah hujan tinggi atau kabut pagi di dataran tinggi Bali.",
            "Jaga jarak tanam optimal agar sirkulasi udara antar tajuk kentang tetap baik.",
        ],
    },
}

_client: Optional[MongoClient] = None


def get_client() -> MongoClient:
    """Mengembalikan singleton instance MongoClient."""
    global _client
    if _client is None:
        _client = MongoClient(MONGO_URI, serverSelectionTimeoutMS=5000)
    return _client


def get_database() -> Database:
    """Mengembalikan instance database pdtt_kentang_db."""
    return get_client()[DB_NAME]


def get_collections() -> tuple[Collection, Collection]:
    """Mengembalikan tuple (data_input, hasil_prediksi)."""
    db = get_database()
    return db["data_input"], db["hasil_prediksi"]


def init_db(auto_seed: bool = True) -> Dict[str, Any]:
    """
    Membuat indeks pada kedua koleksi dan menjalankan seeder otomatis
    jika koleksi masih kosong.
    """
    client = get_client()
    # Validasi koneksi MongoDB
    client.admin.command("ping")

    col_input, col_pred = get_collections()

    # Indeks untuk mempercepat query filter & agregasi
    col_input.create_index([("wilayah_subak", ASCENDING)])
    col_input.create_index([("tanggal_input", DESCENDING)])
    col_pred.create_index([("input_id", ASCENDING)])
    col_pred.create_index([("kelas_prediksi", ASCENDING)])
    col_pred.create_index([("timestamp", DESCENDING)])

    seeded_count = 0
    if auto_seed and col_input.count_documents({}) == 0:
        seeded_count = seed_initial_data()

    return {
        "status": "connected",
        "database": DB_NAME,
        "total_data_input": col_input.count_documents({}),
        "total_hasil_prediksi": col_pred.count_documents({}),
        "seeded_records": seeded_count,
    }


def seed_initial_data(num_records: int = 60, seed: int = 42) -> int:
    """
    Mengisi 60 data historis simulasi selama 4 bulan terakhir pada 5 wilayah
    subak/sentra kentang di Bali jika koleksi masih kosong.
    """
    col_input, col_pred = get_collections()
    if col_input.count_documents({}) > 0:
        return 0

    rng = random.Random(seed)
    now_utc = datetime.now(timezone.utc)

    # Bobot probabilitas penyakit per wilayah (Bedugul & Pancasari lebih lembap -> Late Blight lebih tinggi)
    wilayah_weights: Dict[str, List[float]] = {
        "Subak Bedugul": [0.22, 0.58, 0.20],           # [Early, Late, Healthy]
        "Kelompok Tani Pancasari": [0.28, 0.48, 0.24],
        "Subak Baturiti": [0.40, 0.30, 0.30],
        "Subak Kintamani": [0.35, 0.25, 0.40],
        "Subak Pelaga": [0.30, 0.20, 0.50],
    }
    classes = ["Potato___Early_blight", "Potato___Late_blight", "Potato___Healthy"]
    models = ["CNN MobileNetV2", "SVM Warna+Tekstur"]
    resolutions = ["256x256", "512x512", "640x480", "1024x768"]

    inserted = 0
    for i in range(num_records):
        wilayah = WILAYAH_SUBAK_LIST[i % len(WILAYAH_SUBAK_LIST)]
        # Sebar tanggal secara merata dalam 120 hari (4 bulan) terakhir
        days_ago = rng.randint(0, 119)
        record_dt = now_utc - timedelta(days=days_ago, hours=rng.randint(0, 23))
        tanggal_str = record_dt.strftime("%Y-%m-%d")

        kelas = rng.choices(classes, weights=wilayah_weights[wilayah], k=1)[0]
        info = PENYAKIT_INFO[kelas]
        algoritma = rng.choices(models, weights=[0.7, 0.3], k=1)[0]

        if kelas == "Potato___Healthy":
            skor_keyakinan = round(rng.uniform(89.5, 99.4), 2)
            persentase_bercak = round(rng.uniform(0.0, 2.8), 2)
        elif kelas == "Potato___Early_blight":
            skor_keyakinan = round(rng.uniform(84.0, 98.5), 2)
            persentase_bercak = round(rng.uniform(10.5, 38.0), 2)
        else:  # Late blight
            skor_keyakinan = round(rng.uniform(86.0, 99.1), 2)
            persentase_bercak = round(rng.uniform(22.0, 68.5), 2)

        input_doc = {
            "nama_file": f"sampel_{wilayah.lower().replace(' ', '_')}_{i + 1:03d}.jpg",
            "wilayah_subak": wilayah,
            "tanggal_input": tanggal_str,
            "resolusi_asli": rng.choice(resolutions),
            "ukuran_kb": round(rng.uniform(35.0, 420.0), 2),
            "created_at": record_dt,
        }
        res_input = col_input.insert_one(input_doc)

        pred_doc = {
            "input_id": res_input.inserted_id,
            "algoritma_model": algoritma,
            "kelas_prediksi": kelas,
            "nama_penyakit": info["nama_penyakit"],
            "skor_keyakinan": skor_keyakinan,
            "persentase_bercak": persentase_bercak,
            "rekomendasi_penanganan": info["rekomendasi"],
            "timestamp": record_dt,
        }
        col_pred.insert_one(pred_doc)
        inserted += 1

    return inserted


def save_prediction_record(
    nama_file: str,
    wilayah_subak: str,
    tanggal_input: str,
    resolusi_asli: str,
    ukuran_kb: float,
    algoritma_model: str,
    kelas_prediksi: str,
    nama_penyakit: str,
    skor_keyakinan: float,
    persentase_bercak: float,
    rekomendasi_penanganan: List[str],
) -> Dict[str, str]:
    """
    Menyimpan metadata citra ke koleksi `data_input` dan hasil inferensi
    ke koleksi `hasil_prediksi` dengan relasi `input_id`.
    """
    col_input, col_pred = get_collections()
    now_utc = datetime.now(timezone.utc)

    input_doc = {
        "nama_file": nama_file,
        "wilayah_subak": wilayah_subak,
        "tanggal_input": tanggal_input,
        "resolusi_asli": resolusi_asli,
        "ukuran_kb": round(float(ukuran_kb), 2),
        "created_at": now_utc,
    }
    res_input = col_input.insert_one(input_doc)

    pred_doc = {
        "input_id": res_input.inserted_id,
        "algoritma_model": algoritma_model,
        "kelas_prediksi": kelas_prediksi,
        "nama_penyakit": nama_penyakit,
        "skor_keyakinan": round(float(skor_keyakinan), 2),
        "persentase_bercak": round(float(persentase_bercak), 2),
        "rekomendasi_penanganan": rekomendasi_penanganan,
        "timestamp": now_utc,
    }
    res_pred = col_pred.insert_one(pred_doc)

    return {
        "input_id": str(res_input.inserted_id),
        "prediction_id": str(res_pred.inserted_id),
    }


def get_records(
    wilayah: Optional[str] = None,
    penyakit: Optional[str] = None,
    limit: int = 50,
) -> List[Dict[str, Any]]:
    """
    Mengambil daftar riwayat pemeriksaan dari MongoDB dengan menggabungkan
    koleksi `hasil_prediksi` dan `data_input` melalui $lookup.
    """
    _, col_pred = get_collections()

    pipeline: List[Dict[str, Any]] = [
        {
            "$lookup": {
                "from": "data_input",
                "localField": "input_id",
                "foreignField": "_id",
                "as": "input_meta",
            }
        },
        {"$unwind": "$input_meta"},
    ]

    match_stage: Dict[str, Any] = {}
    if wilayah and wilayah.strip() and wilayah.lower() != "semua":
        match_stage["input_meta.wilayah_subak"] = wilayah.strip()
    if penyakit and penyakit.strip() and penyakit.lower() != "semua":
        safe_penyakit = re.escape(penyakit.strip())
        match_stage["$or"] = [
            {"kelas_prediksi": penyakit.strip()},
            {"nama_penyakit": {"$regex": safe_penyakit, "$options": "i"}},
        ]

    if match_stage:
        pipeline.append({"$match": match_stage})

    pipeline.extend(
        [
            {"$sort": {"input_meta.tanggal_input": -1, "timestamp": -1}},
            {"$limit": max(1, min(int(limit), 500))},
            {
                "$project": {
                    "_id": {"$toString": "$_id"},
                    "input_id": {"$toString": "$input_id"},
                    "nama_file": "$input_meta.nama_file",
                    "wilayah_subak": "$input_meta.wilayah_subak",
                    "tanggal_input": "$input_meta.tanggal_input",
                    "resolusi_asli": "$input_meta.resolusi_asli",
                    "ukuran_kb": "$input_meta.ukuran_kb",
                    "algoritma_model": "$algoritma_model",
                    "kelas_prediksi": "$kelas_prediksi",
                    "nama_penyakit": "$nama_penyakit",
                    "skor_keyakinan": "$skor_keyakinan",
                    "persentase_bercak": "$persentase_bercak",
                    "rekomendasi_penanganan": "$rekomendasi_penanganan",
                    "timestamp": {
                        "$dateToString": {
                            "format": "%Y-%m-%d %H:%M:%S",
                            "date": "$timestamp",
                        }
                    },
                }
            },
        ]
    )

    return list(col_pred.aggregate(pipeline))


def get_dashboard_aggregation() -> Dict[str, Any]:
    """
    Menjalankan MongoDB Aggregation Pipeline ($lookup, $group, $sort, $facet)
    pada koleksi `hasil_prediksi` dan `data_input` untuk menghitung:
    1. Ringkasan KPI utama
    2. Total kasus per penyakit
    3. Distribusi kasus per wilayah subak
    4. Tren kasus per bulan
    5. Rekomendasi prioritas wilayah penyuluhan (Late Blight tertinggi)
    """
    _, col_pred = get_collections()

    pipeline: List[Dict[str, Any]] = [
        {
            "$lookup": {
                "from": "data_input",
                "localField": "input_id",
                "foreignField": "_id",
                "as": "input_meta",
            }
        },
        {"$unwind": "$input_meta"},
        {
            "$addFields": {
                "bulan": {"$substrBytes": ["$input_meta.tanggal_input", 0, 7]}
            }
        },
        {
            "$facet": {
                "ringkasan_kpi": [
                    {
                        "$group": {
                            "_id": None,
                            "total_pemeriksaan": {"$sum": 1},
                            "rata_rata_keyakinan": {"$avg": "$skor_keyakinan"},
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                            "total_late_blight": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Late_blight"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                            "total_early_blight": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Early_blight"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                            "total_sehat": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Healthy"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                        }
                    }
                ],
                "total_per_penyakit": [
                    {
                        "$group": {
                            "_id": {
                                "kelas_prediksi": "$kelas_prediksi",
                                "nama_penyakit": "$nama_penyakit",
                            },
                            "jumlah_kasus": {"$sum": 1},
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                            "rata_rata_keyakinan": {"$avg": "$skor_keyakinan"},
                        }
                    },
                    {"$sort": {"jumlah_kasus": -1}},
                    {
                        "$project": {
                            "_id": 0,
                            "kelas_prediksi": "$_id.kelas_prediksi",
                            "nama_penyakit": "$_id.nama_penyakit",
                            "jumlah_kasus": 1,
                            "rata_rata_bercak": {"$round": ["$rata_rata_bercak", 2]},
                            "rata_rata_keyakinan": {"$round": ["$rata_rata_keyakinan", 2]},
                        }
                    },
                ],
                "distribusi_per_wilayah": [
                    {
                        "$group": {
                            "_id": "$input_meta.wilayah_subak",
                            "total_kasus": {"$sum": 1},
                            "late_blight": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Late_blight"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                            "early_blight": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Early_blight"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                            "healthy": {
                                "$sum": {
                                    "$cond": [
                                        {"$eq": ["$kelas_prediksi", "Potato___Healthy"]},
                                        1,
                                        0,
                                    ]
                                }
                            },
                            "rata_rata_bercak": {"$avg": "$persentase_bercak"},
                        }
                    },
                    {
                        "$addFields": {
                            "persentase_late_blight": {
                                "$round": [
                                    {
                                        "$multiply": [
                                            {"$divide": ["$late_blight", "$total_kasus"]},
                                            100,
                                        ]
                                    },
                                    2,
                                ]
                            }
                        }
                    },
                    {"$sort": {"late_blight": -1, "persentase_late_blight": -1}},
                    {
                        "$project": {
                            "_id": 0,
                            "wilayah_subak": "$_id",
                            "total_kasus": 1,
                            "late_blight": 1,
                            "early_blight": 1,
                            "healthy": 1,
                            "persentase_late_blight": 1,
                            "rata_rata_bercak": {"$round": ["$rata_rata_bercak", 2]},
                        }
                    },
                ],
                "tren_bulanan": [
                    {
                        "$group": {
                            "_id": {
                                "bulan": "$bulan",
                                "nama_penyakit": "$nama_penyakit",
                                "kelas_prediksi": "$kelas_prediksi",
                            },
                            "jumlah_kasus": {"$sum": 1},
                        }
                    },
                    {"$sort": {"_id.bulan": 1, "_id.kelas_prediksi": 1}},
                    {
                        "$project": {
                            "_id": 0,
                            "bulan": "$_id.bulan",
                            "kelas_prediksi": "$_id.kelas_prediksi",
                            "nama_penyakit": "$_id.nama_penyakit",
                            "jumlah_kasus": 1,
                        }
                    },
                ],
            }
        },
    ]

    result = list(col_pred.aggregate(pipeline))
    if not result:
        return {
            "ringkasan_kpi": {
                "total_pemeriksaan": 0,
                "rata_rata_keyakinan": 0.0,
                "rata_rata_bercak": 0.0,
                "total_late_blight": 0,
                "total_early_blight": 0,
                "total_sehat": 0,
            },
            "total_per_penyakit": [],
            "distribusi_per_wilayah": [],
            "tren_bulanan": [],
            "rekomendasi_prioritas": None,
        }

    data = result[0]
    kpi_raw = data["ringkasan_kpi"][0] if data["ringkasan_kpi"] else {}
    kpi = {
        "total_pemeriksaan": kpi_raw.get("total_pemeriksaan", 0),
        "rata_rata_keyakinan": round(kpi_raw.get("rata_rata_keyakinan", 0.0) or 0.0, 2),
        "rata_rata_bercak": round(kpi_raw.get("rata_rata_bercak", 0.0) or 0.0, 2),
        "total_late_blight": kpi_raw.get("total_late_blight", 0),
        "total_early_blight": kpi_raw.get("total_early_blight", 0),
        "total_sehat": kpi_raw.get("total_sehat", 0),
    }

    wilayah_list = data["distribusi_per_wilayah"]
    rekomendasi_prioritas = None
    if wilayah_list:
        top_region = wilayah_list[0]
        if top_region["late_blight"] > 0:
            tingkat_urgensi = (
                "TINGGI (Siaga Darurat)"
                if top_region["persentase_late_blight"] >= 40.0
                else "SEDANG (Waspada)"
            )
            rekomendasi_prioritas = {
                "wilayah_prioritas": top_region["wilayah_subak"],
                "jumlah_late_blight": top_region["late_blight"],
                "total_sampel_wilayah": top_region["total_kasus"],
                "persentase_late_blight": top_region["persentase_late_blight"],
                "rata_rata_bercak": top_region["rata_rata_bercak"],
                "tingkat_urgensi": tingkat_urgensi,
                "pesan_rekomendasi": (
                    f"{top_region['wilayah_subak']} mencatat tingkat infeksi Hawar Daun (Late Blight) "
                    f"tertinggi sebesar {top_region['persentase_late_blight']}% "
                    f"({top_region['late_blight']} dari {top_region['total_kasus']} sampel, "
                    f"rata-rata luas bercak {top_region['rata_rata_bercak']}%). "
                    f"Diprioritaskan untuk penyuluhan lapangan segera, distribusi bantuan fungisida "
                    f"sistemik (metalaksil-M/simoksanil), dan gerakan sanitasi serentak satu hamparan subak."
                ),
            }
        else:
            rekomendasi_prioritas = {
                "wilayah_prioritas": top_region["wilayah_subak"],
                "jumlah_late_blight": 0,
                "total_sampel_wilayah": top_region["total_kasus"],
                "persentase_late_blight": 0.0,
                "rata_rata_bercak": top_region["rata_rata_bercak"],
                "tingkat_urgensi": "RENDAH (Terkendali)",
                "pesan_rekomendasi": (
                    "Belum ditemukan kasus Hawar Daun (Late Blight) aktif. "
                    "Pertahankan pemantauan rutin dan sanitasi lahan pada seluruh wilayah subak."
                ),
            }

    return {
        "ringkasan_kpi": kpi,
        "total_per_penyakit": data["total_per_penyakit"],
        "distribusi_per_wilayah": wilayah_list,
        "tren_bulanan": data["tren_bulanan"],
        "rekomendasi_prioritas": rekomendasi_prioritas,
    }


if __name__ == "__main__":
    status = init_db(auto_seed=True)
    print("Inisialisasi MongoDB berhasil:", status)
    agg = get_dashboard_aggregation()
    print("Ringkasan KPI:", agg["ringkasan_kpi"])
    print("Prioritas Penyuluhan:", agg["rekomendasi_prioritas"])