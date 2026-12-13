"""
app.py: Antarmuka Web & Dashboard Pemantauan Penyakit Daun Kentang (Streamlit)
Terhubung ke REST API FastAPI (api.py) melalui library `requests`
(tanpa memuat model secara lokal di frontend).
"""

from __future__ import annotations

import base64
import io
import os
from datetime import date
from typing import Any, Dict, List

import pandas as pd
import plotly.express as px
import requests
import streamlit as st
from PIL import Image

# ==============================================================================
# KONFIGURASI HALAMAN & ENDPOINT API
# ==============================================================================
st.set_page_config(
    page_title="Agri Potato: Pemantauan Penyakit Daun Kentang",
    layout="wide",
    initial_sidebar_state="expanded",
)

API_BASE_URL: str = os.getenv("API_BASE_URL", "http://127.0.0.1:8000").rstrip("/")

WILAYAH_SUBAK_OPTIONS: List[str] = [
    "Subak Baturiti",
    "Subak Bedugul",
    "Subak Kintamani",
    "Subak Pelaga",
    "Kelompok Tani Pancasari",
]

MODEL_OPTIONS: Dict[str, str] = {
    "CNN MobileNetV2": "cnn",
    "SVM (Warna + Tekstur GLCM)": "svm",
}

DISEASE_COLORS: Dict[str, str] = {
    "Hawar Daun (Late Blight)": "#C53030",
    "Bercak Kering (Early Blight)": "#C05621",
    "Daun Sehat (Healthy)": "#2F855A",
}

# ==============================================================================
# CUSTOM CSS: MINIMALIS, RAPI & PROFESIONAL
# ==============================================================================
st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.5rem;
            padding-bottom: 2.5rem;
            max-width: 1240px;
        }
        .page-header {
            border-bottom: 1px solid #D9E2DC;
            padding-bottom: 0.85rem;
            margin-bottom: 1.25rem;
        }
        .page-header h1 {
            font-size: 1.6rem;
            font-weight: 700;
            color: #1A2E22;
            margin: 0 0 0.25rem 0;
            line-height: 1.25;
        }
        .page-header p {
            font-size: 0.92rem;
            color: #4A5D52;
            margin: 0;
        }
        div[data-testid="stMetric"] {
            background-color: #FFFFFF;
            border: 1px solid #DCE5DF;
            border-radius: 8px;
            padding: 0.9rem 1.05rem;
        }
        div[data-testid="stMetricLabel"] {
            font-size: 0.8rem;
            font-weight: 600;
            color: #52655A;
        }
        div[data-testid="stMetricValue"] {
            font-size: 1.15rem;
            font-weight: 700;
            color: #1A2E22;
            white-space: normal;
            line-height: 1.25;
        }
        .sidebar-brand {
            padding-bottom: 0.75rem;
            margin-bottom: 0.75rem;
            border-bottom: 1px solid #D9E2DC;
        }
        .sidebar-brand h2 {
            margin: 0;
            font-size: 1.2rem;
            font-weight: 700;
            color: #1B4332;
        }
        .sidebar-brand p {
            margin: 0.2rem 0 0 0;
            font-size: 0.8rem;
            color: #4A5D52;
        }
        .status-box {
            background: #FFFFFF;
            border: 1px solid #DCE5DF;
            border-radius: 8px;
            padding: 0.75rem 0.85rem;
            margin-top: 0.9rem;
            font-size: 0.82rem;
        }
        .status-title {
            font-weight: 700;
            color: #1A2E22;
            margin-bottom: 0.45rem;
            font-size: 0.82rem;
        }
        .status-row {
            display: flex;
            justify-content: space-between;
            align-items: center;
            padding: 0.26rem 0;
            border-bottom: 1px solid #EEF3F0;
            color: #334155;
        }
        .status-row:last-child {
            border-bottom: none;
        }
        .tag-ok {
            color: #166534;
            background: #E6F4EA;
            font-weight: 600;
            padding: 0.1rem 0.5rem;
            border-radius: 4px;
            font-size: 0.74rem;
        }
        .tag-warn {
            color: #92400E;
            background: #FEF3C7;
            font-weight: 600;
            padding: 0.1rem 0.5rem;
            border-radius: 4px;
            font-size: 0.74rem;
        }
        .tag-err {
            color: #991B1B;
            background: #FEE2E2;
            font-weight: 600;
            padding: 0.1rem 0.5rem;
            border-radius: 4px;
            font-size: 0.74rem;
        }
        .section-heading {
            font-size: 1rem;
            font-weight: 700;
            color: #1A2E22;
            margin: 0 0 0.7rem 0;
        }
        .priority-card {
            background: #FFFFFF;
            border: 1px solid #DCE5DF;
            border-radius: 8px;
            padding: 1rem 1.2rem;
            margin: 0.75rem 0 1.1rem 0;
        }
        .priority-high {
            border-left: 4px solid #C53030;
            background: #FFF9F9;
        }
        .priority-med {
            border-left: 4px solid #C05621;
            background: #FFFBF5;
        }
        .priority-low {
            border-left: 4px solid #2F855A;
            background: #F7FCF9;
        }
        .priority-head {
            display: flex;
            flex-wrap: wrap;
            gap: 0.5rem;
            align-items: center;
            font-weight: 700;
            font-size: 0.95rem;
            color: #1A2E22;
            margin-bottom: 0.4rem;
        }
        .priority-body {
            margin: 0;
            font-size: 0.89rem;
            line-height: 1.55;
            color: #374151;
        }
        .step-item {
            background: #F9FBFA;
            border: 1px solid #E2EAE5;
            border-radius: 6px;
            padding: 0.6rem 0.8rem;
            margin-bottom: 0.5rem;
            font-size: 0.88rem;
            line-height: 1.5;
            color: #1F2937;
        }
        .empty-box {
            border: 1px dashed #BFCFC5;
            border-radius: 8px;
            background: #FAFDFB;
            padding: 3.2rem 1.25rem;
            text-align: center;
            color: #5C7065;
            font-size: 0.88rem;
        }
        div.stButton > button[kind="primary"] {
            border-radius: 6px;
            font-weight: 600;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def check_api_health() -> Dict[str, Any]:
    """Memeriksa status koneksi ke server FastAPI."""
    try:
        resp = requests.get(f"{API_BASE_URL}/", timeout=5)
        if resp.status_code == 200:
            return {"online": True, **resp.json()}
        return {"online": False, "error": f"HTTP {resp.status_code}"}
    except requests.RequestException as exc:
        return {"online": False, "error": str(exc)}


def _status_tag(ok: bool, ok_text: str = "Aktif", bad_text: str = "Terputus", warn: bool = False) -> str:
    if ok:
        return f'<span class="tag-ok">{ok_text}</span>'
    cls = "tag-warn" if warn else "tag-err"
    return f'<span class="{cls}">{bad_text}</span>'


def _style_chart(fig, height: int = 330, show_legend: bool = True):
    fig.update_layout(
        height=height,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="sans-serif", size=12, color="#1A2E22"),
        margin=dict(l=10, r=14, t=34 if show_legend else 14, b=10),
        showlegend=show_legend,
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1,
            title_text="",
        ),
    )
    fig.update_xaxes(showgrid=False, linecolor="#DCE5DF")
    fig.update_yaxes(gridcolor="#E7EEE9", zerolinecolor="#DCE5DF")
    return fig


# ==============================================================================
# SIDEBAR NAVIGASI & STATUS LAYANAN
# ==============================================================================
with st.sidebar:
    st.markdown(
        """
        <div class="sidebar-brand">
            <h2>Agri Potato</h2>
            <p>Pemantauan Penyakit Daun Kentang Subak Bali</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    menu = st.radio(
        "Navigasi",
        options=[
            "Deteksi Penyakit Daun",
            "Dashboard Pemantauan",
        ],
        index=0,
    )

    health = check_api_health()
    online = bool(health.get("online"))
    cnn_ok = bool(health.get("cnn_loaded"))
    svm_ok = bool(health.get("svm_loaded"))
    db_ok = bool(health.get("mongodb_ready"))

    st.markdown(
        f"""
        <div class="status-box">
            <div class="status-title">Status Layanan</div>
            <div class="status-row"><span>REST API</span>{_status_tag(online, "Terhubung", "Terputus")}</div>
            <div class="status-row"><span>Model CNN</span>{_status_tag(cnn_ok, "Siap", "Belum Siap", warn=True)}</div>
            <div class="status-row"><span>Model SVM</span>{_status_tag(svm_ok, "Siap", "Belum Siap", warn=True)}</div>
            <div class="status-row"><span>MongoDB</span>{_status_tag(db_ok, "Terhubung", "Terputus")}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.caption(f"Server: `{API_BASE_URL}`")
    if not online:
        st.caption("Jalankan backend terlebih dahulu:\n`uvicorn api:app --host 127.0.0.1 --port 8000`")


# ==============================================================================
# HALAMAN 1: DETEKSI PENYAKIT DAUN
# ==============================================================================
def render_detection_page() -> None:
    st.markdown(
        """
        <div class="page-header">
            <h1>Deteksi Penyakit Daun Kentang</h1>
            <p>
                Unggah citra daun kentang dari lahan subak untuk segmentasi area bercak (HSV)
                dan klasifikasi penyakit menggunakan CNN MobileNetV2 atau SVM.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_form, col_preview = st.columns([1.05, 1], gap="large")

    with col_form:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Input Pemeriksaan</div>', unsafe_allow_html=True)
            uploaded_file = st.file_uploader(
                "Foto Daun Kentang (JPG / PNG, maks. 5 MB)",
                type=["jpg", "jpeg", "png"],
            )
            selected_model_label = st.selectbox(
                "Algoritma Klasifikasi",
                options=list(MODEL_OPTIONS.keys()),
                index=0,
            )

            c_wil, c_tgl = st.columns(2)
            with c_wil:
                wilayah_subak = st.selectbox(
                    "Wilayah Subak / Kelompok Tani",
                    options=WILAYAH_SUBAK_OPTIONS,
                    index=0,
                )
            with c_tgl:
                tanggal_periksa = st.date_input(
                    "Tanggal Pemeriksaan",
                    value=date.today(),
                )

            submit_btn = st.button(
                "Jalankan Deteksi",
                type="primary",
                width="stretch",
                disabled=uploaded_file is None,
            )

    with col_preview:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Pratinjau Citra</div>', unsafe_allow_html=True)
            if uploaded_file is not None:
                try:
                    img_orig = Image.open(uploaded_file)
                    st.image(
                        img_orig,
                        caption=f"{uploaded_file.name} ({img_orig.width}x{img_orig.height} px)",
                        width="stretch",
                    )
                except Exception:
                    st.error("File gambar tidak dapat dibaca sebagai pratinjau. Pastikan berkas JPG atau PNG tidak rusak.")
            else:
                st.markdown(
                    """
                    <div class="empty-box">
                        <div style="font-weight:600; color:#1A2E22; margin-bottom:0.25rem;">
                            Belum ada foto yang dipilih
                        </div>
                        <div>
                            Unggah foto daun kentang berformat JPG atau PNG pada panel kiri untuk memulai pemeriksaan.
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    if submit_btn and uploaded_file is not None:
        model_type = MODEL_OPTIONS[selected_model_label]
        mime_type = uploaded_file.type or "image/jpeg"
        if mime_type == "image/jpg":
            mime_type = "image/jpeg"
        img_bytes = uploaded_file.getvalue()

        with st.spinner("Memproses segmentasi HSV dan klasifikasi melalui REST API..."):
            try:
                files = {"file": (uploaded_file.name, img_bytes, mime_type)}
                payload = {
                    "wilayah_subak": wilayah_subak,
                    "tanggal": tanggal_periksa.isoformat(),
                    "model_type": model_type,
                }
                response = requests.post(
                    f"{API_BASE_URL}/api/predict",
                    files=files,
                    data=payload,
                    timeout=60,
                )
            except requests.RequestException as exc:
                st.error(f"Gagal menghubungi server FastAPI: {exc}")
                return

        if response.status_code != 200:
            try:
                err_msg = response.json().get("detail", response.text)
            except Exception:
                err_msg = response.text
            st.error(f"Validasi atau prediksi gagal (HTTP {response.status_code}): {err_msg}")
            return

        st.session_state["last_prediction"] = response.json()
        st.session_state["last_image_bytes"] = img_bytes

    if "last_prediction" in st.session_state:
        result = st.session_state["last_prediction"]
        img_bytes = st.session_state["last_image_bytes"]

        st.success(
            f"Pemeriksaan selesai dalam {result['waktu_inferensi_ms']} ms "
            f"({result['wilayah_subak']}, {result['tanggal_input']}) dan data telah disimpan ke MongoDB."
        )

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Hasil Diagnosa", result["nama_penyakit"])
        m2.metric("Skor Keyakinan", f"{result['skor_keyakinan']:.2f}%")
        m3.metric("Luas Area Terinfeksi", f"{result['persentase_bercak']:.2f}%")
        m4.metric("Model", result["algoritma_model"])

        st.markdown("")

        with st.container(border=True):
            st.markdown(
                '<div class="section-heading">Perbandingan Citra Asli dan Segmentasi Area Terinfeksi (HSV)</div>',
                unsafe_allow_html=True,
            )
            vis_col1, vis_col2 = st.columns(2, gap="medium")
            with vis_col1:
                st.image(
                    Image.open(io.BytesIO(img_bytes)),
                    caption=f"Citra Asli ({result['resolusi_asli']} px, {result['ukuran_kb']} KB)",
                    width="stretch",
                )
            with vis_col2:
                seg_bytes = base64.b64decode(result["segmented_image_base64"])
                seg_img = Image.open(io.BytesIO(seg_bytes))
                st.image(
                    seg_img,
                    caption=f"Overlay Area Terinfeksi ({result['persentase_bercak']:.2f}% luas daun)",
                    width="stretch",
                )

        res_col1, res_col2 = st.columns([1, 1.15], gap="large")

        with res_col1:
            with st.container(border=True):
                st.markdown('<div class="section-heading">Probabilitas Kelas</div>', unsafe_allow_html=True)
                prob_dict: Dict[str, float] = result.get("probabilitas_kelas", {})
                df_prob = pd.DataFrame(
                    {
                        "Kelas Penyakit": list(prob_dict.keys()),
                        "Probabilitas (%)": list(prob_dict.values()),
                    }
                ).sort_values("Probabilitas (%)", ascending=True)

                if not df_prob.empty:
                    fig_prob = px.bar(
                        df_prob,
                        x="Probabilitas (%)",
                        y="Kelas Penyakit",
                        orientation="h",
                        text="Probabilitas (%)",
                        color="Kelas Penyakit",
                        color_discrete_map=DISEASE_COLORS,
                        range_x=[0, 114],
                    )
                    fig_prob.update_traces(texttemplate="%{text:.2f}%", textposition="outside")
                    _style_chart(fig_prob, height=280, show_legend=False)
                    fig_prob.update_yaxes(title_text="")
                    st.plotly_chart(fig_prob, width="stretch")
                else:
                    st.info("Data probabilitas kelas belum tersedia.")

        with res_col2:
            with st.container(border=True):
                st.markdown(
                    '<div class="section-heading">Saran Penanganan Lapangan</div>',
                    unsafe_allow_html=True,
                )
                kelas_pred = result["kelas_prediksi"]
                if kelas_pred == "Potato___Late_blight":
                    st.error(
                        "Perhatian khusus: Hawar Daun (Late Blight) menyebar cepat pada kondisi lembap atau berkabut."
                    )
                elif kelas_pred == "Potato___Early_blight":
                    st.warning(
                        "Terindikasi Bercak Kering (Early Blight): Lakukan sanitasi daun bawah dan aplikasi fungisida protektan."
                    )
                else:
                    st.success("Kondisi daun sehat. Lanjutkan pemantauan rutin di lahan.")

                for idx, saran in enumerate(result.get("rekomendasi_penanganan", []), start=1):
                    st.markdown(
                        f'<div class="step-item"><b>{idx}.</b> {saran}</div>',
                        unsafe_allow_html=True,
                    )


# ==============================================================================
# HALAMAN 2: DASHBOARD PEMANTAUAN & PENDUKUNG KEPUTUSAN
# ==============================================================================
def render_dashboard_page() -> None:
    head_col, btn_col = st.columns([5, 1.2], vertical_alignment="bottom")
    with head_col:
        st.markdown(
            """
            <div class="page-header" style="margin-bottom:0.8rem;">
                <h1>Dashboard Pemantauan Subak Bali</h1>
                <p>
                    Ringkasan agregasi data pemeriksaan MongoDB untuk memetakan sebaran penyakit
                    dan menentukan prioritas penyuluhan serta bantuan fungisida.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with btn_col:
        if st.button("Muat Ulang Data", width="stretch"):
            st.rerun()

    try:
        resp_stats = requests.get(f"{API_BASE_URL}/api/statistics", timeout=15)
        resp_stats.raise_for_status()
        stats = resp_stats.json()
    except requests.RequestException as exc:
        st.error(f"Gagal memuat statistik dari `/api/statistics`: {exc}")
        return

    kpi = stats.get("ringkasan_kpi", {})
    rekomendasi = stats.get("rekomendasi_prioritas")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Total Pemeriksaan", f"{kpi.get('total_pemeriksaan', 0)} sampel")
    k2.metric("Kasus Late Blight", f"{kpi.get('total_late_blight', 0)} kasus")
    k3.metric("Rata-rata Keyakinan", f"{kpi.get('rata_rata_keyakinan', 0.0):.2f}%")
    k4.metric("Rata-rata Luas Bercak", f"{kpi.get('rata_rata_bercak', 0.0):.2f}%")

    if rekomendasi:
        urgensi = rekomendasi.get("tingkat_urgensi", "")
        if "TINGGI" in urgensi:
            box_cls, badge = "priority-high", '<span class="tag-err">SIAGA DARURAT</span>'
        elif "SEDANG" in urgensi:
            box_cls, badge = "priority-med", '<span class="tag-warn">WASPADA</span>'
        else:
            box_cls, badge = "priority-low", '<span class="tag-ok">TERKENDALI</span>'

        st.markdown(
            f"""
            <div class="priority-card {box_cls}">
                <div class="priority-head">
                    <span>Rekomendasi Prioritas Wilayah: {rekomendasi['wilayah_prioritas']}</span>
                    {badge}
                </div>
                <p class="priority-body">{rekomendasi['pesan_rekomendasi']}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    chart_row1_col1, chart_row1_col2 = st.columns([1.45, 1], gap="large")

    with chart_row1_col1:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Tren Kasus Penyakit per Bulan</div>', unsafe_allow_html=True)
            df_tren = pd.DataFrame(stats.get("tren_bulanan", []))
            if not df_tren.empty:
                fig_tren = px.line(
                    df_tren,
                    x="bulan",
                    y="jumlah_kasus",
                    color="nama_penyakit",
                    markers=True,
                    labels={"bulan": "Bulan", "jumlah_kasus": "Jumlah Kasus"},
                    color_discrete_map=DISEASE_COLORS,
                )
                fig_tren.update_traces(line=dict(width=2.3), marker=dict(size=7))
                fig_tren.update_layout(hovermode="x unified")
                _style_chart(fig_tren, height=330, show_legend=True)
                st.plotly_chart(fig_tren, width="stretch")
            else:
                st.info("Belum ada data tren bulanan.")

    with chart_row1_col2:
        with st.container(border=True):
            st.markdown('<div class="section-heading">Proporsi Penyakit</div>', unsafe_allow_html=True)
            df_penyakit = pd.DataFrame(stats.get("total_per_penyakit", []))
            if not df_penyakit.empty:
                fig_donut = px.pie(
                    df_penyakit,
                    names="nama_penyakit",
                    values="jumlah_kasus",
                    hole=0.52,
                    color="nama_penyakit",
                    color_discrete_map=DISEASE_COLORS,
                )
                fig_donut.update_traces(
                    textinfo="percent+value",
                    textposition="inside",
                    marker=dict(line=dict(color="#FFFFFF", width=2)),
                )
                _style_chart(fig_donut, height=330, show_legend=True)
                st.plotly_chart(fig_donut, width="stretch")
            else:
                st.info("Belum ada data proporsi penyakit.")

    with st.container(border=True):
        st.markdown(
            '<div class="section-heading">Sebaran Kasus per Wilayah Subak / Sentra Kentang</div>',
            unsafe_allow_html=True,
        )
        df_wilayah = pd.DataFrame(stats.get("distribusi_per_wilayah", []))
        if not df_wilayah.empty:
            df_wilayah_melt = df_wilayah.melt(
                id_vars=["wilayah_subak"],
                value_vars=["late_blight", "early_blight", "healthy"],
                var_name="Jenis",
                value_name="Jumlah Kasus",
            )
            label_map = {
                "late_blight": "Hawar Daun (Late Blight)",
                "early_blight": "Bercak Kering (Early Blight)",
                "healthy": "Daun Sehat (Healthy)",
            }
            df_wilayah_melt["Jenis"] = df_wilayah_melt["Jenis"].map(label_map)

            fig_wil = px.bar(
                df_wilayah_melt,
                x="wilayah_subak",
                y="Jumlah Kasus",
                color="Jenis",
                barmode="group",
                text="Jumlah Kasus",
                labels={"wilayah_subak": "Wilayah Subak"},
                color_discrete_map=DISEASE_COLORS,
            )
            fig_wil.update_traces(textposition="outside")
            _style_chart(fig_wil, height=350, show_legend=True)
            st.plotly_chart(fig_wil, width="stretch")
        else:
            st.info("Belum ada data distribusi wilayah.")

    with st.container(border=True):
        st.markdown('<div class="section-heading">Riwayat Pemeriksaan MongoDB</div>', unsafe_allow_html=True)
        f1, f2, f3 = st.columns([1.3, 1.3, 0.8])
        with f1:
            filter_wilayah = st.selectbox(
                "Filter Wilayah Subak",
                options=["Semua"] + WILAYAH_SUBAK_OPTIONS,
                index=0,
            )
        with f2:
            filter_penyakit = st.selectbox(
                "Filter Diagnosa",
                options=[
                    "Semua",
                    "Potato___Late_blight",
                    "Potato___Early_blight",
                    "Potato___Healthy",
                ],
                index=0,
            )
        with f3:
            filter_limit = st.number_input(
                "Maksimal Baris", min_value=10, max_value=500, value=100, step=10
            )

        params: Dict[str, Any] = {"limit": int(filter_limit)}
        if filter_wilayah != "Semua":
            params["wilayah"] = filter_wilayah
        if filter_penyakit != "Semua":
            params["penyakit"] = filter_penyakit

        try:
            resp_rec = requests.get(
                f"{API_BASE_URL}/api/records", params=params, timeout=15
            )
            resp_rec.raise_for_status()
            records = resp_rec.json().get("data", [])
        except requests.RequestException as exc:
            st.error(f"Gagal memuat riwayat dari `/api/records`: {exc}")
            return

        if records:
            df_rec = pd.DataFrame(records)
            display_cols = [
                "tanggal_input",
                "wilayah_subak",
                "nama_file",
                "algoritma_model",
                "nama_penyakit",
                "skor_keyakinan",
                "persentase_bercak",
                "resolusi_asli",
                "ukuran_kb",
            ]
            existing_cols = [c for c in display_cols if c in df_rec.columns]
            df_view = df_rec[existing_cols].rename(
                columns={
                    "tanggal_input": "Tanggal",
                    "wilayah_subak": "Wilayah Subak",
                    "nama_file": "Nama File",
                    "algoritma_model": "Model",
                    "nama_penyakit": "Diagnosa",
                    "skor_keyakinan": "Keyakinan (%)",
                    "persentase_bercak": "Luas Bercak (%)",
                    "resolusi_asli": "Resolusi",
                    "ukuran_kb": "Ukuran (KB)",
                }
            )
            st.dataframe(
                df_view,
                width="stretch",
                hide_index=True,
                column_config={
                    "Keyakinan (%)": st.column_config.ProgressColumn(
                        "Keyakinan (%)", format="%.1f%%", min_value=0, max_value=100
                    ),
                    "Luas Bercak (%)": st.column_config.ProgressColumn(
                        "Luas Bercak (%)", format="%.1f%%", min_value=0, max_value=100
                    ),
                    "Ukuran (KB)": st.column_config.NumberColumn("Ukuran (KB)", format="%.1f KB"),
                },
            )

            csv_bytes = df_view.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="Unduh Riwayat (CSV)",
                data=csv_bytes,
                file_name="riwayat_deteksi_kentang_bali.csv",
                mime="text/csv",
            )
        else:
            st.info("Tidak ditemukan data riwayat yang sesuai dengan filter.")


# ==============================================================================
# ROUTING HALAMAN
# ==============================================================================
if menu == "Deteksi Penyakit Daun":
    render_detection_page()
else:
    render_dashboard_page()
