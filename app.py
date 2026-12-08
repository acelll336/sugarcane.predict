import streamlit as st
import streamlit.components.v1 as components
import pandas as pd
import numpy as np
import joblib
import os
import plotly.graph_objects as go

# =========================================================
# KONFIGURASI HALAMAN
# =========================================================

st.set_page_config(
    page_title="AgriPredict Machine Learning",
    page_icon="🌱",
    layout="wide"
)

# Inisialisasi Session State (Hanya 2 Status: Siap Tebang & Belum Siap Tebang)
if "daftar_prioritas" not in st.session_state:
    st.session_state.daftar_prioritas = [
        {
            "id": "Petak A-102",
            "varietas_kat": "LPI-1834 (R1)",
            "umur": "12.0 Bln",
            "brix": "19.5%",
            "pol": "17.2%",
            "purity": "88.2%",
            "rendemen": "8.82%",
            "status_code": "siap",
            "status_label": "SIAP TEBANG"
        },
        {
            "id": "Petak B-205",
            "varietas_kat": "AS-01 (PC)",
            "umur": "11.5 Bln",
            "brix": "18.2%",
            "pol": "15.5%",
            "purity": "85.2%",
            "rendemen": "7.95%",
            "status_code": "siap",
            "status_label": "SIAP TEBANG"
        },
        {
            "id": "Petak C-108",
            "varietas_kat": "LPI-1603 (R2)",
            "umur": "9.5 Bln",
            "brix": "15.4%",
            "pol": "11.8%",
            "purity": "76.6%",
            "rendemen": "5.62%",
            "status_code": "belum",
            "status_label": "BELUM SIAP TEBANG"
        }
    ]

# =========================================================
# CSS UTAMA STREAMLIT
# =========================================================

st.markdown("""
<style>
    .stApp { background-color: #f4f7f5; }
    .main .block-container {
        max-width: 1500px;
        padding-top: 1rem;
        padding-bottom: 2rem;
        padding-left: 1rem;
        padding-right: 1rem;
    }
    .main-header {
        background: linear-gradient(135deg, #064e3b, #15803d);
        color: white;
        padding: 20px;
        border-radius: 16px;
        margin-bottom: 20px;
        box-shadow: 0 5px 15px rgba(6, 78, 59, 0.12);
    }
    .main-header h3 {
        color: white; font-size: 22px; font-weight: 700; margin: 0;
        display: flex; flex-wrap: wrap; align-items: center; gap: 8px;
    }
    .badge-ver {
        background-color: #d1fae5; color: #065f46; border-radius: 20px;
        padding: 3px 8px; font-size: 11px; font-weight: 600;
    }
    .badge-status {
        background-color: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.25);
        font-size: 11px; padding: 6px 10px; border-radius: 20px; margin-bottom: 10px; display: inline-block;
    }
    h5 { color: #14532d; font-weight: 700; margin-bottom: 15px; }
    div[data-testid="stSelectbox"] label,
    div[data-testid="stNumberInput"] label,
    div[data-testid="stSlider"] label { color: #334155; font-weight: 600; font-size: 13px; }
    .stButton > button {
        border-radius: 10px; font-weight: 600; padding: 10px 16px; transition: all 0.2s ease;
    }
    .stButton > button[kind="primary"] { background: #15803d; border: none; color: white; }
    .stButton > button[kind="primary"]:hover { background: #166534; box-shadow: 0 4px 10px rgba(21,128,61,0.2); }
    .banner-status { color: white; padding: 20px; border-radius: 15px; margin-bottom: 20px; box-shadow: 0 4px 12px rgba(0,0,0,0.06); }
    div[data-testid="stMetric"] {
        background: white; padding: 14px; border-radius: 13px; border: 1px solid #e2e8f0;
        box-shadow: 0 2px 8px rgba(0,0,0,0.025); margin-bottom: 10px;
    }
    div[data-testid="stMetricLabel"] { color: #64748b; font-size: 12px; }
    div[data-testid="stMetricValue"] { color: #166534; font-weight: 700; font-size: 20px; }
    div[data-testid="stPlotlyChart"] {
        background: white; padding: 10px; border-radius: 14px; border: 1px solid #e2e8f0; margin-bottom: 10px;
    }
    hr { border: none; border-top: 1px solid #dce5df; margin: 20px 0; }
</style>
""", unsafe_allow_html=True)


# =========================================================
# HEADER UTAMA
# =========================================================

st.markdown("""
<div class="main-header">
    <div>
        <span class="badge-status">🟢 Model Status: RandomForest Regressor & Classifier Active</span>
    </div>
    <h3>🌱 AgriPredict Machine Learning <span class="badge-ver">v2.4 ML-Model</span></h3>
    <p style="margin:8px 0 0 0; color:#a7f3d0; font-size:13px;">
        Prediksi Rendemen & Klasifikasi Kesiapan Tebang Tebu Berbasis Machine Learning
    </p>
</div>
""", unsafe_allow_html=True)


# =========================================================
# LOAD MODEL DAN DATASET
# =========================================================

@st.cache_resource
def load_data():
    try:
        preprocessor = joblib.load("preprocessor.pkl")
        model_reg = joblib.load("model_regresi_rendemen.pkl")
        model_cls = joblib.load("model_klasifikasi_kesiapan.pkl")

        if os.path.exists("DataMT_Cleaned.xlsx"):
            df_master = pd.read_excel("DataMT_Cleaned.xlsx")
            col_petak = [c for c in df_master.columns if str(c).lower() in ["petak", "id_petak", "no_petak"]]
            if col_petak:
                list_petak = sorted([str(p).replace(".0", "") for p in df_master[col_petak[0]].dropna().unique() if str(p).lower() not in ["nan", "none", ""]])
            else:
                list_petak = [f"Petak A-10{i}" for i in range(1, 6)]

            list_varietas = sorted([str(v) for v in df_master["varietas"].dropna().unique()]) if "varietas" in df_master.columns else ["LPI-1834", "AS-01", "LPI-1603"]
            col_kat = [c for c in df_master.columns if str(c).lower() in ["kat.", "kategori"]]
            list_kat = sorted([str(k) for k in df_master[col_kat[0]].dropna().unique()]) if col_kat else ["R1", "PC", "R2"]
        else:
            list_petak = [f"Petak A-10{i}" for i in range(1, 6)]
            list_varietas = ["LPI-1834", "AS-01", "LPI-1603"]
            list_kat = ["R1", "PC", "R2"]
            df_master = pd.DataFrame()

        return (preprocessor, model_reg, model_cls, df_master, list_petak, list_varietas, list_kat)
    except Exception as e:
        st.error(f"Gagal memuat model atau dataset: {e}")
        return (None, None, None, pd.DataFrame(), [f"Petak A-10{i}" for i in range(1, 6)], ["LPI-1834", "AS-01"], ["R1", "PC"])

(preprocessor, model_reg, model_cls, df_master, list_petak, list_varietas, list_kat) = load_data()


# =========================================================
# DASHBOARD INPUT
# =========================================================

col_in, col_out = st.columns([1, 1.25], gap="large")

with col_in:
    with st.container(border=True):
        st.markdown("##### ⚙️ Input Karakteristik & Kematangan")

        selected_petak = st.selectbox("ID Petak / Nama", ["-- Pilih ID Petak --"] + list_petak)

        # Nilai default
        def_div = 1
        def_sistim = "Juring"
        def_jarak = 1.2
        def_kat = list_kat[0]
        def_var = list_varietas[0]
        def_luas = 3.5
        def_umur = 12.0
        def_brix = 19.5
        def_pol = 17.2
        def_ruas = 36

        # Sinkronisasi seluruh atribut petak jika dipilih dari DataMT_Cleaned.xlsx
        if selected_petak != "-- Pilih ID Petak --" and not df_master.empty:
            col_p = [c for c in df_master.columns if str(c).lower() in ["petak", "id_petak", "no_petak"]]
            if col_p:
                row = df_master[df_master[col_p[0]].astype(str).str.replace(r"\.0$", "", regex=True) == str(selected_petak)]
                if not row.empty:
                    r = row.iloc[0]
                    def_div = r.get("div.", def_div)
                    def_sistim = str(r.get("sistim", def_sistim))
                    def_jarak = float(r.get("jarak", def_jarak))
                    def_kat = str(r.get("kat.", r.get("kategori", def_kat)))
                    def_var = str(r.get("varietas", def_var))
                    def_luas = float(r.get("Luas (ha)", def_luas))
                    def_umur = float(r.get("Umur (bln)", def_umur))
                    def_brix = float(r.get("% Brix", def_brix))
                    def_pol = float(r.get("% Pol", def_pol))
                    def_ruas = int(r.get("Ruas", def_ruas))

        c1, c2 = st.columns(2)
        with c1:
            kat = st.selectbox("Kategori Tanam", list_kat, index=(list_kat.index(def_kat) if def_kat in list_kat else 0))
        with c2:
            varietas = st.selectbox("Varietas Tebu", list_varietas, index=(list_varietas.index(def_var) if def_var in list_varietas else 0))

        luas = st.number_input("Luas Petak (Ha)", value=def_luas, step=0.1)
        umur = st.slider("Umur Tebu (Bulan)", 6.0, 18.0, float(def_umur), 0.5)
        brix = st.slider("% Brix (Zat Padat Terlarut)", 10.0, 30.0, float(def_brix), 0.1)
        pol = st.slider("% Pol (Kadar Gula/Sukrosa)", 5.0, 25.0, float(def_pol), 0.1)

        c3, c4 = st.columns(2)
        with c3:
            ruas = st.number_input("Jumlah Ruas Batang", value=int(def_ruas))
        with c4:
            jarak = st.number_input("Jarak Angkut (Km)", value=float(def_jarak), step=0.1)

        st.markdown("<div style='margin-top: 10px;'></div>", unsafe_allow_html=True)
        btn_add_priority = st.button("➕ Tambahkan Petak Ini ke Daftar Monitoring", use_container_width=True, type="primary")


# =========================================================
# PREDIKSI OTOMATIS MODEL & PEMBATASAN (MAX 100%)
# =========================================================

purity_raw = (pol / brix * 100) if brix > 0 else 0.0
purity = min(float(purity_raw), 100.0)

rendemen_val = 8.50
is_siap = (purity >= 80.0 and rendemen_val >= 7.5)

if preprocessor is not None and model_reg is not None:
    try:
        input_data = pd.DataFrame([{
            "div.": def_div, "Luas (ha)": luas, "kat.": kat, "varietas": varietas,
            "sistim": def_sistim, "jarak": jarak, "Umur (bln)": umur, "Ruas": ruas,
            "% Brix": brix, "% Pol": pol, "Purity": purity
        }])
        input_scaled = preprocessor.transform(input_data)
        pred_rendemen_raw = float(model_reg.predict(input_scaled)[0])
        rendemen_val = min(pred_rendemen_raw, 100.0)

        if model_cls is not None:
            pred_cls = model_cls.predict(input_scaled)[0]
            is_siap = bool(pred_cls == 1)
    except Exception as e:
        st.warning(f"Inferensi model menggunakan nilai cadangan: {e}")

est_gula = luas * 70 * (rendemen_val / 100)

# LOGIKA MENAMBAHKAN DENGAN TOMBOL (Hanya 2 Status)
if btn_add_priority:
    nama_petak = selected_petak if selected_petak != "-- Pilih ID Petak --" else "Petak Kustom"
    status_code = "siap" if is_siap else "belum"
    status_label = "SIAP TEBANG" if is_siap else "BELUM SIAP TEBANG"

    st.session_state.daftar_prioritas.append({
        "id": nama_petak,
        "varietas_kat": f"{varietas} ({kat})",
        "umur": f"{umur:.1f} Bln",
        "brix": f"{brix:.1f}%",
        "pol": f"{pol:.1f}%",
        "purity": f"{purity:.1f}%",
        "rendemen": f"{rendemen_val:.2f}%",
        "status_code": status_code,
        "status_label": status_label
    })
    st.toast(f"✅ {nama_petak} berhasil ditambahkan ke Tabel Monitoring!", icon="🌱")


# =========================================================
# DASHBOARD OUTPUT
# =========================================================

with col_out:
    if is_siap:
        bg_banner = "#0d5c3a"
        status_title = "Matang Optimal & Siap Panen"
        status_desc = "Parameter kematangan memenuhi standar pabrik. Direkomendasikan segera masuk Rencana Tebang-Angkut (RTA)."
    else:
        bg_banner = "#9f1239"
        status_title = "Belum Optimal / Tahan Tebang"
        status_desc = "Kadar sukrosa dan kemurnian nira belum mencapai standar panen. Disarankan menunda jadwal tebang."

    st.markdown(f"""
    <div class="banner-status" style="background-color:{bg_banner};">
        <span style="font-size:11px; background:rgba(255,255,255,0.2); padding:4px 8px; border-radius:6px;">OUTPUT MODEL ML</span>
        <h4 style="margin:10px 0 6px 0; color:white; font-weight:700;">{status_title}</h4>
        <p style="margin:0; color:#f1f5f9; font-size:12px;">{status_desc}</p>
    </div>
    """, unsafe_allow_html=True)

    m1, m2, m3 = st.columns(3)
    m1.metric("Prediksi Rendemen", f"{rendemen_val:.2f} %", "Target > 7.50%")
    m2.metric("Kemurnian (Purity)", f"{purity:.2f} %", "Formula: Pol/Brix")
    m3.metric("Est. Gula Total", f"{est_gula:.2f} Ton", "Asumsi 70 Ton/Ha")

    st.markdown("---")

    g1, g2 = st.columns(2)
    with g1:
        st.caption("📈 **Indikator Capaian Rendemen**")
        fig_gauge = go.Figure(go.Indicator(
            mode="gauge+number",
            value=rendemen_val,
            number={"suffix": " %", "font": {"size": 24, "color": "#0d5c3a"}},
            gauge={
                "axis": {"range": [0, 20]},
                "bar": {"color": "#0d5c3a"},
                "steps": [
                    {"range": [0, 7.5], "color": "#fecdd3"},
                    {"range": [7.5, 10.0], "color": "#fde68a"},
                    {"range": [10.0, 20.0], "color": "#a7f3d0"}
                ],
                "threshold": {"line": {"color": "#15803d", "width": 3}, "value": 7.7}
            }
        ))
        fig_gauge.update_layout(height=260, margin=dict(l=15, r=15, t=25, b=15), paper_bgcolor="white", autosize=True)
        st.plotly_chart(fig_gauge, use_container_width=True, config={'responsive': True})

    with g2:
        st.caption("📊 **Perbandingan Standard Kematangan**")
        chart_data = pd.DataFrame({
            "Nilai Aktual": [brix, pol, purity, rendemen_val],
            "Standard Minimal": [18.0, 15.0, 80.0, 7.5]
        }, index=["% Brix", "% Pol", "Purity (%)", "Rendemen (%)"])
        st.bar_chart(chart_data, height=260, use_container_width=True)


# =========================================================
# TABEL MONITORING KESIAPAN TEBANG (2 STATUS: HIJAU & MERAH)
# =========================================================

rows_html = ""
for item in st.session_state.daftar_prioritas:
    badge_class = "status-badge-green" if item["status_code"] == "siap" else "status-badge-red"
    rows_html += f"""
    <tr data-status="{item['status_code']}">
        <td class="val-bold">{item['id']}</td>
        <td>{item['varietas_kat']}</td>
        <td>{item['umur']}</td>
        <td>{item['brix']}</td>
        <td>{item['pol']}</td>
        <td class="val-bold">{item['purity']}</td>
        <td class="val-rendemen">{item['rendemen']}</td>
        <td style="text-align:center;"><span class="{badge_class}">{item['status_label']}</span></td>
        <td style="text-align:right;"><button class="btn-delete" onclick="deleteRow(this)">🗑️</button></td>
    </tr>
    """

html_table_code = f"""
<!DOCTYPE html>
<html>
<head>
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<style>
    body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; margin: 0; padding: 0; background: transparent; }}
    .card-table-container {{ background: white; padding: 16px; border-radius: 16px; border: 1px solid #e2e8f0; box-shadow: 0 4px 15px rgba(15,23,42,0.04); overflow-x: auto; }}
    .table-custom {{ width: 100%; border-collapse: separate; border-spacing: 0; font-size: 12px; min-width: 750px; }}
    .table-custom th {{ color: #475569; font-weight: 700; font-size: 11px; border-bottom: 2px solid #e2e8f0; padding: 12px 10px; background-color: #f8fafc; text-align: left; white-space: nowrap; }}
    .table-custom td {{ padding: 12px 10px; border-bottom: 1px solid #f1f5f9; color: #64748b; vertical-align: middle; white-space: nowrap; }}
    .table-custom tbody tr:hover {{ background-color: #f0fdf4; }}
    .val-bold {{ font-weight: 700; color: #0f172a; }}
    .val-rendemen {{ color: #059669; font-weight: 700; }}
    .status-badge-green {{ background-color: #dcfce7; color: #166534; font-size: 10px; font-weight: 700; padding: 6px 12px; border-radius: 20px; border: 1px solid #bbf7d0; display: inline-block; }}
    .status-badge-red {{ background-color: #ffe4e6; color: #9f1239; font-size: 10px; font-weight: 700; padding: 6px 12px; border-radius: 20px; border: 1px solid #fecdd3; display: inline-block; }}
    .btn-export {{ background-color: #15803d; color: white; font-size: 12px; font-weight: 600; border-radius: 9px; border: none; padding: 8px 12px; cursor: pointer; transition: 0.2s; }}
    .btn-export:hover {{ background-color: #166534; }}
    .btn-delete {{ color: #94a3b8; border: none; background: transparent; cursor: pointer; font-size: 15px; transition: 0.2s; }}
    .btn-delete:hover {{ color: #ef4444; transform: scale(1.1); }}
    #statusFilter {{ padding: 8px 10px; border-radius: 9px; border: 1px solid #cbd5e1; font-size: 12px; color: #334155; background: white; }}
</style>
</head>
<body>
<div class="card-table-container">
    <div style="display:flex; justify-content:space-between; align-items:center; gap:12px; flex-wrap:wrap; margin-bottom:16px;">
        <div>
            <h3 style="margin:0; font-size:16px; font-weight:700; color:#1e293b;">📑 Tabel Monitoring Kesiapan Tebang Petak Kebun</h3>
            <small style="color:#64748b; font-size:11px;">Rekapitulasi status hasil prediksi untuk perencanaan tebang-angkut (RTA)</small>
        </div>
        <div style="display:flex; gap:8px; align-items:center; flex-wrap:wrap;">
            <select id="statusFilter" onchange="filterTable()">
                <option value="all">Semua Status</option>
                <option value="siap">Siap Tebang</option>
                <option value="belum">Belum Siap Tebang</option>
            </select>
            <button class="btn-export" onclick="exportCSV()">📊 Export CSV</button>
        </div>
    </div>
    <table class="table-custom" id="priorityTable">
        <thead>
            <tr>
                <th>ID PETAK</th>
                <th>VARIETAS & KAT</th>
                <th>UMUR</th>
                <th>% BRIX</th>
                <th>% POL</th>
                <th>PURITY (%)</th>
                <th>PRED. RENDEMEN</th>
                <th style="text-align:center;">STATUS KESIAPAN</th>
                <th style="text-align:right;">AKSI</th>
            </tr>
        </thead>
        <tbody>
            {rows_html}
        </tbody>
    </table>
</div>
<script>
    function filterTable() {{
        const filter = document.getElementById("statusFilter").value;
        const rows = document.querySelectorAll("#priorityTable tbody tr");
        rows.forEach(row => {{
            if (filter === "all" || row.getAttribute("data-status") === filter) {{
                row.style.display = "";
            }} else {{
                row.style.display = "none";
            }}
        }});
    }}
    function deleteRow(btn) {{
        if (confirm("Apakah Anda yakin ingin menghapus baris petak ini?")) {{
            btn.closest("tr").remove();
        }}
    }}
    function exportCSV() {{
        let csv = [];
        const rows = document.querySelectorAll("#priorityTable tr");
        for (let i = 0; i < rows.length; i++) {{
            let row = [], cols = rows[i].querySelectorAll("td, th");
            for (let j = 0; j < cols.length - 1; j++) {{
                row.push('"' + cols[j].innerText.trim() + '"');
            }}
            csv.push(row.join(","));
        }}
        let csvFile = new Blob([csv.join("\\n")], {{type: "text/csv"}});
        let downloadLink = document.createElement("a");
        downloadLink.download = "Tabel_Kesiapan_Tebang.csv";
        downloadLink.href = window.URL.createObjectURL(csvFile);
        downloadLink.click();
    }}
</script>
</body>
</html>
"""

st.markdown("---")
components.html(html_table_code, height=480, scrolling=True)

