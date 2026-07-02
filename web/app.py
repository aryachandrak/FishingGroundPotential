import streamlit as st
import pandas as pd
import pydeck as pdk
import numpy as np
import json
import os

# Konfigurasi Halaman Web
st.set_page_config(page_title="Web ZPPI Kakap Merah", layout="wide")

st.title("Peta Interaktif Prediksi Daerah Penangkapan Ikan Kakap Merah 2025")
st.markdown("Sistem Pendukung Keputusan (SPK) berbasis Machine Learning (XGBoost) ini dibuat untuk merekomendasikan lokasi penangkapan ikan terbaik.")

# ========================
# FUNGSI UTILITAS
# ========================

def assign_color(prob):
    """
    Memetakan nilai probabilitas ke warna gradasi RGB.
    Merah Tua  : prob >= 0.7  (Sangat Tinggi)
    Oranye     : 0.5 <= prob < 0.7 (Tinggi)
    Kuning     : 0.3 <= prob < 0.5 (Sedang)
    Hijau      : prob < 0.3  (Rendah)
    """
    if prob >= 0.7:
        return [220, 38, 38, 200]   # Merah tua
    elif prob >= 0.5:
        return [245, 158, 11, 200]  # Oranye
    elif prob >= 0.3:
        return [250, 204, 21, 200]  # Kuning
    else:
        return [34, 197, 94, 200]   # Hijau

def get_label_potensi(prob):
    """Mengembalikan label tingkat potensi."""
    if prob >= 0.7:
        return "Sangat Tinggi"
    elif prob >= 0.5:
        return "Tinggi"
    elif prob >= 0.3:
        return "Sedang"
    else:
        return "Rendah"

# ========================
# LOAD DATA
# ========================

@st.cache_data
def load_data():
    df = pd.read_csv('hasil_prediksi_2025.csv')
    # Tambahkan kolom warna RGB
    colors = df['probabilitas'].apply(assign_color)
    df['color_r'] = colors.apply(lambda c: c[0])
    df['color_g'] = colors.apply(lambda c: c[1])
    df['color_b'] = colors.apply(lambda c: c[2])
    df['color_a'] = colors.apply(lambda c: c[3])
    # Tambahkan label potensi
    df['tingkat_potensi'] = df['probabilitas'].apply(get_label_potensi)
    return df

@st.cache_data
def load_geojson():
    """Memuat file GeoJSON pulau-pulau Indonesia untuk ditampilkan sebagai layer peta."""
    geojson_path = os.path.join(os.path.dirname(__file__), 'indonesia_provinces.geojson')
    with open(geojson_path, 'r') as f:
        return json.load(f)

try:
    df = load_data()
except FileNotFoundError:
    st.error("File 'hasil_prediksi_2025.csv' tidak ditemukan. Pastikan sudah diekspor dari model pelatihanmu.")
    st.stop()

try:
    geojson_indonesia = load_geojson()
except FileNotFoundError:
    geojson_indonesia = None
    st.warning("File 'indonesia_provinces.geojson' tidak ditemukan. Peta akan ditampilkan tanpa batas pulau.")

# ========================
# KAMUS NAMA BULAN
# ========================
nama_bulan = {
    1: "Januari", 2: "Februari", 3: "Maret", 4: "April",
    5: "Mei", 6: "Juni", 7: "Juli", 8: "Agustus",
    9: "September", 10: "Oktober", 11: "November", 12: "Desember"
}

# ========================
# SIDEBAR: NAVIGASI & LEGENDA
# ========================
st.sidebar.header("Panel Navigasi")
pilihan_bulan = st.sidebar.selectbox(
    "Pilih Bulan Prediksi (Tahun 2025):",
    options=list(nama_bulan.keys()),
    format_func=lambda x: nama_bulan[x]
)

# Legenda Warna Gradasi
st.sidebar.markdown("---")
st.sidebar.subheader("Legenda Warna Peta")
st.sidebar.markdown(
    """
    <div style="line-height: 2.2;">
        <span style="display:inline-block;width:18px;height:18px;background:#DC2626;border-radius:50%;vertical-align:middle;margin-right:8px;border:2px solid #fff;"></span>
        <b>Sangat Tinggi</b> (≥ 0.7)<br>
        <span style="display:inline-block;width:18px;height:18px;background:#F59E0B;border-radius:50%;vertical-align:middle;margin-right:8px;border:2px solid #fff;"></span>
        <b>Tinggi</b> (0.5 – 0.7)<br>
        <span style="display:inline-block;width:18px;height:18px;background:#FACC15;border-radius:50%;vertical-align:middle;margin-right:8px;border:2px solid #fff;"></span>
        <b>Sedang</b> (0.3 – 0.5)<br>
        <span style="display:inline-block;width:18px;height:18px;background:#22C55E;border-radius:50%;vertical-align:middle;margin-right:8px;border:2px solid #fff;"></span>
        <b>Rendah</b> (< 0.3)
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.markdown("---")
st.sidebar.caption("Klik titik pada peta untuk melihat detail. Gunakan link Google Maps di tabel untuk navigasi.")

# ========================
# FILTER DATA BULAN
# ========================
df_bulan = df[df['bulan'] == pilihan_bulan].copy()

if df_bulan.empty:
    st.warning(f"Data tidak tersedia untuk bulan {nama_bulan[pilihan_bulan]}. Hal ini umumnya diakibatkan oleh tebalnya tutupan awan muson pada citra satelit.")
else:
    # ========================
    # STATISTIK RINGKASAN
    # ========================
    st.subheader(f"Ringkasan Statistik — {nama_bulan[pilihan_bulan]} 2025")
    
    col1, col2, col3, col4 = st.columns(4)
    
    best_spot = df_bulan.loc[df_bulan['probabilitas'].idxmax()]
    
    col1.metric("Total Titik Observasi", f"{len(df_bulan):,}")
    col2.metric("Probabilitas Tertinggi", f"{df_bulan['probabilitas'].max():.2%}")
    col3.metric("Rata-rata Probabilitas", f"{df_bulan['probabilitas'].mean():.2%}")
    col4.metric("Rata-rata SST", f"{df_bulan['sst'].mean():.2f} °C")
    
    st.markdown("---")

    # ========================
    # PETA PROYEKSI DENGAN GRADASI WARNA
    # ========================
    st.subheader(f"Peta Proyeksi Daerah Penangkapan — {nama_bulan[pilihan_bulan]} 2025")

    # Cari TOP 10 Spot untuk bulan tersebut
    top_10 = df_bulan.nlargest(10, 'probabilitas').copy()

    # Susun daftar layer peta
    layers = []

    # Layer 0: Pulau-pulau Indonesia (GeoJSON polygon)
    if geojson_indonesia is not None:
        layer_pulau = pdk.Layer(
            'GeoJsonLayer',
            data=geojson_indonesia,
            get_fill_color=[45, 55, 72, 180],      # Abu-abu gelap untuk daratan
            get_line_color=[100, 116, 139, 220],    # Garis tepi abu-abu terang
            line_width_min_pixels=1,
            pickable=False,
            stroked=True,
            filled=True,
        )
        layers.append(layer_pulau)

    # Layer 1: Semua titik sebaran dengan gradasi warna berdasarkan probabilitas
    layer_sebaran = pdk.Layer(
        'ScatterplotLayer',
        data=df_bulan,
        get_position='[lon, lat]',
        get_color='[color_r, color_g, color_b, color_a]',
        get_radius=2500,
        pickable=True,
        auto_highlight=True,
    )
    layers.append(layer_sebaran)

    # Layer 2: Top 10 Spot Terbaik (Ukuran lebih besar, dengan border effect)
    layer_top10_glow = pdk.Layer(
        'ScatterplotLayer',
        data=top_10,
        get_position='[lon, lat]',
        get_color='[255, 255, 255, 80]',
        get_radius=8000,
        pickable=False,
    )
    layers.append(layer_top10_glow)

    layer_top10 = pdk.Layer(
        'ScatterplotLayer',
        data=top_10,
        get_position='[lon, lat]',
        get_color='[color_r, color_g, color_b, 255]',
        get_radius=5000,
        pickable=True,
        auto_highlight=True,
    )
    layers.append(layer_top10)

    # Mengatur Titik Tengah Peta secara otomatis
    view_state = pdk.ViewState(
        latitude=df_bulan['lat'].mean(),
        longitude=df_bulan['lon'].mean(),
        zoom=5.5,
        pitch=0
    )

    # Menampilkan Peta Interaktif di Web
    st.pydeck_chart(pdk.Deck(
        map_style='dark',
        initial_view_state=view_state,
        layers=layers,
        tooltip={
            "html": """
                <div style="font-family: Arial, sans-serif; padding: 4px;">
                    <b>Koordinat:</b> {lat}, {lon}<br>
                    <b>Probabilitas:</b> {probabilitas}<br>
                    <b>Tingkat Potensi:</b> {tingkat_potensi}<br>
                    <b>Kedalaman:</b> {kedalaman} m<br>
                    <b>SST:</b> {sst} °C<br>
                    <b>Klorofil-a:</b> {chlor_a} mg/m³
                </div>
            """,
            "style": {
                "backgroundColor": "#1e293b",
                "color": "#f1f5f9",
                "border": "1px solid #475569",
                "border-radius": "8px",
                "padding": "8px",
                "font-size": "13px"
            }
        }
    ))

    st.markdown("---")

    # ========================
    # TABEL TOP 10 DENGAN LINK GOOGLE MAPS
    # ========================
    st.subheader(f"Top 10 Spot Terbaik — {nama_bulan[pilihan_bulan]} 2025")
    st.caption("Klik link pada kolom **Google Maps** untuk membuka lokasi di peta Google Maps.")

    # Siapkan data tabel
    tabel_top10 = top_10[['lat', 'lon', 'probabilitas', 'tingkat_potensi', 'kedalaman', 'sst', 'chlor_a']].reset_index(drop=True)
    tabel_top10.index = tabel_top10.index + 1  # Mulai dari 1
    tabel_top10.index.name = "Rank"

    # Tambah kolom Google Maps URL
    tabel_top10['Google Maps'] = tabel_top10.apply(
        lambda row: f"https://www.google.com/maps?q={row['lat']},{row['lon']}", axis=1
    )

    # Format probabilitas jadi persen
    tabel_top10['probabilitas'] = tabel_top10['probabilitas'].apply(lambda x: f"{x:.2%}")

    # Rename kolom agar lebih rapi
    tabel_top10 = tabel_top10.rename(columns={
        'lat': 'Latitude',
        'lon': 'Longitude',
        'probabilitas': 'Probabilitas',
        'tingkat_potensi': 'Tingkat Potensi',
        'kedalaman': 'Kedalaman (m)',
        'sst': 'SST (°C)',
        'chlor_a': 'Klorofil-a (mg/m³)',
    })

    # Tampilkan tabel dengan kolom link
    st.dataframe(
        tabel_top10,
        column_config={
            "Google Maps": st.column_config.LinkColumn(
                "Google Maps",
                display_text="Buka Maps 🔗",
                help="Klik untuk membuka lokasi di Google Maps"
            )
        },
        use_container_width=True,
        height=420
    )