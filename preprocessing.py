from test import path_simpan
from test import df_final
from test import nama_file_csv
from test import file_sst
from preprocessing import tanggal_str
import os
import re
import numpy as np
import pandas as pd
import xarray as xr

print("--- MEMULAI PROSES EKSTRAKSI DAN PENYELARASAN DATA SATELIT & BATIMETRI ---")

# 1. Konfigurasi Folder Sesuai Struktur 
folder_proses = "data_proses"
folder_kedalaman = os.path.join("data_mentah", "kedalaman")

os.makedirs(folder_proses, exist_ok=True)

file_batimetri = os.path.join(folder_kedalaman, "gebco_2026_n-3.0_s-8.0_w106.0_e116.0.nc")
ds_bathy = xr.open_dataset(file_batimetri)

def preprocess(file_sst, file_chl):

    print("\n--- MEMULAI PREPROCESSING ---")
    
    match_tanggal = re.search(
    r'(\d{8}_\d{8})',
    os.path.basename(file_sst)
)

    tanggal_str = match_tanggal.group(1)

    print(f"Memproses periode {tanggal_str}")

    # Buka dataset NetCDF
    ds_sst = xr.open_dataset(file_sst)
    ds_chl = xr.open_dataset(file_chl)
    
    # Potong (crop) data MODIS sesuai batas Laut Jawa
    # Lat: -3 sampai -8, Lon: 106 sampai 116
    ds_sst_crop = ds_sst.sel(lat=slice(-3, -8), lon=slice(106, 116))
    ds_chl_crop = ds_chl.sel(lat=slice(-3, -8), lon=slice(106, 116))
    
    # 4. PROSES INTI: Menyamakan Skala Peta (Regridding)
    # Memaksa grid GEBCO mengikuti grid MODIS
    ds_bathy_interp = ds_bathy.interp_like(ds_sst_crop)
    
    # 5. Konversi ke Pandas DataFrame
    df_sst = ds_sst_crop.to_dataframe().reset_index()
    df_chl = ds_chl_crop.to_dataframe().reset_index()
    df_bathy = ds_bathy_interp.to_dataframe().reset_index()
    
    # Pastikan nama kolom sesuai
    kolom_suhu = 'sst4' if 'sst4' in df_sst.columns else 'sst'
    
    # Gabungkan menjadi satu tabel berdasarkan kordinat Lat & Lon
    df = pd.merge(df_sst[['lat', 'lon', kolom_suhu]], df_chl[['lat', 'lon', 'chlor_a']], on=['lat', 'lon'], how='inner')
    df = pd.merge(df, df_bathy[['lat', 'lon', 'elevation']], on=['lat', 'lon'], how='inner')
    
    # Ubah nama kolom agar standar
    df.rename(columns={kolom_suhu: 'sst'}, inplace=True)
    
    # 6. Pembersihan Data (Tutupan Awan & Daratan)
    df = df.dropna(subset=['sst', 'chlor_a'])
    
    # Mengubah elevation GEBCO (negatif di laut) menjadi kedalaman (positif), lalu buang daratan
    df['kedalaman'] = df['elevation'] * -1
    df = df[df['kedalaman'] > 0]
    
    # 7. PENERAPAN LOGIKA HSI (GROUND TRUTH)
    
    # Kondisi SST
    kondisi_sst = [
        (df['sst'] >= 24.9) & (df['sst'] <= 27.12),
        ((df['sst'] >= 23.0) & (df['sst'] < 24.9)) | ((df['sst'] > 27.12) & (df['sst'] <= 28.0))
    ]
    df['skor_sst'] = np.select(kondisi_sst, [1, 0.5], default=0)
    
    # Kondisi Klorofil-a
    kondisi_chl = [
        (df['chlor_a'] >= 0.178) & (df['chlor_a'] <= 0.367),
        ((df['chlor_a'] >= 0.1) & (df['chlor_a'] < 0.178)) | ((df['chlor_a'] > 0.367) & (df['chlor_a'] <= 0.4))
    ]
    df['skor_chl'] = np.select(kondisi_chl, [1, 0.5], default=0)
    
    # Kondisi Kedalaman
    kondisi_kedalaman = [
        (df['kedalaman'] >= 12) & (df['kedalaman'] <= 100)
    ]
    df['skor_kedalaman'] = np.select(kondisi_kedalaman, [1], default=0)
    
    # Menghitung HSI Score
    df['hsi_score'] = (df['skor_sst'] + df['skor_chl']) * df['skor_kedalaman']
    
    # HSI Status (Biner: 1 Berpotensi, 0 Tidak Berpotensi)
    df['hsi_status'] = np.where(df['hsi_score'] >= 1.0, 1, 0)
    
    # 8. Menambahkan Kolom Waktu
    df['tahun'] = int(tanggal_str[:4])
    df['bulan'] = int(tanggal_str[4:6])
    
    # 9. Merapikan dan Menyimpan CSV
    kolom_final = ['lat', 'lon', 'sst', 'chlor_a', 'kedalaman', 'hsi_status', 'bulan', 'tahun']
    df_final = df[kolom_final]
    
    nama_file_csv = f"data_bersih_{tanggal_str}.csv"
    path_simpan = os.path.join(folder_proses, nama_file_csv)
    
    df_final.to_csv(path_simpan, index=False)

    print(f"CSV tersimpan : {nama_file_csv}")
    print(f"Jumlah data : {len(df_final)}")

    return path_simpan
