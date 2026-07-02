ProjectSkripsi/
│
├── main.py                ← menjalankan seluruh proses
├── download_data.py       ← download otomatis dari NASA
├── preprocessing.py       ← NetCDF → CSV
├── train_model.py         ← training (sekali saja)
├── predict.py             ← prediksi data terbaru
│
├── model/
│   └── model_rf.pkl
│
├── data_mentah/
│   ├── chlor_a/
│   ├── sst/
│   └── kedalaman/
│
├── data_proses/
│
└── web                     ← menampilkan ke web menggunakan streamlit
    ├── app.py
    ├── hasil_prediksi_2025.csv
    └── indonesia_provinces.geojson


download_data.py
        │
        ▼
preprocessing.py
        │
        ▼
data_proses/
202301.csv
202302.csv
...
202606.csv
        │
        ▼
train_model.py
        │
        ▼
model/
model_xgboost.pkl
        │
        ▼
predict.py
        │
        ▼
hasil_prediksi.csv