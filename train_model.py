import os
import glob
import joblib
import numpy as np
import pandas as pd

import matplotlib.pyplot as plt
import seaborn as sns

import xgboost as xgb

from sklearn.model_selection import RandomizedSearchCV
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    accuracy_score
)

print("=" * 60)
print("TRAINING MODEL XGBOOST")
print("=" * 60)

# ============================================================
# Membaca seluruh dataset hasil preprocessing
# ============================================================

folder_data = "data_proses"

files = glob.glob(os.path.join(folder_data, "*.csv"))

if len(files) == 0:
    raise Exception("Tidak ada file CSV pada folder data_proses")

print(f"Jumlah file ditemukan : {len(files)}")

df = pd.concat(
    [pd.read_csv(f) for f in files],
    ignore_index=True
)

print(f"Jumlah data : {len(df):,}")

# ============================================================
# Encoding Bulan (Siklik)
# ============================================================

df["bulan_sin"] = np.sin(2 * np.pi * df["bulan"] / 12)

df["bulan_cos"] = np.cos(2 * np.pi * df["bulan"] / 12)

# ============================================================
# Train-Test Split Berdasarkan Tahun
# ============================================================

df_train = df[df["tahun"] < 2025].copy()

df_test = df[df["tahun"] >= 2025].copy()

print(f"\nData Training : {len(df_train):,}")

print(f"Data Testing  : {len(df_test):,}")

# ============================================================
# Feature
# ============================================================

fitur = [

    "lat",

    "lon",

    "kedalaman",

    "sst",

    "chlor_a",

    "bulan_sin",

    "bulan_cos"

]

target = "hsi_status"

X_train = df_train[fitur]

y_train = df_train[target]

X_test = df_test[fitur]

y_test = df_test[target]

# ============================================================
# Menangani Data Imbalance
# ============================================================

rasio_bobot = np.sum(y_train == 0) / np.sum(y_train == 1)

print(f"\nScale Pos Weight : {rasio_bobot:.2f}")

# ============================================================
# Hyperparameter Search
# ============================================================

param_grid = {

    "max_depth": [3, 5, 7, 9],

    "learning_rate": [0.01, 0.05, 0.1, 0.2],

    "n_estimators": [100, 200, 300, 500],

    "subsample": [0.7, 0.8, 1.0],

    "colsample_bytree": [0.7, 0.8, 1.0],

    "gamma": [0, 0.1, 0.5, 1],

    "reg_lambda": [1, 10, 50, 100]

}

# ============================================================
# Model Dasar
# ============================================================

xgb_base = xgb.XGBClassifier(

    objective="binary:logistic",

    scale_pos_weight=rasio_bobot,

    random_state=42,

    eval_metric="logloss"

)

print("\nMemulai Randomized Search...")

random_search = RandomizedSearchCV(

    estimator=xgb_base,

    param_distributions=param_grid,

    n_iter=20,

    scoring="f1",

    cv=3,

    verbose=2,

    random_state=42,

    n_jobs=-1

)

random_search.fit(X_train, y_train)

best_model = random_search.best_estimator_

print("\nHyperparameter Terbaik")

print(random_search.best_params_)

# ============================================================
# Evaluasi
# ============================================================

print("\nMelakukan Prediksi...")

y_pred = best_model.predict(X_test)

print("\nAccuracy")

print(accuracy_score(y_test, y_pred))

print("\nClassification Report")

print(

    classification_report(

        y_test,

        y_pred,

        target_names=[

            "Tidak Berpotensi",

            "Berpotensi"

        ]

    )

)

# ============================================================
# Simpan Model
# ============================================================

os.makedirs("model", exist_ok=True)

joblib.dump(

    best_model,

    os.path.join(

        "model",

        "model_xgboost.pkl"

    )

)

print("\nModel berhasil disimpan")

print("model/model_xgboost.pkl")

# ============================================================
# Confusion Matrix
# ============================================================

cm = confusion_matrix(

    y_test,

    y_pred

)

plt.figure(figsize=(8,6))

sns.heatmap(

    cm,

    annot=True,

    fmt="d",

    cmap="Blues",

    xticklabels=[

        "Tidak",

        "Berpotensi"

    ],

    yticklabels=[

        "Tidak",

        "Berpotensi"

    ]

)

plt.title("Confusion Matrix")

plt.xlabel("Prediksi")

plt.ylabel("Aktual")

plt.tight_layout()

plt.savefig(

    "confusion_matrix_skripsi.png",

    dpi=300

)

plt.show()

# ============================================================
# Feature Importance
# ============================================================

importance = pd.DataFrame({

    "Feature": fitur,

    "Importance": best_model.feature_importances_

})

importance = importance.sort_values(

    by="Importance",

    ascending=True

)

plt.figure(figsize=(9,6))

bars = plt.barh(

    importance["Feature"],

    importance["Importance"]

)

for bar in bars:

    plt.text(

        bar.get_width()+0.002,

        bar.get_y()+bar.get_height()/2,

        f"{bar.get_width():.3f}",

        va="center"

    )

plt.title("Feature Importance")

plt.tight_layout()

plt.savefig(

    "feature_importance_skripsi.png",

    dpi=300

)

plt.show()

print("\nSELESAI")