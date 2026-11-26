
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    classification_report,
)

from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


# ==================================================
# 1. KONFIGURASI
# ==================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_SAMPLE_SIZE = 5000


# ==================================================
# 2. LOAD DATA
# ==================================================
df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().copy()

# Prediksi sebelum panggilan telepon.
# Kolom duration dihapus untuk menghindari data leakage.
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Ambil 5.000 baris dari training set.
# Test set tetap lengkap dan tidak digunakan saat training.
X_train_sample, _, y_train_sample, _ = train_test_split(
    X_train,
    y_train,
    train_size=TRAIN_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

# Salin agar perubahan tidak memengaruhi data asli.
X_train_sample = X_train_sample.copy()
X_test_final = X_test.copy()

# Pastikan fitur kategorikal berupa string.
cat_cols = X_train_sample.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

for col in cat_cols:
    X_train_sample[col] = (
        X_train_sample[col].fillna("MISSING").astype(str)
    )
    X_test_final[col] = (
        X_test_final[col].fillna("MISSING").astype(str)
    )


# ==================================================
# 3. INFORMASI DATA
# ==================================================
print("=" * 55)
print("EKSPERIMEN TABPFN 3.5-FAST")
print("=" * 55)
print("TabPFN version:", __import__("tabpfn").__version__)
print("PyTorch version:", torch.__version__)
print("CUDA tersedia:", torch.cuda.is_available())
print("Jumlah fitur:", X_train_sample.shape[1])
print("Training digunakan:", X_train_sample.shape)
print("Testing lengkap:", X_test_final.shape)
print("Jumlah kelas positif training:", int(y_train_sample.sum()))
print("Jumlah kelas positif testing:", int(y_test.sum()))
print("Kolom duration digunakan:", False)


# ==================================================
# 4. INISIALISASI MODEL
# ==================================================
model = TabPFNClassifier.create_default_for_version(
    ModelVersion.V3_5_FAST,
    device="cpu",
    n_estimators=1,
    random_state=RANDOM_STATE,
)


# ==================================================
# 5. FIT MODEL
# ==================================================
print("\nMemulai training TabPFN 3.5-Fast...")

start_train = perf_counter()
model.fit(X_train_sample, y_train_sample)
train_seconds = perf_counter() - start_train

print(f"Training selesai: {train_seconds:.2f} detik")


# ==================================================
# 6. PREDIKSI SELURUH TEST SET
# ==================================================
print("\nMemulai prediksi pada seluruh test set...")

start_inference = perf_counter()
y_prob = model.predict_proba(X_test_final)[:, 1]
inference_seconds = perf_counter() - start_inference

# Threshold standar untuk evaluasi awal.
y_pred = (y_prob >= 0.5).astype(int)


# ==================================================
# 7. EVALUASI
# ==================================================
metrics = {
    "Model": "TabPFN_3.5_Fast_CPU_5000",
    "Training samples": len(X_train_sample),
    "Testing samples": len(X_test_final),
    "Features": X_train_sample.shape[1],
    "Threshold": 0.5,
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(
        y_test, y_pred, zero_division=0
    ),
    "Recall": recall_score(
        y_test, y_pred, zero_division=0
    ),
    "F1-score": f1_score(
        y_test, y_pred, zero_division=0
    ),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "PR-AUC": average_precision_score(y_test, y_prob),
    "Brier Score": brier_score_loss(y_test, y_prob),
    "Training Time (s)": train_seconds,
    "Inference Time (s)": inference_seconds,
}

print("\n===== HASIL EKSPERIMEN TABPFN =====")
for name, value in metrics.items():
    if isinstance(value, (int, float)):
        print(f"{name:22s}: {value:.4f}")
    else:
        print(f"{name:22s}: {value}")

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        y_pred,
        target_names=["no", "yes"],
        zero_division=0,
    )
)


# ==================================================
# 8. SIMPAN HASIL METRIK DAN PREDIKSI
# ==================================================
metrics_path = OUTPUT_DIR / "tabpfn_fast_final_metrics.csv"
predictions_path = OUTPUT_DIR / "tabpfn_fast_final_predictions.csv"

pd.DataFrame([metrics]).to_csv(metrics_path, index=False)

pd.DataFrame({
    "y_true": y_test.to_numpy(),
    "y_probability": y_prob,
    "y_pred": y_pred,
}).to_csv(predictions_path, index=False)

print("\nHasil metrik:", metrics_path)
print("Hasil prediksi:", predictions_path)
print("\nEksperimen TabPFN selesai.")
