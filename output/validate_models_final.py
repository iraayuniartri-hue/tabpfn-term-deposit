
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
)

from catboost import CatBoostClassifier
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


# =========================================================
# 1. CONFIGURATION
# =========================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
RESULTS_DIR = PROJECT_DIR / "results"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_SAMPLE_SIZE = 5000

# Threshold dipilih dari validation set saja.
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# =========================================================
# 2. LOAD DATA
# =========================================================
print("=" * 70)
print("MEMUAT DATASET BANK MARKETING")
print("=" * 70)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}\n"
        "Pastikan bank-full.csv berada di folder data."
    )

df = pd.read_csv(DATA_PATH, sep=";")
df = df.drop_duplicates().copy()

if "y" not in df.columns:
    raise ValueError("Kolom target 'y' tidak ditemukan.")

if "duration" in df.columns:
    df = df.drop(columns=["duration"])

y = df["y"].map({"no": 0, "yes": 1}).astype(int)
X = df.drop(columns=["y"])

print(f"Jumlah data setelah menghapus duplikat: {len(df)}")
print(f"Jumlah fitur: {X.shape[1]}")
print(f"Jumlah target positif: {int(y.sum())}")
print(f"Jumlah target negatif: {int((y == 0).sum())}")
print("Kolom duration dihapus: ya")


# =========================================================
# 3. TRAIN / VALIDATION / TEST SPLIT
# =========================================================
# Test set dipisahkan terlebih dahulu dan tidak digunakan
# untuk memilih threshold.

X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# 20% dari development set digunakan untuk validation.
X_train_pool, X_val, y_train_pool, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y_dev,
)

# Gunakan 5000 baris training yang sama untuk ketiga model.
if len(X_train_pool) < TRAIN_SAMPLE_SIZE:
    raise ValueError("Data training tidak cukup untuk 5000 sampel.")

X_train, _, y_train, _ = train_test_split(
    X_train_pool,
    y_train_pool,
    train_size=TRAIN_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train_pool,
)

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

y_train = y_train.astype(int)
y_val = y_val.astype(int)
y_test = y_test.astype(int)

print("\n" + "=" * 70)
print("DATA SPLIT")
print("=" * 70)
print(f"Training   : {len(X_train)}")
print(f"Validation : {len(X_val)}")
print(f"Testing    : {len(X_test)}")
print(f"Positif training   : {int(y_train.sum())}")
print(f"Positif validation : {int(y_val.sum())}")
print(f"Positif testing    : {int(y_test.sum())}")


# =========================================================
# 4. IDENTIFY FEATURE TYPES
# =========================================================
numeric_cols = X_train.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in X_train.columns
    if col not in numeric_cols
]

print(f"\nFitur numerik     : {len(numeric_cols)}")
print(f"Fitur kategorikal : {len(categorical_cols)}")


def prepare_categorical(train, validation, test):
    """Menyeragamkan fitur kategorikal menjadi string."""
    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    for col in categorical_cols:
        train[col] = train[col].fillna("MISSING").astype(str)
        validation[col] = (
            validation[col].fillna("MISSING").astype(str)
        )
        test[col] = test[col].fillna("MISSING").astype(str)

    return train, validation, test


X_cb_train, X_cb_val, X_cb_test = prepare_categorical(
    X_train, X_val, X_test
)

X_tp_train, X_tp_val, X_tp_test = prepare_categorical(
    X_train, X_val, X_test
)


# =========================================================
# 5. LOGISTIC REGRESSION PIPELINE
# =========================================================
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    (
        "imputer",
        SimpleImputer(strategy="most_frequent"),
    ),
    (
        "encoder",
        OneHotEncoder(handle_unknown="ignore"),
    ),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols),
])

lr_model = Pipeline([
    ("preprocessor", preprocessor),
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
    ),
])


# =========================================================
# 6. CATBOOST
# =========================================================
cb_model = CatBoostClassifier(
    iterations=800,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=RANDOM_STATE,
    verbose=False,
    allow_writing_files=False,
    thread_count=4,
    auto_class_weights="Balanced",
)


# =========================================================
# 7. TABPFN 3.5 FAST
# =========================================================
tp_model = TabPFNClassifier.create_default_for_version(
    ModelVersion.V3_5_FAST,
    device="cpu",
    n_estimators=1,
    random_state=RANDOM_STATE,
)


# =========================================================
# 8. METRIC FUNCTION
# =========================================================
def calculate_metrics(y_true, probabilities, threshold):
    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    tn, fp, fn, tp = confusion_matrix(
        y_true,
        predictions,
        labels=[0, 1],
    ).ravel()

    return {
        "Threshold": float(threshold),
        "Accuracy": accuracy_score(y_true, predictions),
        "Precision": precision_score(
            y_true, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_true, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_true, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(
            y_true, probabilities
        ),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_true, probabilities
        ),
        "True Positive": int(tp),
        "False Positive": int(fp),
        "True Negative": int(tn),
        "False Negative": int(fn),
    }


# =========================================================
# 9. DEFINE MODELS
# =========================================================
models = [
    {
        "name": "LogisticRegression_balanced",
        "model": lr_model,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "catboost": False,
    },
    {
        "name": "CatBoost_Balanced",
        "model": cb_model,
        "X_train": X_cb_train,
        "X_val": X_cb_val,
        "X_test": X_cb_test,
        "catboost": True,
    },
    {
        "name": "TabPFN_3.5_Fast",
        "model": tp_model,
        "X_train": X_tp_train,
        "X_val": X_tp_val,
        "X_test": X_tp_test,
        "catboost": False,
    },
]


# =========================================================
# 10. TRAIN AND EVALUATE
# =========================================================
validation_results = []
final_results = []
prediction_results = []

for item in models:
    name = item["name"]
    model = item["model"]

    print("\n" + "=" * 70)
    print(f"MODEL: {name}")
    print("=" * 70)

    # ----- Training -----
    start = perf_counter()

    if item["catboost"]:
        model.fit(
            item["X_train"],
            y_train,
            cat_features=categorical_cols,
        )
    else:
        model.fit(item["X_train"], y_train)

    training_seconds = perf_counter() - start

    print(f"Waktu training: {training_seconds:.2f} detik")

    # ----- Validation prediction -----
    start = perf_counter()

    val_prob = model.predict_proba(
        item["X_val"]
    )[:, 1]

    validation_inference_seconds = (
        perf_counter() - start
    )

    # ----- Choose threshold using validation only -----
    candidates = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            y_val,
            val_prob,
            threshold,
        )
        metrics["Model"] = name
        candidates.append(metrics)

    val_df = pd.DataFrame(candidates)

    # Prioritaskan F1 tertinggi.
    # Jika F1 sama, pilih precision yang lebih tinggi.
    val_df = val_df.sort_values(
        ["F1-score", "Precision"],
        ascending=[False, False],
    )

    best = val_df.iloc[0]
    best_threshold = float(best["Threshold"])

    for row in candidates:
        row["Selected Threshold"] = best_threshold
        validation_results.append(row)

    print(f"Threshold terbaik : {best_threshold:.2f}")
    print(f"Validation F1     : {best['F1-score']:.4f}")
    print(f"Validation precision: {best['Precision']:.4f}")
    print(f"Validation recall : {best['Recall']:.4f}")

    # ----- Final test prediction -----
    # Test set tidak dipakai untuk memilih threshold.
    start = perf_counter()

    test_prob = model.predict_proba(
        item["X_test"]
    )[:, 1]

    test_inference_seconds = perf_counter() - start

    test_metrics = calculate_metrics(
        y_test,
        test_prob,
        best_threshold,
    )

    # Pastikan Selected Threshold ikut disimpan.
    test_metrics.update({
        "Model": name,
        "Selected Threshold": best_threshold,
        "Training Samples": len(X_train),
        "Validation Samples": len(X_val),
        "Testing Samples": len(X_test),
        "Training Time (s)": training_seconds,
        "Validation Inference Time (s)": (
            validation_inference_seconds
        ),
        "Test Inference Time (s)": test_inference_seconds,
        "Validation F1-score at selected threshold": (
            float(best["F1-score"])
        ),
    })

    final_results.append(test_metrics)

    test_predictions = (
        test_prob >= best_threshold
    ).astype(int)

    for idx, (actual, predicted, probability) in enumerate(
        zip(
            y_test.to_numpy(),
            test_predictions,
            test_prob,
        )
    ):
        prediction_results.append({
            "Model": name,
            "Test Index": idx,
            "Actual": int(actual),
            "Predicted": int(predicted),
            "Probability": float(probability),
            "Selected Threshold": best_threshold,
        })

    print("\nHASIL TEST SET")
    print(f"Accuracy   : {test_metrics['Accuracy']:.4f}")
    print(f"Precision  : {test_metrics['Precision']:.4f}")
    print(f"Recall     : {test_metrics['Recall']:.4f}")
    print(f"F1-score   : {test_metrics['F1-score']:.4f}")
    print(f"ROC-AUC    : {test_metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC     : {test_metrics['PR-AUC']:.4f}")
    print(f"Brier Score: {test_metrics['Brier Score']:.4f}")
    print(f"Test inference: {test_inference_seconds:.2f} detik")


# =========================================================
# 11. SAVE RESULTS
# =========================================================
validation_path = (
    RESULTS_DIR / "validation_thresholds_final.csv"
)

test_path = (
    RESULTS_DIR / "final_test_comparison.csv"
)

predictions_path = (
    RESULTS_DIR / "final_test_predictions.csv"
)

pd.DataFrame(validation_results).to_csv(
    validation_path,
    index=False,
)

final_df = pd.DataFrame(final_results)

# Simpan semua metrik sebelum mencetak tabel.
final_df.to_csv(test_path, index=False)

pd.DataFrame(prediction_results).to_csv(
    predictions_path,
    index=False,
)


# =========================================================
# 12. PRINT FINAL COMPARISON
# =========================================================
print("\n" + "=" * 100)
print("FINAL TEST COMPARISON")
print("=" * 100)

columns_to_show = [
    "Model",
    "Selected Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
    "Brier Score",
    "Training Time (s)",
    "Test Inference Time (s)",
]

print(
    final_df[columns_to_show]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 70)
print("SEMUA HASIL BERHASIL DISIMPAN")
print("=" * 70)
print(f"Threshold validation : {validation_path}")
print(f"Perbandingan test    : {test_path}")
print(f"Prediksi test        : {predictions_path}")
print("\nProses selesai.")
