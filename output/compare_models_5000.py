
from pathlib import Path
from time import perf_counter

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
    classification_report,
)

from catboost import CatBoostClassifier
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


# ==================================================
# 1. CONFIGURATION
# ==================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

RANDOM_STATE = 42
TRAIN_SAMPLE_SIZE = 5000


# ==================================================
# 2. LOAD AND SPLIT DATA
# ==================================================
print("Memuat dataset...")

df = pd.read_csv(DATA_PATH, sep=";")
df = df.drop_duplicates().copy()

X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isna().any():
    raise ValueError("Target y memiliki nilai yang tidak dikenali.")

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y,
)

# Sampel training yang sama untuk semua model
X_train_small, _, y_train_small, _ = train_test_split(
    X_train,
    y_train,
    train_size=TRAIN_SAMPLE_SIZE,
    random_state=RANDOM_STATE,
    stratify=y_train,
)

X_train_small = X_train_small.copy()
X_test = X_test.copy()

print("\n========== DATASET ==========")
print(f"Total data       : {len(df)}")
print(f"Training samples : {len(X_train_small)}")
print(f"Testing samples  : {len(X_test)}")
print(f"Jumlah fitur     : {X_train_small.shape[1]}")
print(f"Positive training: {int(y_train_small.sum())}")
print(f"Positive testing : {int(y_test.sum())}")
print("Kolom duration   : Dihapus untuk menghindari data leakage")


# ==================================================
# 3. IDENTIFY FEATURE TYPES
# ==================================================
numeric_cols = X_train_small.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in X_train_small.columns
    if col not in numeric_cols
]

# Persiapan data kategori untuk CatBoost dan TabPFN
X_cb_train = X_train_small.copy()
X_cb_test = X_test.copy()

X_tp_train = X_train_small.copy()
X_tp_test = X_test.copy()

for col in categorical_cols:
    for data in [X_cb_train, X_cb_test, X_tp_train, X_tp_test]:
        data[col] = data[col].fillna("MISSING").astype(str)


# ==================================================
# 4. LOGISTIC REGRESSION
# ==================================================
numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])

preprocessor = ColumnTransformer([
    ("numeric", numeric_pipeline, numeric_cols),
    ("categorical", categorical_pipeline, categorical_cols),
])

lr_model = Pipeline([
    ("preprocessor", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=RANDOM_STATE,
    )),
])


# ==================================================
# 5. CATBOOST
# ==================================================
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


# ==================================================
# 6. TABPFN 3.5 FAST
# ==================================================
tp_model = TabPFNClassifier.create_default_for_version(
    ModelVersion.V3_5_FAST,
    device="cpu",
    n_estimators=1,
    random_state=RANDOM_STATE,
)


# ==================================================
# 7. TRAIN AND EVALUATE
# ==================================================
models = [
    {
        "name": "LogisticRegression_balanced",
        "model": lr_model,
        "X_train": X_train_small,
        "X_test": X_test,
    },
    {
        "name": "CatBoost_Balanced",
        "model": cb_model,
        "X_train": X_cb_train,
        "X_test": X_cb_test,
    },
    {
        "name": "TabPFN_3.5_Fast",
        "model": tp_model,
        "X_train": X_tp_train,
        "X_test": X_tp_test,
    },
]

all_results = []
all_predictions = []

for item in models:
    name = item["name"]
    model = item["model"]
    Xtr = item["X_train"]
    Xte = item["X_test"]

    print("\n" + "=" * 55)
    print(f"MODEL: {name}")
    print("=" * 55)

    # Training
    start = perf_counter()

    if name == "CatBoost_Balanced":
        model.fit(
            Xtr,
            y_train_small,
            cat_features=categorical_cols,
        )
    else:
        model.fit(Xtr, y_train_small)

    training_time = perf_counter() - start

    # Inference
    start = perf_counter()
    probabilities = model.predict_proba(Xte)[:, 1]
    inference_time = perf_counter() - start

    # Threshold 0.5 untuk klasifikasi
    predictions = (probabilities >= 0.5).astype(int)

    # Metrics
    metrics = {
        "Model": name,
        "Training Samples": len(Xtr),
        "Testing Samples": len(Xte),
        "Threshold": 0.5,
        "Accuracy": accuracy_score(y_test, predictions),
        "Precision": precision_score(
            y_test, predictions, zero_division=0
        ),
        "Recall": recall_score(
            y_test, predictions, zero_division=0
        ),
        "F1-score": f1_score(
            y_test, predictions, zero_division=0
        ),
        "ROC-AUC": roc_auc_score(y_test, probabilities),
        "PR-AUC": average_precision_score(
            y_test, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_test, probabilities
        ),
        "Training Time (s)": training_time,
        "Inference Time (s)": inference_time,
    }

    all_results.append(metrics)

    # Simpan prediksi agar bisa dianalisis lebih lanjut
    for i, (actual, predicted, probability) in enumerate(
        zip(y_test.to_numpy(), predictions, probabilities)
    ):
        all_predictions.append({
            "Model": name,
            "Test Index": i,
            "Actual": int(actual),
            "Predicted": int(predicted),
            "Probability": float(probability),
        })

    print(f"Accuracy   : {metrics['Accuracy']:.4f}")
    print(f"Precision  : {metrics['Precision']:.4f}")
    print(f"Recall     : {metrics['Recall']:.4f}")
    print(f"F1-score   : {metrics['F1-score']:.4f}")
    print(f"ROC-AUC    : {metrics['ROC-AUC']:.4f}")
    print(f"PR-AUC     : {metrics['PR-AUC']:.4f}")
    print(f"Brier Score: {metrics['Brier Score']:.4f}")
    print(f"Training   : {training_time:.2f} seconds")
    print(f"Inference  : {inference_time:.2f} seconds")

    print("\nConfusion Matrix:")
    print(confusion_matrix(y_test, predictions))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["No Subscription", "Subscription"],
        zero_division=0,
    ))


# ==================================================
# 8. SAVE RESULTS
# ==================================================
results_df = pd.DataFrame(all_results)

metrics_path = RESULTS_DIR / "comparison_models_5000.csv"
predictions_path = RESULTS_DIR / "comparison_predictions_5000.csv"

results_df.to_csv(metrics_path, index=False)
pd.DataFrame(all_predictions).to_csv(
    predictions_path, index=False
)

print("\n" + "=" * 70)
print("FINAL MODEL COMPARISON — 5000 TRAINING SAMPLES")
print("=" * 70)
print(results_df.round(4).to_string(index=False))

print(f"\nMetrik tersimpan   : {metrics_path}")
print(f"Prediksi tersimpan : {predictions_path}")
print("\nSemua model selesai dijalankan.")
