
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

SEED = 42
TRAIN_SAMPLE_SIZE = 5000
TEST_SIZE = 0.20
VALIDATION_SIZE = 0.20

THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# =========================================================
# 2. LOAD DATA
# =========================================================
print("=" * 75)
print("PAIRED EVALUATION: THREE MODELS, ONE TEST SET")
print("=" * 75)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, sep=";")
df = df.drop_duplicates().copy()

# Hindari target leakage: duration tidak digunakan.
if "duration" in df.columns:
    df = df.drop(columns=["duration"])

X = df.drop(columns=["y"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isna().any():
    raise ValueError("Target y mengandung nilai yang tidak valid.")

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in X.columns
    if col not in numeric_cols
]

print(f"Dataset       : {DATA_PATH}")
print(f"Total data    : {len(X)}")
print(f"Jumlah fitur  : {X.shape[1]}")
print(f"Numerik       : {len(numeric_cols)}")
print(f"Kategorikal   : {len(categorical_cols)}")
print(f"Random seed   : {SEED}")


# =========================================================
# 3. SPLIT DATA
# Test set dibuat satu kali dan dipakai oleh semua model.
# =========================================================
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y,
)

# Validation berasal dari data development, bukan test.
X_train_pool, X_val, y_train_pool, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=VALIDATION_SIZE,
    random_state=SEED,
    stratify=y_dev,
)

# Sampel training yang sama untuk ketiga model.
X_train, _, y_train, _ = train_test_split(
    X_train_pool,
    y_train_pool,
    train_size=TRAIN_SAMPLE_SIZE,
    random_state=SEED,
    stratify=y_train_pool,
)

X_train = X_train.copy()
X_val = X_val.copy()
X_test = X_test.copy()

y_train = y_train.astype(int)
y_val = y_val.astype(int)
y_test = y_test.astype(int)

print("\nDATA SPLIT")
print("-" * 50)
print(f"Training   : {len(X_train)}")
print(f"Validation : {len(X_val)}")
print(f"Test       : {len(X_test)}")
print(f"Positive training   : {int(y_train.sum())}")
print(f"Positive validation : {int(y_val.sum())}")
print(f"Positive test       : {int(y_test.sum())}")

# Simpan indeks untuk mendokumentasikan split.
split_df = pd.DataFrame({
    "row_index": (
        list(X_train.index)
        + list(X_val.index)
        + list(X_test.index)
    ),
    "split": (
        ["train"] * len(X_train)
        + ["validation"] * len(X_val)
        + ["test"] * len(X_test)
    ),
})

split_df.to_csv(
    RESULTS_DIR / "paired_split_indices.csv",
    index=False,
)


# =========================================================
# 4. PREPARE CATEGORICAL DATA
# =========================================================
def prepare_categorical(train, validation, test):
    train = train.copy()
    validation = validation.copy()
    test = test.copy()

    for col in categorical_cols:
        train[col] = (
            train[col].fillna("MISSING").astype(str)
        )
        validation[col] = (
            validation[col].fillna("MISSING").astype(str)
        )
        test[col] = (
            test[col].fillna("MISSING").astype(str)
        )

    return train, validation, test


X_cb_train, X_cb_val, X_cb_test = prepare_categorical(
    X_train, X_val, X_test
)

X_tp_train, X_tp_val, X_tp_test = prepare_categorical(
    X_train, X_val, X_test
)


# =========================================================
# 5. THRESHOLD SELECTION USING VALIDATION ONLY
# Tie-break: choose higher precision if F1 is tied.
# =========================================================
def calculate_metrics(y_true, probabilities, threshold):
    probabilities = np.asarray(probabilities)

    predictions = (
        probabilities >= threshold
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
        "ROC-AUC": roc_auc_score(y_true, probabilities),
        "PR-AUC": average_precision_score(
            y_true, probabilities
        ),
        "Brier Score": brier_score_loss(
            y_true, probabilities
        ),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    }


def choose_threshold(y_true, probabilities):
    candidates = []

    for threshold in THRESHOLDS:
        metrics = calculate_metrics(
            y_true, probabilities, threshold
        )

        candidates.append({
            "Threshold": float(threshold),
            "F1-score": metrics["F1-score"],
            "Precision": metrics["Precision"],
            "Recall": metrics["Recall"],
        })

    candidate_df = pd.DataFrame(candidates)

    # Sort deterministically by F1, then precision.
    candidate_df = candidate_df.sort_values(
        ["F1-score", "Precision", "Threshold"],
        ascending=[False, False, True],
        kind="mergesort",
    )

    return candidate_df.iloc[0]


# =========================================================
# 6. DEFINE THREE MODELS
# =========================================================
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
    (
        "classifier",
        LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=SEED,
        ),
    ),
])

cb_model = CatBoostClassifier(
    iterations=800,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=SEED,
    verbose=False,
    allow_writing_files=False,
    thread_count=4,
    auto_class_weights="Balanced",
)

tp_model = TabPFNClassifier.create_default_for_version(
    ModelVersion.V3_5_FAST,
    device="cpu",
    n_estimators=1,
    random_state=SEED,
)

models = [
    {
        "name": "LogisticRegression_balanced",
        "model": lr_model,
        "X_train": X_train,
        "X_val": X_val,
        "X_test": X_test,
        "is_catboost": False,
    },
    {
        "name": "CatBoost_Balanced",
        "model": cb_model,
        "X_train": X_cb_train,
        "X_val": X_cb_val,
        "X_test": X_cb_test,
        "is_catboost": True,
    },
    {
        "name": "TabPFN_3.5_Fast",
        "model": tp_model,
        "X_train": X_tp_train,
        "X_val": X_tp_val,
        "X_test": X_tp_test,
        "is_catboost": False,
    },
]


# =========================================================
# 7. TRAIN, SELECT THRESHOLD, EVALUATE SHARED TEST SET
# =========================================================
comparison_results = []
threshold_results = []
prediction_frames = []

for item in models:
    name = item["name"]
    model = item["model"]

    print("\n" + "=" * 75)
    print(f"MODEL: {name}")
    print("=" * 75)

    # A. Train model.
    start = perf_counter()

    if item["is_catboost"]:
        model.fit(
            item["X_train"],
            y_train,
            cat_features=categorical_cols,
        )
    else:
        model.fit(item["X_train"], y_train)

    training_seconds = perf_counter() - start

    # B. Select threshold using validation only.
    val_prob = model.predict_proba(
        item["X_val"]
    )[:, 1]

    best = choose_threshold(y_val, val_prob)
    threshold = float(best["Threshold"])

    threshold_results.append({
        "Model": name,
        "Selected Threshold": threshold,
        "Validation F1-score": float(best["F1-score"]),
        "Validation Precision": float(best["Precision"]),
        "Validation Recall": float(best["Recall"]),
    })

    # C. Evaluate on the same test rows for every model.
    start = perf_counter()

    test_prob = model.predict_proba(
        item["X_test"]
    )[:, 1]

    inference_seconds = perf_counter() - start

    metrics = calculate_metrics(
        y_test,
        test_prob,
        threshold,
    )

    comparison_results.append({
        "Model": name,
        "Training Samples": len(X_train),
        "Validation Samples": len(X_val),
        "Test Samples": len(X_test),
        "Selected Threshold": threshold,
        "Training Time (s)": training_seconds,
        "Test Inference Time (s)": inference_seconds,
        **{
            key: value
            for key, value in metrics.items()
            if key != "Threshold"
        },
    })

    prediction_frames.append(pd.DataFrame({
        "row_index": X_test.index,
        "y_true": y_test.to_numpy(),
        "probability": test_prob,
        "prediction": (test_prob >= threshold).astype(int),
        "model": name,
        "threshold": threshold,
    }))

    print(f"Selected threshold : {threshold:.2f}")
    print(f"Validation F1      : {best['F1-score']:.4f}")
    print(f"Test F1             : {metrics['F1-score']:.4f}")
    print(f"Test ROC-AUC        : {metrics['ROC-AUC']:.4f}")
    print(f"Test PR-AUC         : {metrics['PR-AUC']:.4f}")
    print(f"Training time       : {training_seconds:.2f}s")
    print(f"Test inference time : {inference_seconds:.2f}s")


# =========================================================
# 8. SAVE RESULTS
# =========================================================
comparison_df = pd.DataFrame(comparison_results)
threshold_df = pd.DataFrame(threshold_results)
predictions_df = pd.concat(
    prediction_frames,
    ignore_index=True,
)

# Ensure the primary metrics are easy to compare.
comparison_df = comparison_df.sort_values(
    "F1-score",
    ascending=False,
)

comparison_path = RESULTS_DIR / "paired_test_comparison.csv"
threshold_path = RESULTS_DIR / "paired_validation_thresholds.csv"
predictions_path = RESULTS_DIR / "paired_test_predictions.csv"

comparison_df.to_csv(comparison_path, index=False)
threshold_df.to_csv(threshold_path, index=False)
predictions_df.to_csv(predictions_path, index=False)


# =========================================================
# 9. PRINT FINAL REPORT
# =========================================================
print("\n" + "=" * 100)
print("VALIDATION-SELECTED THRESHOLDS")
print("=" * 100)

print(
    threshold_df.round(4).to_string(index=False)
)

print("\n" + "=" * 100)
print("PAIRED TEST-SET COMPARISON")
print("=" * 100)

display_columns = [
    "Model",
    "Selected Threshold",
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
    "Brier Score",
    "TN",
    "FP",
    "FN",
    "TP",
]

print(
    comparison_df[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\n" + "=" * 100)
print("EXPERIMENT DETAILS")
print("=" * 100)

print(f"Shared test rows : {len(X_test)}")
print(f"Shared test positives : {int(y_test.sum())}")
print(f"Shared test negatives : {int((y_test == 0).sum())}")
print(f"Training rows per model : {len(X_train)}")

print("\nSaved files:")
print(comparison_path)
print(threshold_path)
print(predictions_path)

print("\nPaired evaluation completed successfully.")
