
from pathlib import Path
from time import perf_counter

import pandas as pd
from catboost import CatBoostClassifier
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

# 1. Load dataset
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().copy()

# Prediksi sebelum panggilan telepon: duration dihapus
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

# 2. Train-test split yang sama dengan Logistic Regression
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 3. Identifikasi kolom kategorikal
cat_cols = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

X_train = X_train.copy()
X_test = X_test.copy()

for col in cat_cols:
    X_train[col] = X_train[col].fillna("MISSING").astype(str)
    X_test[col] = X_test[col].fillna("MISSING").astype(str)

# 4. Model CatBoost
model = CatBoostClassifier(
    iterations=800,
    depth=6,
    learning_rate=0.05,
    loss_function="Logloss",
    eval_metric="AUC",
    random_seed=42,
    verbose=100,
    allow_writing_files=False,
    thread_count=4,
    auto_class_weights="Balanced",
)

print("Melatih CatBoost...")
print("Jumlah fitur:", X.shape[1])
print("Kolom duration digunakan:", "duration" in X.columns)

start_train = perf_counter()
model.fit(
    X_train,
    y_train,
    cat_features=cat_cols,
)
train_seconds = perf_counter() - start_train

# 5. Prediksi dan evaluasi
start_inference = perf_counter()
y_prob = model.predict_proba(X_test)[:, 1]
inference_seconds = perf_counter() - start_inference

# Ambang prediksi awal 0.5
y_pred = (y_prob >= 0.5).astype(int)

metrics = {
    "Model": "CatBoost_Balanced",
    "Accuracy": accuracy_score(y_test, y_pred),
    "Precision": precision_score(y_test, y_pred, zero_division=0),
    "Recall": recall_score(y_test, y_pred, zero_division=0),
    "F1-score": f1_score(y_test, y_pred, zero_division=0),
    "ROC-AUC": roc_auc_score(y_test, y_prob),
    "PR-AUC": average_precision_score(y_test, y_prob),
    "Brier Score": brier_score_loss(y_test, y_prob),
    "Training Time (s)": train_seconds,
    "Inference Time (s)": inference_seconds,
}

print("\n===== HASIL EVALUASI CATBOOST =====")
for name, value in metrics.items():
    if isinstance(value, (int, float)):
        print(f"{name:20s}: {value:.4f}")
    else:
        print(f"{name:20s}: {value}")

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=["no", "yes"],
    zero_division=0,
))

print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred))

results_path = OUTPUT_DIR / "catboost_metrics.csv"
pd.DataFrame([metrics]).to_csv(results_path, index=False)
print(f"\nHasil disimpan ke: {results_path}")
