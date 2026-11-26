
from pathlib import Path
from time import perf_counter

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    brier_score_loss,
)

# 1. Load data
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
OUTPUT_DIR = PROJECT_DIR / "results"
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().copy()

# Prediksi sebelum panggilan: duration tidak digunakan
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

# 2. Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

# 3. Preprocessing
numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = X.select_dtypes(
    include=["object", "category", "str"]
).columns.tolist()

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

# 4. Model
model = Pipeline([
    ("preprocessing", preprocessor),
    ("classifier", LogisticRegression(
        max_iter=2000,
        class_weight="balanced",
        random_state=42,
    )),
])

print("Melatih Logistic Regression...")
start_train = perf_counter()
model.fit(X_train, y_train)
train_seconds = perf_counter() - start_train

# 5. Evaluation
start_inference = perf_counter()
y_prob = model.predict_proba(X_test)[:, 1]
inference_seconds = perf_counter() - start_inference

y_pred = (y_prob >= 0.5).astype(int)

metrics = {
    "Model": "LogisticRegression_balanced",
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

print("\n===== HASIL LOGISTIC REGRESSION =====")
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

results_path = OUTPUT_DIR / "logistic_regression_metrics.csv"
pd.DataFrame([metrics]).to_csv(results_path, index=False)
print(f"\nHasil disimpan ke: {results_path}")
