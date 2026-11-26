
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
)

# ==================================================
# 1. PATH
# ==================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]

PREDICTIONS_PATH = (
    PROJECT_DIR / "results" / "comparison_predictions_5000.csv"
)
RESULTS_DIR = PROJECT_DIR / "results"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

# Threshold untuk analisis eksplorasi
THRESHOLDS = [
    0.10, 0.15, 0.20, 0.25, 0.30,
    0.35, 0.40, 0.45, 0.50, 0.55,
    0.60, 0.65, 0.70, 0.75, 0.80,
    0.85, 0.90,
]

# ==================================================
# 2. LOAD PREDICTIONS
# ==================================================
if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {PREDICTIONS_PATH}"
    )

df = pd.read_csv(PREDICTIONS_PATH)

required_columns = {
    "Model", "Actual", "Probability"
}
if not required_columns.issubset(df.columns):
    raise ValueError(
        f"Kolom wajib: {required_columns}. "
        f"Kolom yang tersedia: {set(df.columns)}"
    )

all_results = []

# ==================================================
# 3. EVALUATE EACH THRESHOLD
# ==================================================
for model_name, group in df.groupby("Model", sort=False):
    y_true = group["Actual"].astype(int).to_numpy()
    probabilities = group["Probability"].to_numpy()

    print("\n" + "=" * 75)
    print(f"MODEL: {model_name}")
    print("=" * 75)

    for threshold in THRESHOLDS:
        y_pred = (probabilities >= threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        ).ravel()

        precision = precision_score(
            y_true, y_pred, zero_division=0
        )
        recall = recall_score(
            y_true, y_pred, zero_division=0
        )
        f1 = f1_score(
            y_true, y_pred, zero_division=0
        )
        accuracy = accuracy_score(y_true, y_pred)

        all_results.append({
            "Model": model_name,
            "Threshold": threshold,
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1-score": f1,
            "True Positive": tp,
            "False Positive": fp,
            "True Negative": tn,
            "False Negative": fn,
        })

    model_results = [
        row for row in all_results
        if row["Model"] == model_name
    ]

    result_df = pd.DataFrame(model_results)

    print(
        result_df[
            [
                "Threshold", "Accuracy", "Precision",
                "Recall", "F1-score", "True Positive",
                "False Positive", "False Negative",
            ]
        ].round(4).to_string(index=False)
    )

# ==================================================
# 4. SAVE RESULTS
# ==================================================
final_df = pd.DataFrame(all_results)

output_path = RESULTS_DIR / "threshold_analysis_5000.csv"
final_df.to_csv(output_path, index=False)

# Ringkasan threshold dengan F1 tertinggi per model.
# Ini eksplorasi pada test set, bukan pemilihan final.
best_f1 = (
    final_df.sort_values("F1-score", ascending=False)
    .groupby("Model", sort=False)
    .head(1)
    .sort_values("Model")
)

print("\n" + "=" * 75)
print("THRESHOLD DENGAN F1 TERTINGGI (EKSPLORASI TEST SET)")
print("=" * 75)
print(
    best_f1[
        ["Model", "Threshold", "Precision", "Recall", "F1-score"]
    ].round(4).to_string(index=False)
)

print(f"\nHasil lengkap tersimpan di: {output_path}")
