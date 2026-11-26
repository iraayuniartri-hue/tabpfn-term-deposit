
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


# =========================================================
# 1. CONFIGURATION
# =========================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"

INPUT_PATH = RESULTS_DIR / "paired_test_predictions.csv"

OUTPUT_BOOTSTRAP = RESULTS_DIR / "paired_bootstrap_results.csv"
OUTPUT_SUMMARY = RESULTS_DIR / "paired_bootstrap_summary.csv"

N_BOOTSTRAP = 10_000
CONFIDENCE_LEVEL = 0.95
RANDOM_SEED = 42

TABPFN = "TabPFN_3.5_Fast"
LOGISTIC = "LogisticRegression_balanced"
CATBOOST = "CatBoost_Balanced"

MODEL_PAIRS = [
    (TABPFN, LOGISTIC),
    (TABPFN, CATBOOST),
]


# =========================================================
# 2. LOAD AND VALIDATE DATA
# =========================================================
print("=" * 75)
print("PAIRED BOOTSTRAP: F1-SCORE COMPARISON")
print("=" * 75)

if not INPUT_PATH.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {INPUT_PATH}\n"
        "Pastikan paired_evaluation.py sudah dijalankan."
    )

df = pd.read_csv(INPUT_PATH)

required_columns = {
    "row_index",
    "y_true",
    "prediction",
    "model",
}

missing_columns = required_columns - set(df.columns)

if missing_columns:
    raise ValueError(
        f"Kolom wajib tidak ditemukan: {missing_columns}"
    )

expected_models = {TABPFN, LOGISTIC, CATBOOST}
available_models = set(df["model"].unique())

if not expected_models.issubset(available_models):
    raise ValueError(
        "Model yang dibutuhkan tidak lengkap.\n"
        f"Ditemukan: {sorted(available_models)}"
    )

# Setiap model harus memiliki satu prediksi untuk setiap baris test.
if df.duplicated(["row_index", "model"]).any():
    raise ValueError(
        "Ada duplikasi kombinasi row_index dan model."
    )

# Bentuk matriks prediksi: satu baris per sampel test.
y_true_wide = df.pivot(
    index="row_index",
    columns="model",
    values="y_true",
)

pred_wide = df.pivot(
    index="row_index",
    columns="model",
    values="prediction",
)

y_true_wide = y_true_wide.sort_index()
pred_wide = pred_wide.sort_index()

if y_true_wide[list(expected_models)].isna().any().any():
    raise ValueError(
        "Ada sampel test yang tidak memiliki label untuk semua model."
    )

if pred_wide[list(expected_models)].isna().any().any():
    raise ValueError(
        "Ada prediksi yang hilang."
    )

# Pastikan label aktual identik untuk ketiga model.
if not (
    y_true_wide[TABPFN].equals(y_true_wide[LOGISTIC])
    and y_true_wide[TABPFN].equals(y_true_wide[CATBOOST])
):
    raise ValueError(
        "Label aktual berbeda antar-model. "
        "Bootstrap berpasangan tidak dapat dilanjutkan."
    )

y_true = y_true_wide[TABPFN].to_numpy(dtype=int)

predictions = {
    model: pred_wide[model].to_numpy(dtype=int)
    for model in [TABPFN, LOGISTIC, CATBOOST]
}

if not set(np.unique(y_true)).issubset({0, 1}):
    raise ValueError("Label aktual harus berupa 0 dan 1.")

for model, pred in predictions.items():
    if not set(np.unique(pred)).issubset({0, 1}):
        raise ValueError(
            f"Prediksi model {model} harus berupa 0 dan 1."
        )

n_samples = len(y_true)

if n_samples == 0:
    raise ValueError("Tidak ada sampel test.")

print(f"Input file       : {INPUT_PATH}")
print(f"Jumlah test rows : {n_samples}")
print(f"Jumlah positif   : {int(y_true.sum())}")
print(f"Jumlah negatif   : {int((y_true == 0).sum())}")
print(f"Bootstrap runs   : {N_BOOTSTRAP}")
print(f"Confidence level : {CONFIDENCE_LEVEL:.0%}")


# =========================================================
# 3. OBSERVED F1-SCORES
# =========================================================
observed_f1 = {
    model: f1_score(
        y_true,
        predictions[model],
        zero_division=0,
    )
    for model in predictions
}

print("\nOBSERVED TEST F1-SCORES")
print("-" * 50)

for model, score in observed_f1.items():
    print(f"{model:35s}: {score:.4f}")


# =========================================================
# 4. PAIRED BOOTSTRAP
# Resample row indices, preserving paired predictions.
# The same sampled rows are used for both models in each pair.
# =========================================================
rng = np.random.default_rng(RANDOM_SEED)

alpha = 1.0 - CONFIDENCE_LEVEL
lower_percentile = 100 * (alpha / 2)
upper_percentile = 100 * (1 - alpha / 2)

bootstrap_records = []
summary_records = []

for model_a, model_b in MODEL_PAIRS:
    print("\n" + "=" * 75)
    print(f"COMPARISON: {model_a} MINUS {model_b}")
    print("=" * 75)

    pred_a = predictions[model_a]
    pred_b = predictions[model_b]

    observed_a = observed_f1[model_a]
    observed_b = observed_f1[model_b]

    observed_difference = observed_a - observed_b

    bootstrap_differences = np.empty(N_BOOTSTRAP)

    for iteration in range(N_BOOTSTRAP):
        # Resample test-row positions with replacement.
        # Both models use exactly the same sampled positions.
        sampled_indices = rng.integers(
            low=0,
            high=n_samples,
            size=n_samples,
        )

        y_boot = y_true[sampled_indices]
        pred_a_boot = pred_a[sampled_indices]
        pred_b_boot = pred_b[sampled_indices]

        f1_a_boot = f1_score(
            y_boot,
            pred_a_boot,
            zero_division=0,
        )

        f1_b_boot = f1_score(
            y_boot,
            pred_b_boot,
            zero_division=0,
        )

        difference = f1_a_boot - f1_b_boot
        bootstrap_differences[iteration] = difference

        bootstrap_records.append({
            "Model A": model_a,
            "Model B": model_b,
            "Iteration": iteration + 1,
            "F1 Model A": f1_a_boot,
            "F1 Model B": f1_b_boot,
            "F1 Difference A minus B": difference,
        })

    ci_lower = np.percentile(
        bootstrap_differences,
        lower_percentile,
    )

    ci_upper = np.percentile(
        bootstrap_differences,
        upper_percentile,
    )

    bootstrap_mean = np.mean(bootstrap_differences)
    bootstrap_std = np.std(
        bootstrap_differences,
        ddof=1,
    )

    # Descriptive bootstrap proportion at or below zero.
    # This is NOT presented as a formal hypothesis-test p-value.
    proportion_le_zero = np.mean(
        bootstrap_differences <= 0
    )

    proportion_ge_zero = np.mean(
        bootstrap_differences >= 0
    )

    if ci_lower > 0:
        interpretation = (
            "CI berada di atas 0; mendukung F1 Model A lebih tinggi."
        )
    elif ci_upper < 0:
        interpretation = (
            "CI berada di bawah 0; mendukung F1 Model B lebih tinggi."
        )
    else:
        interpretation = (
            "CI mencakup 0; perbedaan belum meyakinkan pada CI ini."
        )

    summary_records.append({
        "Model A": model_a,
        "Model B": model_b,
        "F1 Model A": observed_a,
        "F1 Model B": observed_b,
        "Observed F1 Difference": observed_difference,
        "Bootstrap Mean Difference": bootstrap_mean,
        "Bootstrap SD Difference": bootstrap_std,
        "CI Level": CONFIDENCE_LEVEL,
        "CI Lower": ci_lower,
        "CI Upper": ci_upper,
        "Bootstrap Proportion Difference <= 0": proportion_le_zero,
        "Bootstrap Proportion Difference >= 0": proportion_ge_zero,
        "Bootstrap Iterations": N_BOOTSTRAP,
        "Interpretation": interpretation,
    })

    print(f"F1 Model A       : {observed_a:.4f}")
    print(f"F1 Model B       : {observed_b:.4f}")
    print(f"Observed diff.   : {observed_difference:.4f}")
    print(f"Bootstrap mean   : {bootstrap_mean:.4f}")
    print(f"Bootstrap SD     : {bootstrap_std:.4f}")
    print(
        f"{CONFIDENCE_LEVEL:.0%} CI            : "
        f"[{ci_lower:.4f}, {ci_upper:.4f}]"
    )
    print(f"Interpretation   : {interpretation}")


# =========================================================
# 5. SAVE RESULTS
# =========================================================
bootstrap_df = pd.DataFrame(bootstrap_records)
summary_df = pd.DataFrame(summary_records)

bootstrap_df.to_csv(
    OUTPUT_BOOTSTRAP,
    index=False,
)

summary_df.to_csv(
    OUTPUT_SUMMARY,
    index=False,
)


# =========================================================
# 6. FINAL REPORT
# =========================================================
print("\n" + "=" * 100)
print("PAIRED BOOTSTRAP SUMMARY")
print("=" * 100)

columns_to_display = [
    "Model A",
    "Model B",
    "F1 Model A",
    "F1 Model B",
    "Observed F1 Difference",
    "CI Lower",
    "CI Upper",
    "Interpretation",
]

print(
    summary_df[columns_to_display]
    .round(4)
    .to_string(index=False)
)

print("\nFiles saved:")
print(OUTPUT_BOOTSTRAP)
print(OUTPUT_SUMMARY)

print("\nPaired bootstrap completed successfully.")
