
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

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
)

from catboost import CatBoostClassifier
from tabpfn import TabPFNClassifier
from tabpfn.constants import ModelVersion


# =====================================================
# 1. CONFIGURATION
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

SEEDS = [42, 21, 7]
TRAIN_SAMPLE_SIZE = 5000

# Threshold dipilih menggunakan validation set saja.
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)


# =====================================================
# 2. LOAD DATA
# =====================================================
print("=" * 75)
print("MULTI-SEED STABILITY EXPERIMENT")
print("=" * 75)

if not DATA_PATH.exists():
    raise FileNotFoundError(
        f"Dataset tidak ditemukan: {DATA_PATH}"
    )

df = pd.read_csv(DATA_PATH, sep=";")
df = df.drop_duplicates().copy()

if "duration" in df.columns:
    df = df.drop(columns=["duration"])

X = df.drop(columns=["y"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isna().any():
    raise ValueError("Target y mengandung nilai tidak valid.")

numeric_cols = X.select_dtypes(
    include=["number"]
).columns.tolist()

categorical_cols = [
    col for col in X.columns
    if col not in numeric_cols
]

print(f"Total data : {len(X)}")
print(f"Jumlah fitur: {X.shape[1]}")
print(f"Random seeds: {SEEDS}")
print(f"Training sample per eksperimen: {TRAIN_SAMPLE_SIZE}")


# =====================================================
# 3. METRIC FUNCTION
# =====================================================
def calculate_metrics(y_true, probabilities, threshold):
    predictions = (
        np.asarray(probabilities) >= threshold
    ).astype(int)

    return {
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
    }


# =====================================================
# 4. PREPARE CATEGORICAL FEATURES
# =====================================================
def prepare_categorical(train, validation, test):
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


# =====================================================
# 5. THRESHOLD SELECTION
# =====================================================
def select_threshold(y_true, probabilities):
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

    candidate_df = candidate_df.sort_values(
        ["F1-score", "Precision"],
        ascending=[False, False],
    )

    return candidate_df.iloc[0]


# =====================================================
# 6. EXPERIMENT LOOP
# =====================================================
all_results = []

for seed in SEEDS:
    print("\n" + "#" * 75)
    print(f"RANDOM SEED: {seed}")
    print("#" * 75)

    # Hold out the test set first.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )

    # Validation set is separated from development data.
    X_train_pool, X_val, y_train_pool, y_val = (
        train_test_split(
            X_dev,
            y_dev,
            test_size=0.20,
            random_state=seed,
            stratify=y_dev,
        )
    )

    # Select the same number of training rows for all models.
    X_train, _, y_train, _ = train_test_split(
        X_train_pool,
        y_train_pool,
        train_size=TRAIN_SAMPLE_SIZE,
        random_state=seed,
        stratify=y_train_pool,
    )

    X_train = X_train.copy()
    X_val = X_val.copy()
    X_test = X_test.copy()

    y_train = y_train.astype(int)
    y_val = y_val.astype(int)
    y_test = y_test.astype(int)

    print(
        f"Train={len(X_train)}, "
        f"Validation={len(X_val)}, "
        f"Test={len(X_test)}"
    )

    X_cb_train, X_cb_val, X_cb_test = prepare_categorical(
        X_train, X_val, X_test
    )

    X_tp_train, X_tp_val, X_tp_test = prepare_categorical(
        X_train, X_val, X_test
    )

    # ----- Logistic Regression -----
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
                random_state=seed,
            ),
        ),
    ])

    # ----- CatBoost -----
    cb_model = CatBoostClassifier(
        iterations=800,
        depth=6,
        learning_rate=0.05,
        loss_function="Logloss",
        eval_metric="AUC",
        random_seed=seed,
        verbose=False,
        allow_writing_files=False,
        thread_count=4,
        auto_class_weights="Balanced",
    )

    # ----- TabPFN -----
    tp_model = TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cpu",
        n_estimators=1,
        random_state=seed,
    )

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

    for item in models:
        model_name = item["name"]
        model = item["model"]

        print(f"\nTraining: {model_name}")

        # Train model.
        start = perf_counter()

        if item["catboost"]:
            model.fit(
                item["X_train"],
                y_train,
                cat_features=categorical_cols,
            )
        else:
            model.fit(item["X_train"], y_train)

        training_time = perf_counter() - start

        # Choose threshold on validation set.
        val_prob = model.predict_proba(
            item["X_val"]
        )[:, 1]

        best = select_threshold(y_val, val_prob)
        threshold = float(best["Threshold"])

        # Evaluate test set only after threshold selection.
        start = perf_counter()

        test_prob = model.predict_proba(
            item["X_test"]
        )[:, 1]

        inference_time = perf_counter() - start

        test_metrics = calculate_metrics(
            y_test,
            test_prob,
            threshold,
        )

        result = {
            "Seed": seed,
            "Model": model_name,
            "Selected Threshold": threshold,
            "Validation F1-score": float(best["F1-score"]),
            "Training Samples": len(X_train),
            "Validation Samples": len(X_val),
            "Test Samples": len(X_test),
            "Training Time (s)": training_time,
            "Test Inference Time (s)": inference_time,
            **test_metrics,
        }

        all_results.append(result)

        print(
            f"Threshold={threshold:.2f} | "
            f"Test F1={test_metrics['F1-score']:.4f} | "
            f"ROC-AUC={test_metrics['ROC-AUC']:.4f} | "
            f"PR-AUC={test_metrics['PR-AUC']:.4f}"
        )


# =====================================================
# 7. SAVE PER-SEED RESULTS
# =====================================================
results_df = pd.DataFrame(all_results)

per_seed_path = RESULTS_DIR / "stability_results_per_seed.csv"
results_df.to_csv(per_seed_path, index=False)


# =====================================================
# 8. AGGREGATE MEAN AND STANDARD DEVIATION
# =====================================================
metric_columns = [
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

summary = (
    results_df.groupby("Model")[metric_columns]
    .agg(["mean", "std"])
)

summary.columns = [
    f"{metric}_{stat}"
    for metric, stat in summary.columns
]

summary = summary.reset_index()

summary_path = RESULTS_DIR / "stability_results_summary.csv"
summary.to_csv(summary_path, index=False)


# =====================================================
# 9. F1-SCORE STABILITY PLOT
# =====================================================
fig, ax = plt.subplots(figsize=(10, 6))

for model_name in results_df["Model"].unique():
    subset = results_df[
        results_df["Model"] == model_name
    ].sort_values("Seed")

    ax.plot(
        subset["Seed"].astype(str),
        subset["F1-score"],
        marker="o",
        label=model_name,
    )

ax.set_title("F1-score Across Random Seeds")
ax.set_xlabel("Random Seed")
ax.set_ylabel("Test F1-score")
ax.set_ylim(0, 1)
ax.grid(alpha=0.25)
ax.legend(fontsize=8)

fig.tight_layout()

plot_path = FIGURES_DIR / "f1_stability_by_seed.png"

fig.savefig(
    plot_path,
    dpi=300,
    bbox_inches="tight",
)

plt.close(fig)


# =====================================================
# 10. PRINT SUMMARY
# =====================================================
print("\n" + "=" * 100)
print("RESULTS PER SEED")
print("=" * 100)

print(
    results_df[
        [
            "Seed",
            "Model",
            "Selected Threshold",
            "F1-score",
            "ROC-AUC",
            "PR-AUC",
            "Training Time (s)",
            "Test Inference Time (s)",
        ]
    ].round(4).to_string(index=False)
)

print("\n" + "=" * 100)
print("MEAN AND STANDARD DEVIATION ACROSS SEEDS")
print("=" * 100)

display_columns = [
    "Model",
    "F1-score_mean",
    "F1-score_std",
    "ROC-AUC_mean",
    "ROC-AUC_std",
    "PR-AUC_mean",
    "PR-AUC_std",
    "Brier Score_mean",
    "Brier Score_std",
]

print(
    summary[display_columns]
    .round(4)
    .to_string(index=False)
)

print("\nFiles saved:")
print(per_seed_path)
print(summary_path)
print(plot_path)

print("\nMulti-seed experiment completed.")
