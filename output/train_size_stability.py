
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
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, brier_score_loss,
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

SEEDS = [21, 42, 7]
TRAIN_SIZES = [1000, 2500, 5000]
THRESHOLDS = np.round(np.arange(0.05, 0.951, 0.01), 2)

RESULTS_PATH = RESULTS_DIR / "train_size_stability.csv"


# ==================================================
# 2. HELPERS
# ==================================================
def prepare_categorical(data, categorical_cols):
    data = data.copy()
    for col in categorical_cols:
        data[col] = data[col].fillna("MISSING").astype(str)
    return data


def choose_threshold(y_true, probabilities):
    """Pilih threshold dengan F1 tertinggi pada validation set.
    Jika F1 seri, pilih precision lebih tinggi.
    """
    candidates = []

    for threshold in THRESHOLDS:
        pred = (probabilities >= threshold).astype(int)
        candidates.append((
            f1_score(y_true, pred, zero_division=0),
            precision_score(y_true, pred, zero_division=0),
            float(threshold),
        ))

    return max(candidates)[2]


def make_lr(numeric_cols, categorical_cols, seed):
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

    return Pipeline([
        ("preprocessor", preprocessor),
        ("classifier", LogisticRegression(
            max_iter=2000,
            class_weight="balanced",
            random_state=seed,
        )),
    ])


def make_catboost(seed):
    return CatBoostClassifier(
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


def make_tabpfn(seed):
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cpu",
        n_estimators=1,
        random_state=seed,
    )


# ==================================================
# 3. LOAD DATA
# ==================================================
print("Memuat dataset...")

df = (
    pd.read_csv(DATA_PATH, sep=";")
    .drop_duplicates()
    .reset_index(drop=True)
)

X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isna().any():
    raise ValueError("Ada label target y yang tidak dikenali.")

numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [
    col for col in X.columns if col not in numeric_cols
]

all_results = []

print(f"Total data: {len(df)}")
print(f"Seeds: {SEEDS}")
print(f"Ukuran training: {TRAIN_SIZES}")


# ==================================================
# 4. RUN EACH SEED
# ==================================================
for seed in SEEDS:
    print("\n" + "#" * 65)
    print(f"SEED {seed}")
    print("#" * 65)

    # Pisahkan test set satu kali untuk seed ini.
    X_dev, X_test, y_dev, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=seed,
        stratify=y,
    )

    # Validation set sekitar 20% dari keseluruhan dataset.
    X_train_pool, X_val, y_train_pool, y_val = train_test_split(
        X_dev,
        y_dev,
        test_size=0.25,
        random_state=seed,
        stratify=y_dev,
    )

    X_val_native = prepare_categorical(X_val, categorical_cols)
    X_test_native = prepare_categorical(X_test, categorical_cols)

    # Bentuk urutan sampel nested yang berstrata.
    # Sampel 1.000 merupakan bagian dari 2.500 dan 5.000.
    rng = np.random.default_rng(seed)
    class_indices = {}

    for cls in sorted(y_train_pool.unique()):
        indices = y_train_pool[y_train_pool == cls].index.to_numpy().copy()
        rng.shuffle(indices)
        class_indices[cls] = indices

    def get_nested_indices(n):
        proportions = {
            cls: len(indices) / len(y_train_pool)
            for cls, indices in class_indices.items()
        }

        counts = {
            cls: int(np.floor(n * proportions[cls]))
            for cls in class_indices
        }

        remaining = n - sum(counts.values())
        order = sorted(
            counts,
            key=lambda cls: n * proportions[cls] - counts[cls],
            reverse=True,
        )

        for cls in order[:remaining]:
            counts[cls] += 1

        selected = []
        for cls, count in counts.items():
            selected.extend(class_indices[cls][:count])

        return np.array(selected)

    for train_size in TRAIN_SIZES:
        indices = get_nested_indices(train_size)
        Xtr = X_train_pool.loc[indices].copy()
        ytr = y_train_pool.loc[indices].copy()
        Xtr_native = prepare_categorical(Xtr, categorical_cols)

        print(
            f"\nSeed={seed} | Training={train_size} | "
            f"Positive={int(ytr.sum())}"
        )

        model_specs = [
            ("LogisticRegression_balanced", "lr"),
            ("CatBoost_Balanced", "catboost"),
            ("TabPFN_3.5_Fast", "tabpfn"),
        ]

        for model_name, model_type in model_specs:
            print(f"  Menjalankan {model_name}...")

            if model_type == "lr":
                model = make_lr(numeric_cols, categorical_cols, seed)
                X_fit, X_valid, X_eval = Xtr, X_val, X_test
            elif model_type == "catboost":
                model = make_catboost(seed)
                X_fit = Xtr_native
                X_valid = X_val_native
                X_eval = X_test_native
            else:
                model = make_tabpfn(seed)
                X_fit = Xtr_native
                X_valid = X_val_native
                X_eval = X_test_native

            start = perf_counter()

            if model_type == "catboost":
                model.fit(
                    X_fit,
                    ytr,
                    cat_features=categorical_cols,
                )
            else:
                model.fit(X_fit, ytr)

            training_time = perf_counter() - start

            # Threshold ditentukan tanpa melihat label test.
            val_prob = model.predict_proba(X_valid)[:, 1]
            threshold = choose_threshold(y_val, val_prob)

            start = perf_counter()
            test_prob = model.predict_proba(X_eval)[:, 1]
            inference_time = perf_counter() - start

            test_pred = (test_prob >= threshold).astype(int)

            row = {
                "Seed": seed,
                "Training Samples": train_size,
                "Model": model_name,
                "Threshold": threshold,
                "Accuracy": accuracy_score(y_test, test_pred),
                "Precision": precision_score(
                    y_test, test_pred, zero_division=0
                ),
                "Recall": recall_score(
                    y_test, test_pred, zero_division=0
                ),
                "F1-score": f1_score(
                    y_test, test_pred, zero_division=0
                ),
                "ROC-AUC": roc_auc_score(y_test, test_prob),
                "PR-AUC": average_precision_score(y_test, test_prob),
                "Brier Score": brier_score_loss(y_test, test_prob),
                "Training Time (s)": training_time,
                "Inference Time (s)": inference_time,
                "Testing Samples": len(X_test),
                "Positive Test": int(y_test.sum()),
            }

            all_results.append(row)

            # Simpan progres setelah setiap model.
            pd.DataFrame(all_results).to_csv(
                RESULTS_PATH, index=False
            )

            print(
                f"    F1={row['F1-score']:.4f} | "
                f"PR-AUC={row['PR-AUC']:.4f} | "
                f"Threshold={threshold:.2f} | "
                f"Inference={inference_time:.2f}s"
            )


# ==================================================
# 5. SUMMARY: MEAN AND STANDARD DEVIATION
# ==================================================
results_df = pd.DataFrame(all_results)

metrics = [
    "F1-score",
    "PR-AUC",
    "ROC-AUC",
    "Brier Score",
    "Training Time (s)",
    "Inference Time (s)",
]

summary = (
    results_df
    .groupby(["Training Samples", "Model"])[metrics]
    .agg(["mean", "std"])
    .round(4)
)

summary_path = RESULTS_DIR / "train_size_stability_summary.csv"
summary.to_csv(summary_path)

print("\n" + "=" * 75)
print("RINGKASAN STABILITAS: MEAN DAN STANDARD DEVIATION")
print("=" * 75)
print(summary.to_string())

print(f"\nHasil per run : {RESULTS_PATH}")
print(f"Ringkasan     : {summary_path}")
