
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

SEED = 42
TRAIN_SIZES = [1000, 2500, 5000]
VALIDATION_SIZE = 0.20
TEST_SIZE = 0.20
THRESHOLDS = np.arange(0.05, 0.951, 0.01)


# ==================================================
# 2. LOAD DATA
# ==================================================
print("Memuat dataset...")

df = pd.read_csv(DATA_PATH, sep=";").drop_duplicates().reset_index(drop=True)

X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

if y.isna().any():
    raise ValueError("Target y memiliki nilai yang tidak dikenali.")

# Test set dipisahkan satu kali dan digunakan untuk semua eksperimen.
X_dev, X_test, y_dev, y_test = train_test_split(
    X,
    y,
    test_size=TEST_SIZE,
    random_state=SEED,
    stratify=y,
)

# Validation set juga tetap sama untuk seluruh ukuran training.
X_train_pool, X_val, y_train_pool, y_val = train_test_split(
    X_dev,
    y_dev,
    test_size=VALIDATION_SIZE / (1 - TEST_SIZE),
    random_state=SEED,
    stratify=y_dev,
)

# Acak urutan baris per kelas. Sampel berukuran kecil menjadi
# bagian dari sampel yang lebih besar (nested training samples).
rng = np.random.default_rng(SEED)
class_indices = {}

for cls in sorted(y_train_pool.unique()):
    indices = y_train_pool[y_train_pool == cls].index.to_numpy().copy()
    rng.shuffle(indices)
    class_indices[cls] = indices

def nested_sample_indices(n):
    """Mengambil sampel berstrata dengan jumlah kelas proporsional."""
    counts = {
        cls: int(round(n * len(indices) / len(y_train_pool)))
        for cls, indices in class_indices.items()
    }

    # Koreksi pembulatan agar jumlah sampel tepat n.
    while sum(counts.values()) < n:
        cls = max(
            counts,
            key=lambda c: len(class_indices[c]) / len(y_train_pool)
                          - counts[c] / n,
        )
        counts[cls] += 1

    while sum(counts.values()) > n:
        cls = max(
            (c for c in counts if counts[c] > 0),
            key=lambda c: counts[c] / n
                          - len(class_indices[c]) / len(y_train_pool),
        )
        counts[cls] -= 1

    selected = []
    for cls, count in counts.items():
        selected.extend(class_indices[cls][:count])

    return np.array(selected)


numeric_cols = X.select_dtypes(include=["number"]).columns.tolist()
categorical_cols = [
    col for col in X.columns if col not in numeric_cols
]

# TabPFN dan CatBoost menerima kategori sebagai string.
def prepare_categorical(data):
    data = data.copy()
    for col in categorical_cols:
        data[col] = data[col].fillna("MISSING").astype(str)
    return data


X_val_native = prepare_categorical(X_val)
X_test_native = prepare_categorical(X_test)

print(f"Total data       : {len(df)}")
print(f"Training pool    : {len(X_train_pool)}")
print(f"Validation       : {len(X_val)}")
print(f"Testing          : {len(X_test)}")
print(f"Ukuran training  : {TRAIN_SIZES}")


# ==================================================
# 3. THRESHOLD SELECTION
# ==================================================
def choose_threshold(y_true, probabilities):
    """Memaksimalkan F1 pada validation set; tie-break: precision."""
    candidates = []

    for threshold in THRESHOLDS:
        preds = (probabilities >= threshold).astype(int)
        candidates.append((
            f1_score(y_true, preds, zero_division=0),
            precision_score(y_true, preds, zero_division=0),
            float(threshold),
        ))

    return max(candidates)[2]


# ==================================================
# 4. MODEL FACTORIES
# ==================================================
def make_lr():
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
            random_state=SEED,
        )),
    ])


def make_catboost():
    return CatBoostClassifier(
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


def make_tabpfn():
    return TabPFNClassifier.create_default_for_version(
        ModelVersion.V3_5_FAST,
        device="cpu",
        n_estimators=1,
        random_state=SEED,
    )


# ==================================================
# 5. RUN EXPERIMENTS
# ==================================================
results = []

for train_size in TRAIN_SIZES:
    indices = nested_sample_indices(train_size)

    Xtr = X_train_pool.loc[indices].copy()
    ytr = y_train_pool.loc[indices].copy()

    Xtr_native = prepare_categorical(Xtr)

    print(f"\n{'=' * 65}")
    print(f"TRAINING SIZE: {train_size}")
    print(f"Positive training: {int(ytr.sum())}")
    print(f"{'=' * 65}")

    model_specs = [
        ("LogisticRegression_balanced", make_lr(), "lr"),
        ("CatBoost_Balanced", make_catboost(), "catboost"),
        ("TabPFN_3.5_Fast", make_tabpfn(), "tabpfn"),
    ]

    for model_name, model, model_type in model_specs:
        print(f"\nMenjalankan {model_name}...")

        if model_type == "lr":
            X_fit = Xtr
            X_valid = X_val
            X_eval = X_test
        else:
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

        # Threshold dipilih hanya berdasarkan validation set.
        val_prob = model.predict_proba(X_valid)[:, 1]
        threshold = choose_threshold(y_val, val_prob)

        start = perf_counter()
        test_prob = model.predict_proba(X_eval)[:, 1]
        inference_time = perf_counter() - start

        test_pred = (test_prob >= threshold).astype(int)

        row = {
            "Seed": SEED,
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
        }

        results.append(row)

        print(
            f"F1={row['F1-score']:.4f} | "
            f"PR-AUC={row['PR-AUC']:.4f} | "
            f"Threshold={threshold:.2f} | "
            f"Train={training_time:.2f}s | "
            f"Inference={inference_time:.2f}s"
        )

        # Simpan progres setiap model selesai supaya hasil sebelumnya
        # tetap tersedia jika eksperimen terhenti.
        pd.DataFrame(results).to_csv(
            RESULTS_DIR / "train_size_experiment.csv",
            index=False,
        )

print("\nEksperimen selesai.")
print(pd.DataFrame(results).round(4).to_string(index=False))
print(f"\nHasil tersimpan: {RESULTS_DIR / 'train_size_experiment.csv'}")
