
# ================================================================
# TUGAS 11 - SIMILARITY DAN DISSIMILARITY
# Dataset: UCI Bank Marketing
# BAB 1: Perhitungan metrik similarity dan dissimilarity
# BAB 2: Perbandingan Top-5 neighbors sebelum dan sesudah scaling
# BAB 3: Intra-class, inter-class, dan borderline pairs
# BAB 4: Evaluasi k-NN menggunakan empat metrik
# ================================================================

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.neighbors import NearestNeighbors, KNeighborsClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score
)

warnings.filterwarnings("ignore")

# ================================================================
# KONFIGURASI
# ================================================================

RANDOM_STATE = 42
N_PAIR_BAB1 = 5000
N_PAIR_BAB3 = 10000
N_QUERY_BAB2 = 5
K_NEIGHBORS = 5
N_TRAIN_KNN = 5000

DATA_PATH = os.path.join("data", "bank-full.csv")
RESULT_DIR = "results"
GRAPH_DIR = os.path.join(RESULT_DIR, "grafik_tugas11")

os.makedirs(RESULT_DIR, exist_ok=True)
os.makedirs(GRAPH_DIR, exist_ok=True)

rng = np.random.default_rng(RANDOM_STATE)

METRICS = ["euclidean", "manhattan", "chebyshev", "cosine"]


# ================================================================
# FUNGSI PERHITUNGAN METRIK
# ================================================================

def calculate_pairwise_metrics(A, B):
    """
    Menghitung metrik jarak untuk pasangan baris A dan B.
    Baris ke-i pada A dibandingkan dengan baris ke-i pada B.
    """

    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)

    difference = A - B

    euclidean = np.sqrt(np.sum(difference ** 2, axis=1))
    manhattan = np.sum(np.abs(difference), axis=1)
    chebyshev = np.max(np.abs(difference), axis=1)

    dot_product = np.sum(A * B, axis=1)
    norm_A = np.linalg.norm(A, axis=1)
    norm_B = np.linalg.norm(B, axis=1)

    denominator = norm_A * norm_B

    cosine_similarity = np.divide(
        dot_product,
        denominator,
        out=np.zeros_like(dot_product, dtype=float),
        where=denominator != 0
    )

    cosine_similarity = np.clip(cosine_similarity, -1, 1)
    cosine_distance = 1 - cosine_similarity

    cosine_angle = np.degrees(
        np.arccos(cosine_similarity)
    )

    return {
        "euclidean": euclidean,
        "manhattan": manhattan,
        "chebyshev": chebyshev,
        "cosine_similarity": cosine_similarity,
        "cosine_distance": cosine_distance,
        "cosine_angle": cosine_angle
    }


def calculate_distance_matrix(A, B, metric):
    """Menghitung jarak antara dua kelompok data."""

    if metric == "euclidean":
        return np.sqrt(
            np.sum((A[:, None, :] - B[None, :, :]) ** 2, axis=2)
        )

    elif metric == "manhattan":
        return np.sum(
            np.abs(A[:, None, :] - B[None, :, :]), axis=2
        )

    elif metric == "chebyshev":
        return np.max(
            np.abs(A[:, None, :] - B[None, :, :]), axis=2
        )

    elif metric == "cosine":
        dot = A @ B.T
        norm_A = np.linalg.norm(A, axis=1, keepdims=True)
        norm_B = np.linalg.norm(B, axis=1, keepdims=True).T

        denominator = norm_A * norm_B

        similarity = np.divide(
            dot,
            denominator,
            out=np.zeros_like(dot, dtype=float),
            where=denominator != 0
        )

        similarity = np.clip(similarity, -1, 1)
        return 1 - similarity

    raise ValueError("Metrik tidak dikenal")


def summarize_metric(name, values):
    """Membuat ringkasan statistik."""

    return {
        "Metrik": name,
        "Minimum": np.min(values),
        "Maximum": np.max(values),
        "Mean": np.mean(values),
        "Median": np.median(values),
        "Std": np.std(values)
    }


# ================================================================
# MEMBACA DATASET
# ================================================================

print("=" * 65)
print("TUGAS 11 - SIMILARITY DAN DISSIMILARITY")
print("=" * 65)

print("\nMembaca dataset...")

df = pd.read_csv(DATA_PATH, sep=";")

print("Shape dataset:", df.shape)

print("\nDistribusi target:")
print(df["y"].value_counts())

print("\nProporsi target:")
print((df["y"].value_counts(normalize=True) * 100).round(2))


# ================================================================
# PREPROCESSING
# ================================================================

print("\nMelakukan preprocessing...")

# Mengeluarkan duration karena baru diketahui setelah panggilan.
df = df.drop(columns=["duration"])

# Mengubah informasi pdays menjadi dua fitur.
df["previously_contacted"] = (df["pdays"] != -1).astype(int)

df["pdays_since_contact"] = df["pdays"].replace(-1, np.nan)

df = df.drop(columns=["pdays"])

X = df.drop(columns=["y"])
y = df["y"].map({"no": 0, "yes": 1})

# Memisahkan data train dan test.
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=RANDOM_STATE,
    stratify=y
)

numeric_features = X_train.select_dtypes(
    include=["int64", "float64"]
).columns.tolist()

categorical_features = X_train.select_dtypes(
    include=["object"]
).columns.tolist()

print("Jumlah fitur numerik:", len(numeric_features))
print("Jumlah fitur kategorikal:", len(categorical_features))

# Preprocessing numerik tanpa scaling terlebih dahulu.
numeric_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median"))
])

categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer(
    transformers=[
        ("num", numeric_transformer, numeric_features),
        ("cat", categorical_transformer, categorical_features)
    ],
    remainder="drop"
)

X_train_raw_array = preprocessor.fit_transform(X_train)
X_test_raw_array = preprocessor.transform(X_test)

if hasattr(X_train_raw_array, "toarray"):
    X_train_raw_array = X_train_raw_array.toarray()
    X_test_raw_array = X_test_raw_array.toarray()

feature_names = preprocessor.get_feature_names_out()

X_train_raw = pd.DataFrame(
    X_train_raw_array,
    columns=feature_names,
    index=X_train.index
)

X_test_raw = pd.DataFrame(
    X_test_raw_array,
    columns=feature_names,
    index=X_test.index
)

# Scaling hanya pada fitur numerik.
numeric_output_columns = [
    col for col in feature_names if col.startswith("num__")
]

scaler = StandardScaler()

X_train_scaled = X_train_raw.copy()
X_test_scaled = X_test_raw.copy()

X_train_scaled[numeric_output_columns] = scaler.fit_transform(
    X_train_raw[numeric_output_columns]
)

X_test_scaled[numeric_output_columns] = scaler.transform(
    X_test_raw[numeric_output_columns]
)

print("\nTrain:", len(X_train))
print("Test :", len(X_test))
print("Jumlah fitur setelah encoding:", X_train_raw.shape[1])


# ================================================================
# BAB 1 - PERHITUNGAN METRIK SIMILARITY DAN DISSIMILARITY
# ================================================================

print("\n" + "=" * 65)
print("BAB 1: PERHITUNGAN EMPAT METRIK")
print("=" * 65)

X_bab1 = X_train_raw.to_numpy()
X_bab1_scaled = X_train_scaled.to_numpy()

n_data = len(X_bab1)

pair_a = rng.integers(0, n_data, N_PAIR_BAB1)
pair_b = rng.integers(0, n_data, N_PAIR_BAB1)

# Menghindari pasangan yang membandingkan data dengan dirinya sendiri.
same_pair = pair_a == pair_b
while np.any(same_pair):
    pair_b[same_pair] = rng.integers(0, n_data, np.sum(same_pair))
    same_pair = pair_a == pair_b

# Menghitung jarak sebelum scaling.
bab1_raw = calculate_pairwise_metrics(
    X_bab1[pair_a],
    X_bab1[pair_b]
)

# Menghitung jarak setelah scaling.
bab1_scaled = calculate_pairwise_metrics(
    X_bab1_scaled[pair_a],
    X_bab1_scaled[pair_b]
)

bab1_summary_rows = []
bab1_detail = pd.DataFrame({
    "Index_A": X_train.index[pair_a],
    "Index_B": X_train.index[pair_b]
})

for condition, result in [
    ("Tanpa Scaling", bab1_raw),
    ("Dengan Scaling", bab1_scaled)
]:

    for metric in [
        "euclidean",
        "manhattan",
        "chebyshev",
        "cosine_similarity",
        "cosine_distance",
        "cosine_angle"
    ]:

        values = result[metric]

        bab1_summary_rows.append({
            "Kondisi": condition,
            "Metrik": metric,
            "Minimum": np.min(values),
            "Maximum": np.max(values),
            "Mean": np.mean(values),
            "Median": np.median(values),
            "Std": np.std(values)
        })

        bab1_detail[f"{condition}_{metric}"] = values

bab1_summary = pd.DataFrame(bab1_summary_rows)

# Fitur argmax Chebyshev.
absolute_difference = np.abs(
    X_bab1[pair_a] - X_bab1[pair_b]
)

argmax_features = np.argmax(absolute_difference, axis=1)

argmax_feature_names = feature_names[argmax_features]

bab1_argmax = (
    pd.Series(argmax_feature_names)
    .value_counts()
    .rename_axis("Fitur")
    .reset_index(name="Jumlah_Pasangan")
)

bab1_argmax["Persentase"] = (
    bab1_argmax["Jumlah_Pasangan"] / N_PAIR_BAB1 * 100
)

# Contoh pasangan sudut Cosine kecil tetapi Euclidean besar.
# Dipilih dari 10% sudut terkecil, kemudian Euclidean terbesar.
angle_threshold = np.percentile(
    bab1_raw["cosine_angle"], 10
)

candidate_positions = np.where(
    bab1_raw["cosine_angle"] <= angle_threshold
)[0]

example_position = candidate_positions[
    np.argmax(bab1_raw["euclidean"][candidate_positions])
]

bab1_cosine_example = pd.DataFrame([{
    "Index_A": X_train.index[pair_a[example_position]],
    "Index_B": X_train.index[pair_b[example_position]],
    "Euclidean": bab1_raw["euclidean"][example_position],
    "Manhattan": bab1_raw["manhattan"][example_position],
    "Chebyshev": bab1_raw["chebyshev"][example_position],
    "Cosine_Similarity": bab1_raw["cosine_similarity"][example_position],
    "Cosine_Distance": bab1_raw["cosine_distance"][example_position],
    "Cosine_Angle_Degree": bab1_raw["cosine_angle"][example_position]
}])

print("Perhitungan BAB 1 selesai.")


# ================================================================
# BAB 2 - PERBANDINGAN TOP-5 NEIGHBORS
# ================================================================

print("\n" + "=" * 65)
print("BAB 2: PERBANDINGAN TOP-5 NEIGHBORS")
print("=" * 65)

# Mengambil lima query dari data test.
query_positions = rng.choice(
    len(X_test_raw),
    size=N_QUERY_BAB2,
    replace=False
)

bab2_detail_rows = []
bab2_summary_rows = []

for query_number, query_position in enumerate(query_positions, start=1):

    query_raw = X_test_raw.iloc[[query_position]].to_numpy()
    query_scaled = X_test_scaled.iloc[[query_position]].to_numpy()

    for metric in METRICS:

        # Neighbor tanpa scaling.
        distances_raw = calculate_distance_matrix(
            X_train_raw.to_numpy(),
            query_raw,
            metric
        ).ravel()

        # Neighbor dengan scaling.
        distances_scaled = calculate_distance_matrix(
            X_train_scaled.to_numpy(),
            query_scaled,
            metric
        ).ravel()

        top5_raw_positions = np.argsort(distances_raw)[:5]
        top5_scaled_positions = np.argsort(distances_scaled)[:5]

        top5_raw_indices = set(
            X_train.index[top5_raw_positions]
        )

        top5_scaled_indices = set(
            X_train.index[top5_scaled_positions]
        )

        common_neighbors = top5_raw_indices.intersection(
            top5_scaled_indices
        )

        overlap = len(common_neighbors) / 5 * 100
        change = 100 - overlap

        bab2_summary_rows.append({
            "Query": query_number,
            "Query_Index": X_test.index[query_position],
            "Metrik": metric,
            "Jumlah_Neighbor_Sama": len(common_neighbors),
            "Overlap_Percentage": overlap,
            "Perubahan_Percentage": change
        })

        for rank in range(5):

            bab2_detail_rows.append({
                "Query": query_number,
                "Query_Index": X_test.index[query_position],
                "Metrik": metric,
                "Rank": rank + 1,
                "Index_Tanpa_Scaling": X_train.index[
                    top5_raw_positions[rank]
                ],
                "Distance_Tanpa_Scaling": distances_raw[
                    top5_raw_positions[rank]
                ],
                "Index_Dengan_Scaling": X_train.index[
                    top5_scaled_positions[rank]
                ],
                "Distance_Dengan_Scaling": distances_scaled[
                    top5_scaled_positions[rank]
                ]
            })

bab2_summary = pd.DataFrame(bab2_summary_rows)
bab2_detail = pd.DataFrame(bab2_detail_rows)

print("Perbandingan BAB 2 selesai.")


# ================================================================
# BAB 3 - INTRA-CLASS, INTER-CLASS, DAN BORDERLINE
# ================================================================

print("\n" + "=" * 65)
print("BAB 3: INTRA-CLASS DAN INTER-CLASS")
print("=" * 65)

X_bab3 = X_train_scaled.to_numpy()
y_bab3 = y_train.to_numpy()

class_no_positions = np.where(y_bab3 == 0)[0]
class_yes_positions = np.where(y_bab3 == 1)[0]

# Intra-class dibuat seimbang antara kelas no dan yes.
intra_a = []
intra_b = []

for class_positions in [
    class_no_positions,
    class_yes_positions
]:

    sampled_a = rng.choice(
        class_positions,
        size=N_PAIR_BAB3 // 2,
        replace=True
    )

    sampled_b = rng.choice(
        class_positions,
        size=N_PAIR_BAB3 // 2,
        replace=True
    )

    same = sampled_a == sampled_b

    while np.any(same):
        sampled_b[same] = rng.choice(
            class_positions,
            size=np.sum(same),
            replace=True
        )
        same = sampled_a == sampled_b

    intra_a.extend(sampled_a)
    intra_b.extend(sampled_b)

intra_a = np.array(intra_a)
intra_b = np.array(intra_b)

# Inter-class: pasangan kelas no dan yes.
inter_a = rng.choice(
    class_no_positions,
    size=N_PAIR_BAB3,
    replace=True
)

inter_b = rng.choice(
    class_yes_positions,
    size=N_PAIR_BAB3,
    replace=True
)

bab3_summary_rows = []
bab3_distance_results = {}

for metric in METRICS:

    intra_distances = calculate_pairwise_metrics(
        X_bab3[intra_a],
        X_bab3[intra_b]
    )

    inter_distances = calculate_pairwise_metrics(
        X_bab3[inter_a],
        X_bab3[inter_b]
    )

    if metric == "cosine":
        intra_values = intra_distances["cosine_distance"]
        inter_values = inter_distances["cosine_distance"]
    else:
        intra_values = intra_distances[metric]
        inter_values = inter_distances[metric]

    bab3_distance_results[metric] = {
        "intra": intra_values,
        "inter": inter_values
    }

    intra_median = np.median(intra_values)
    inter_median = np.median(inter_values)

    bab3_summary_rows.append({
        "Metrik": metric,
        "Intra_Mean": np.mean(intra_values),
        "Intra_Median": intra_median,
        "Intra_Std": np.std(intra_values),
        "Inter_Mean": np.mean(inter_values),
        "Inter_Median": inter_median,
        "Inter_Std": np.std(inter_values),
        "Selisih_Median": inter_median - intra_median,
        "Rasio_Inter_Intra": (
            inter_median / intra_median
            if intra_median != 0 else np.nan
        )
    })

bab3_summary = pd.DataFrame(bab3_summary_rows)

# ------------------------------------------------
# TIGA PASANGAN BORDERLINE TERDEKAT
# ------------------------------------------------

# Pemilihan pasangan berdasarkan Euclidean terkecil.
euclidean_inter = bab3_distance_results["euclidean"]["inter"]

closest_positions = np.argsort(euclidean_inter)[:3]

borderline_a_positions = inter_a[closest_positions]
borderline_b_positions = inter_b[closest_positions]

borderline_a = X_bab3[borderline_a_positions]
borderline_b = X_bab3[borderline_b_positions]

# Menghitung seluruh metrik untuk pasangan yang sama.
borderline_metrics = calculate_pairwise_metrics(
    borderline_a,
    borderline_b
)

bab3_borderline = pd.DataFrame({
    "Index_Data_No": X_train.index[borderline_a_positions],
    "Index_Data_Yes": X_train.index[borderline_b_positions],
    "Distance_Euclidean": borderline_metrics["euclidean"],
    "Distance_Manhattan": borderline_metrics["manhattan"],
    "Distance_Chebyshev": borderline_metrics["chebyshev"],
    "Cosine_Similarity": borderline_metrics["cosine_similarity"],
    "Cosine_Distance": borderline_metrics["cosine_distance"],
    "Cosine_Angle_Degree": borderline_metrics["cosine_angle"]
})

print("\nTiga Pasangan Borderline:")
print(bab3_borderline.round(4).to_string(index=False))

print("\nPerhitungan BAB 3 selesai.")


# ================================================================
# BAB 4 - EVALUASI KNN
# ================================================================

print("\n" + "=" * 65)
print("BAB 4: EVALUASI KNN")
print("=" * 65)

# Mengambil sampel training secara stratified.
X_knn_train, _, y_knn_train, _ = train_test_split(
    X_train_scaled,
    y_train,
    train_size=N_TRAIN_KNN,
    random_state=RANDOM_STATE,
    stratify=y_train
)

X_knn_test = X_test_scaled
y_knn_test = y_test

bab4_results = []

for metric in METRICS:

    print(f"\nEvaluasi KNN - {metric}")

    model = KNeighborsClassifier(
        n_neighbors=K_NEIGHBORS,
        metric=metric,
        algorithm="brute",
        n_jobs=-1
    )

    import time

    start_fit = time.perf_counter()
    model.fit(X_knn_train, y_knn_train)
    fit_time = time.perf_counter() - start_fit

    start_predict = time.perf_counter()

    y_pred = model.predict(X_knn_test)
    y_probability = model.predict_proba(X_knn_test)[:, 1]

    prediction_time = time.perf_counter() - start_predict

    accuracy = accuracy_score(y_knn_test, y_pred)
    precision = precision_score(
        y_knn_test, y_pred, zero_division=0
    )
    recall = recall_score(
        y_knn_test, y_pred, zero_division=0
    )
    f1 = f1_score(
        y_knn_test, y_pred, zero_division=0
    )
    roc_auc = roc_auc_score(
        y_knn_test, y_probability
    )
    pr_auc = average_precision_score(
        y_knn_test, y_probability
    )

    bab4_results.append({
        "Metrik_Jarak": metric,
        "K": K_NEIGHBORS,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1_Score": f1,
        "ROC_AUC": roc_auc,
        "PR_AUC": pr_auc,
        "Fit_Time_Seconds": fit_time,
        "Prediction_Time_Seconds": prediction_time
    })

    print(f"Accuracy  : {accuracy:.4f}")
    print(f"Precision : {precision:.4f}")
    print(f"Recall    : {recall:.4f}")
    print(f"F1 Score  : {f1:.4f}")
    print(f"ROC AUC   : {roc_auc:.4f}")
    print(f"PR AUC    : {pr_auc:.4f}")
    print(f"Fit Time  : {fit_time:.4f} detik")
    print(f"Predict   : {prediction_time:.4f} detik")

bab4_results = pd.DataFrame(bab4_results)

best_metric = bab4_results.loc[
    bab4_results["F1_Score"].idxmax()
]

print("\nEvaluasi BAB 4 selesai.")
print("\nKNN dengan F1 Score tertinggi:")
print("Metrik :", best_metric["Metrik_Jarak"])
print("F1     :", round(best_metric["F1_Score"], 4))


# ================================================================
# MEMBUAT GRAFIK BAB 3
# ================================================================

print("\nMembuat grafik BAB 3...")

plot_data = bab3_summary.set_index("Metrik")[
    ["Intra_Median", "Inter_Median"]
]

ax = plot_data.plot(
    kind="bar",
    figsize=(9, 5)
)

ax.set_title("Perbandingan Median Intra-class dan Inter-class")
ax.set_xlabel("Metrik")
ax.set_ylabel("Median Distance")
ax.legend(["Intra-class", "Inter-class"])
plt.xticks(rotation=0)
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_DIR, "bab3_intra_inter.png"),
    dpi=300
)
plt.close()


# ================================================================
# MEMBUAT GRAFIK BAB 4
# ================================================================

print("Membuat grafik BAB 4...")

plt.figure(figsize=(8, 5))

plt.bar(
    bab4_results["Metrik_Jarak"],
    bab4_results["F1_Score"]
)

plt.title("Perbandingan F1-Score k-NN")
plt.xlabel("Metrik Jarak")
plt.ylabel("F1-Score")
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_DIR, "bab4_knn_f1.png"),
    dpi=300
)
plt.close()


plt.figure(figsize=(9, 5))

for column in ["Accuracy", "Precision", "Recall", "F1_Score"]:
    plt.plot(
        bab4_results["Metrik_Jarak"],
        bab4_results[column],
        marker="o",
        label=column
    )

plt.title("Perbandingan Performa k-NN")
plt.xlabel("Metrik Jarak")
plt.ylabel("Score")
plt.legend()
plt.tight_layout()

plt.savefig(
    os.path.join(GRAPH_DIR, "bab4_perbandingan_metrik.png"),
    dpi=300
)
plt.close()


# ================================================================
# MENYIMPAN HASIL KE EXCEL
# ================================================================

print("\nMenyimpan hasil ke Excel...")

excel_path = os.path.join(
    RESULT_DIR,
    "Hasil_Perhitungan_Tugas_11_Bank_Marketing.xlsx"
)

with pd.ExcelWriter(excel_path, engine="openpyxl") as writer:

    # BAB 1
    bab1_summary.to_excel(
        writer, sheet_name="Bab1_Ringkasan", index=False
    )

    bab1_detail.to_excel(
        writer, sheet_name="Bab1_Detail", index=False
    )

    bab1_argmax.to_excel(
        writer, sheet_name="Bab1_Argmax", index=False
    )

    bab1_cosine_example.to_excel(
        writer, sheet_name="Bab1_Contoh_Cosine", index=False
    )

    # BAB 2
    bab2_summary.to_excel(
        writer, sheet_name="Bab2_Ringkasan", index=False
    )

    bab2_detail.to_excel(
        writer, sheet_name="Bab2_Detail", index=False
    )

    # BAB 3
    bab3_summary.to_excel(
        writer, sheet_name="Bab3_Ringkasan", index=False
    )

    bab3_borderline.to_excel(
        writer, sheet_name="Bab3_Borderline", index=False
    )

    # BAB 4
    bab4_results.to_excel(
        writer, sheet_name="Bab4_Evaluasi", index=False
    )


# ================================================================
# RINGKASAN HASIL
# ================================================================

print("\n" + "=" * 65)
print("RINGKASAN HASIL TUGAS 11")
print("=" * 65)

print("\nBAB 1 - Ringkasan Metrik:")
print(
    bab1_summary[
        bab1_summary["Kondisi"] == "Tanpa Scaling"
    ][["Metrik", "Minimum", "Maximum", "Mean", "Median", "Std"]]
    .round(4)
    .to_string(index=False)
)

print("\nBAB 1 - Fitur Argmax Chebyshev:")
print(bab1_argmax.head(10).round(4).to_string(index=False))

print("\nBAB 1 - Contoh Cosine Angle Kecil dan Euclidean Besar:")
print(bab1_cosine_example.round(4).to_string(index=False))

print("\nBAB 2 - Perbandingan Neighbor:")
print(bab2_summary.round(4).to_string(index=False))

print("\nBAB 3 - Intra-Class vs Inter-Class:")
print(bab3_summary.round(4).to_string(index=False))

print("\nBAB 3 - Borderline Pairs:")
print(bab3_borderline.round(4).to_string(index=False))

print("\nBAB 4 - Evaluasi KNN:")
print(bab4_results.round(4).to_string(index=False))

print("\nKNN dengan F1 Score tertinggi:")
print("Metrik :", best_metric["Metrik_Jarak"])
print("F1     :", round(best_metric["F1_Score"], 4))


# ================================================================
# SELESAI
# ================================================================

print("\n" + "=" * 65)
print("SELURUH PROSES TUGAS 11 SELESAI")
print("=" * 65)

print("\nFile Excel:")
print(os.path.abspath(excel_path))

print("\nFolder grafik:")
print(os.path.abspath(GRAPH_DIR))

print("\nGrafik yang dihasilkan:")
print("- bab3_intra_inter.png")
print("- bab4_knn_f1.png")
print("- bab4_perbandingan_metrik.png")
