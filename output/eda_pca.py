
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

# ==================================================
# 1. LOAD DATASET
# ==================================================

BASE_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = BASE_DIR / "data" / "bank-full.csv"
OUTPUT_DIR = BASE_DIR / "output"

OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";")

print("=== DATASET INFORMATION ===")
print("Shape:", df.shape)

# ==================================================
# 2. FEATURE SELECTION
# ==================================================

# Duration dikeluarkan karena berpotensi data leakage.
# Target y tidak digunakan sebagai input PCA.

pca_df = df[
    [
        "age",
        "balance",
        "day",
        "campaign",
        "pdays",
        "previous"
    ]
].copy()

# ==================================================
# 3. HANDLE PDAYS SPECIAL VALUE
# ==================================================

# pdays = -1 berarti nasabah belum pernah dihubungi.
# Pisahkan informasi status pernah dihubungi dan
# jumlah hari sejak kontak sebelumnya.

pca_df["previously_contacted"] = (
    pca_df["pdays"] != -1
).astype(int)

pca_df["pdays_since_contact"] = (
    pca_df["pdays"].replace(-1, np.nan)
)

# Gunakan median hanya untuk nilai hari yang tersedia.
median_pdays = pca_df["pdays_since_contact"].median()

pca_df["pdays_since_contact"] = (
    pca_df["pdays_since_contact"].fillna(median_pdays)
)

# Hapus pdays asli karena sudah diubah menjadi dua fitur.
pca_df = pca_df.drop(columns=["pdays"])

print("\n=== FEATURES USED IN PCA ===")
print(pca_df.columns.tolist())

# ==================================================
# 4. STANDARDIZATION
# ==================================================

scaler = StandardScaler()

X_scaled = scaler.fit_transform(pca_df)

# ==================================================
# 5. PCA
# ==================================================

pca = PCA()

X_pca = pca.fit_transform(X_scaled)

explained_variance = pca.explained_variance_ratio_
cumulative_variance = np.cumsum(explained_variance)

pca_results = pd.DataFrame({
    "component": [
        f"PC{i+1}" for i in range(len(explained_variance))
    ],
    "explained_variance": explained_variance,
    "explained_variance_percentage": explained_variance * 100,
    "cumulative_variance_percentage": cumulative_variance * 100
})

print("\n=== PCA EXPLAINED VARIANCE ===")
print(pca_results.round(4).to_string(index=False))

pca_results.to_csv(
    OUTPUT_DIR / "pca_explained_variance.csv",
    index=False
)

# ==================================================
# 6. PCA LOADINGS
# ==================================================

loadings = pd.DataFrame(
    pca.components_.T,
    index=pca_df.columns,
    columns=[
        f"PC{i+1}" for i in range(len(pca.components_))
    ]
)

print("\n=== PCA LOADINGS ===")
print(loadings.round(4))

loadings.to_csv(
    OUTPUT_DIR / "pca_loadings.csv"
)

# ==================================================
# 7. NUMBER OF COMPONENTS
# ==================================================

threshold = 0.80

n_components_80 = np.argmax(
    cumulative_variance >= threshold
) + 1

print("\n=== COMPONENT SELECTION ===")
print(
    "Jumlah komponen untuk menjelaskan minimal 80% "
    "variasi data:",
    n_components_80
)

print(
    "Total explained variance:",
    round(cumulative_variance[n_components_80 - 1] * 100, 2),
    "%"
)

# ==================================================
# 8. SCREE PLOT
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(explained_variance) + 1),
    explained_variance * 100,
    marker="o",
    label="Explained Variance"
)

plt.xticks(
    range(1, len(explained_variance) + 1)
)

plt.xlabel("Principal Component")
plt.ylabel("Explained Variance (%)")
plt.title("PCA Scree Plot")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pca_scree_plot.png",
    dpi=300
)

plt.close()

# ==================================================
# 9. CUMULATIVE EXPLAINED VARIANCE
# ==================================================

plt.figure(figsize=(9, 5))

plt.plot(
    range(1, len(cumulative_variance) + 1),
    cumulative_variance * 100,
    marker="o"
)

plt.axhline(
    y=80,
    linestyle="--",
    label="80% Threshold"
)

plt.xticks(
    range(1, len(cumulative_variance) + 1)
)

plt.xlabel("Number of Components")
plt.ylabel("Cumulative Explained Variance (%)")
plt.title("PCA Cumulative Explained Variance")
plt.grid(alpha=0.3)
plt.legend()
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pca_cumulative_variance.png",
    dpi=300
)

plt.close()

# ==================================================
# 10. PCA SCATTER PLOT
# ==================================================

target = df["y"].map({
    "no": 0,
    "yes": 1
})

plt.figure(figsize=(9, 6))

scatter = plt.scatter(
    X_pca[:, 0],
    X_pca[:, 1],
    c=target,
    cmap="coolwarm",
    alpha=0.35,
    s=12
)

plt.xlabel(
    f"PC1 ({explained_variance[0] * 100:.2f}%)"
)

plt.ylabel(
    f"PC2 ({explained_variance[1] * 100:.2f}%)"
)

plt.title("PCA Projection: PC1 vs PC2")

colorbar = plt.colorbar(scatter)
colorbar.set_label("Target (0 = No, 1 = Yes)")

plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "pca_scatter_target.png",
    dpi=300
)

plt.close()

# ==================================================
# 11. SAVE PCA SCORES
# ==================================================

pca_scores = pd.DataFrame(
    X_pca,
    columns=[
        f"PC{i+1}" for i in range(X_pca.shape[1])
    ]
)

pca_scores["y"] = df["y"].values

pca_scores.to_csv(
    OUTPUT_DIR / "pca_scores.csv",
    index=False
)

print("\nPCA analysis selesai.")
print("Seluruh hasil tersimpan di folder output.")
