
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import OrdinalEncoder
from sklearn.linear_model import LinearRegression

# ==========================================
# 1. LOAD DATASET
# ==========================================
DATA_PATH = Path("data") / "bank-full.csv"
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";")

# Duration dikeluarkan dari analisis prediksi
# karena berpotensi menyebabkan target leakage.
feature_df = df.drop(columns=["y", "duration"])

numeric_cols = feature_df.select_dtypes(
    include="number"
).columns.tolist()

categorical_cols = [
    col for col in feature_df.columns
    if col not in numeric_cols
]

# ==========================================
# 2. VIF NUMERIC FEATURES
# ==========================================
print("\n=== VARIANCE INFLATION FACTOR (VIF) ===")

# Pdays = -1 merupakan kode khusus.
# Tetap dipertahankan sebagai nilai asli untuk audit ini.
X_numeric = feature_df[numeric_cols].copy()

vif_results = []

for col in numeric_cols:
    other_cols = [c for c in numeric_cols if c != col]

    X = X_numeric[other_cols]
    y = X_numeric[col]

    model = LinearRegression()
    model.fit(X, y)

    r_squared = model.score(X, y)

    if r_squared >= 0.999999:
        vif = np.inf
    else:
        vif = 1 / (1 - r_squared)

    vif_results.append({
        "feature": col,
        "r_squared": r_squared,
        "VIF": vif
    })

vif_df = pd.DataFrame(vif_results)

print(vif_df.round(4).to_string(index=False))

vif_df.to_csv(
    OUTPUT_DIR / "vif_results.csv",
    index=False
)

# ==========================================
# 3. SPEARMAN CORRELATION
# ==========================================
print("\n=== SPEARMAN CORRELATION ===")

spearman_corr = X_numeric.corr(method="spearman")

print(spearman_corr.round(3).to_string())

spearman_corr.to_csv(
    OUTPUT_DIR / "spearman_correlation.csv"
)

plt.figure(figsize=(10, 7))

sns.heatmap(
    spearman_corr,
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Spearman Correlation Antarfitur Numerik")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "spearman_heatmap.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

# ==========================================
# 4. MUTUAL INFORMATION
# ==========================================
print("\n=== MUTUAL INFORMATION DENGAN TARGET ===")

X = feature_df.copy()

# Encoding kategori menjadi angka
encoder = OrdinalEncoder(
    handle_unknown="use_encoded_value",
    unknown_value=-1
)

if categorical_cols:
    X[categorical_cols] = encoder.fit_transform(
        X[categorical_cols].astype(str)
    )

# Tandai fitur kategorikal sebagai discrete
discrete_mask = [
    col in categorical_cols
    for col in X.columns
]

# Target encoding
y = (df["y"] == "yes").astype(int)

mi_scores = mutual_info_classif(
    X,
    y,
    discrete_features=discrete_mask,
    random_state=42
)

mi_df = pd.DataFrame({
    "feature": X.columns,
    "mutual_information": mi_scores
})

mi_df = mi_df.sort_values(
    "mutual_information",
    ascending=False
)

print(mi_df.round(5).to_string(index=False))

mi_df.to_csv(
    OUTPUT_DIR / "mutual_information.csv",
    index=False
)

# Visualisasi Mutual Information
plt.figure(figsize=(10, 7))

sns.barplot(
    data=mi_df,
    x="mutual_information",
    y="feature"
)

plt.title("Mutual Information Setiap Fitur terhadap Target")
plt.xlabel("Mutual Information Score")
plt.ylabel("Feature")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "mutual_information.png",
    dpi=150,
    bbox_inches="tight"
)

plt.close()

print("\nMultivariate analysis selesai.")
print("Hasil tersimpan di folder output.")
