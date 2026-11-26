
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Lokasi dataset
DATA_PATH = Path("data") / "bank-full.csv"

# Dataset Bank Marketing menggunakan separator titik koma
df = pd.read_csv(DATA_PATH, sep=";")

print("=" * 50)
print("UKURAN DATASET")
print("=" * 50)
print(f"Jumlah baris: {df.shape[0]:,}")
print(f"Jumlah kolom: {df.shape[1]}")

print("\n5 BARIS PERTAMA")
print(df.head())

print("\nINFORMASI DATA")
df.info()

print("\nMISSING VALUES")
print(df.isnull().sum())

print("\nJUMLAH DATA DUPLIKAT")
print(df.duplicated().sum())

print("\nDISTRIBUSI TARGET")
print(df["y"].value_counts())
print("\nPersentase target:")
print(df["y"].value_counts(normalize=True).mul(100).round(2))

# Visualisasi target
sns.countplot(data=df, x="y")
plt.title("Distribusi Target Term Deposit")
plt.xlabel("Berlangganan deposito")
plt.ylabel("Jumlah nasabah")
plt.tight_layout()
plt.show()
##################################################################################################################################

# ==========================================
# EDA LANJUTAN
# ==========================================

from pathlib import Path

# Folder output untuk menyimpan grafik
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# 1. Statistik deskriptif fitur numerik
print("\n" + "=" * 50)
print("STATISTIK DESKRIPTIF")
print("=" * 50)

print(df.describe().T)

# 2. Distribusi fitur kategorikal
print("\n" + "=" * 50)
print("DISTRIBUSI FITUR KATEGORIKAL")
print("=" * 50)

categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.tolist()

for col in categorical_cols:
    if col != "y":
        print(f"\nKolom: {col}")
        print(df[col].value_counts().head(10))

# 3. Distribusi fitur numerik
numeric_cols = df.select_dtypes(
    include="number"
).columns.tolist()

df[numeric_cols].hist(
    figsize=(16, 12),
    bins=30,
    edgecolor="black"
)

plt.suptitle("Distribusi Fitur Numerik", fontsize=16)
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "distribusi_numerik.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

# 4. Perbandingan target yes/no
target_counts = df["y"].value_counts()

print("\n" + "=" * 50)
print("PROPORSI TARGET")
print("=" * 50)

print(
    (df["y"].value_counts(normalize=True) * 100)
    .round(2)
    .astype(str) + "%"
)

# 5. Korelasi antarfitur numerik
plt.figure(figsize=(12, 8))

sns.heatmap(
    df[numeric_cols].corr(),
    annot=True,
    fmt=".2f",
    cmap="coolwarm",
    center=0
)

plt.title("Korelasi Antarfitur Numerik")
plt.tight_layout()

plt.savefig(
    OUTPUT_DIR / "korelasi_numerik.png",
    dpi=150,
    bbox_inches="tight"
)
plt.show()

print("\nEDA lanjutan selesai.")
print(f"Grafik tersimpan di: {OUTPUT_DIR.resolve()}")
