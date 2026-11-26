
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# Lokasi dataset
PROJECT_DIR = Path(__file__).resolve().parents[1]
DATA_PATH = PROJECT_DIR / "data" / "bank-full.csv"

# Load data
df = pd.read_csv(DATA_PATH, sep=";")
jumlah_awal = len(df)

# Hapus duplikat
df = df.drop_duplicates().copy()

# Pisahkan fitur dan target
# duration dihapus karena prediksi dilakukan sebelum telepon
X = df.drop(columns=["y", "duration"])
y = df["y"].map({"no": 0, "yes": 1})

# Pastikan target berhasil dikonversi
assert y.notna().all(), "Ada target yang gagal dikonversi."

# Pembagian data konsisten untuk seluruh model
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y,
)

print("=" * 45)
print("PREPROCESSING SELESAI")
print("=" * 45)
print(f"Data awal       : {jumlah_awal}")
print(f"Data setelah deduplikasi: {len(df)}")
print(f"Duplikat dihapus: {jumlah_awal - len(df)}")
print(f"Jumlah fitur    : {X.shape[1]}")
print(f"Training        : {X_train.shape}")
print(f"Testing         : {X_test.shape}")

print("\nDistribusi target keseluruhan:")
print(y.value_counts().rename(index={0: "no", 1: "yes"}))
print("\nProporsi target:")
print(y.value_counts(normalize=True).round(4))

print("\nKolom fitur:")
print(X.columns.tolist())

print("\nKolom duration sudah dihapus:", "duration" not in X.columns)
