
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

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
# 2. TECHNICAL MISSING VALUES
# ==================================================

missing = pd.DataFrame({
    "missing_count": df.isnull().sum(),
    "missing_percentage": df.isnull().mean() * 100
})

missing = missing.sort_values(
    "missing_percentage",
    ascending=False
)

print("\n=== TECHNICAL MISSING VALUES ===")
print(missing.to_string())

missing.to_csv(
    OUTPUT_DIR / "technical_missing_values.csv"
)

# ==================================================
# 3. UNKNOWN VALUES
# ==================================================

unknown_results = []

for col in df.select_dtypes(include="object").columns:

    count = (
        df[col]
        .astype(str)
        .str.lower()
        .eq("unknown")
        .sum()
    )

    if count > 0:
        unknown_results.append({
            "feature": col,
            "unknown_count": count,
            "unknown_percentage": count / len(df) * 100
        })

unknown_df = pd.DataFrame(unknown_results)

unknown_df = unknown_df.sort_values(
    "unknown_percentage",
    ascending=False
)

print("\n=== UNKNOWN VALUES ===")
print(unknown_df.to_string(index=False))

unknown_df.to_csv(
    OUTPUT_DIR / "unknown_values.csv",
    index=False
)

# ==================================================
# 4. UNKNOWN DISTRIBUTION BY TARGET
# ==================================================

print("\n=== UNKNOWN DISTRIBUTION BY TARGET ===")

for col in unknown_df["feature"]:

    temp = df.copy()

    temp["status"] = np.where(
        temp[col].astype(str).str.lower().eq("unknown"),
        "unknown",
        "known"
    )

    result = pd.crosstab(
        temp["status"],
        temp["y"],
        normalize="index"
    ) * 100

    print(f"\nFeature: {col}")
    print(result.round(2))

# ==================================================
# 5. VISUALIZATION
# ==================================================

if not unknown_df.empty:

    plt.figure(figsize=(10, 6))

    sns.barplot(
        data=unknown_df,
        x="unknown_percentage",
        y="feature"
    )

    plt.title("Persentase Unknown Values")
    plt.xlabel("Persentase (%)")
    plt.ylabel("Fitur")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / "unknown_distribution.png",
        dpi=300
    )

    plt.show()

print("\nAnalisis missingness selesai.")
print("Hasil tersimpan di folder output.")
