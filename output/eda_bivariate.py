
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

df = pd.read_csv("data/bank-full.csv", sep=";")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

# Fitur numerik
numeric_cols = df.select_dtypes(include="number").columns.tolist()

# ==========================================
# 1. PERBANDINGAN FITUR NUMERIK BERDASARKAN TARGET
# ==========================================
print("\n=== NUMERIC FEATURES BY TARGET ===")

summary = df.groupby("y")[numeric_cols].agg(
    ["mean", "median", "std"]
)

print(summary.round(2).to_string())

summary.to_csv(OUTPUT_DIR / "bivariate_numeric_summary.csv")

# ==========================================
# 2. VISUALISASI NUMERIK VS TARGET
# ==========================================
for col in numeric_cols:
    plt.figure(figsize=(8, 5))

    sns.boxplot(
        data=df,
        x="y",
        y=col,
        showfliers=False
    )

    plt.title(f"{col} berdasarkan status berlangganan")
    plt.xlabel("Term deposit subscription")
    plt.ylabel(col)
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"bivariate_{col}_target.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

# ==========================================
# 3. PROPORSI TARGET PADA FITUR KATEGORIKAL
# ==========================================
categorical_cols = df.select_dtypes(
    include=["object", "category"]
).columns.drop("y").tolist()

for col in categorical_cols:
    print(f"\n=== PROPORSI TARGET BERDASARKAN {col.upper()} ===")

    proportion = pd.crosstab(
        df[col],
        df["y"],
        normalize="index"
    ) * 100

    print(proportion.round(2).to_string())

    proportion.to_csv(
        OUTPUT_DIR / f"bivariate_{col}_target.csv"
    )

print("\nBivariate analysis selesai.")
