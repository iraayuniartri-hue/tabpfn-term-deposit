
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Load dataset
df = pd.read_csv("data/bank-full.csv", sep=";")

OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

numeric_cols = df.select_dtypes(include="number").columns.tolist()

# Pdays = -1 merupakan kode khusus (belum pernah dihubungi)
analysis_df = df.copy()
analysis_df.loc[analysis_df["pdays"] == -1, "pdays"] = float("nan")

# ==========================================
# 1. SKEWNESS DAN KURTOSIS
# ==========================================
print("\n=== SKEWNESS DAN KURTOSIS ===")

distribution = analysis_df[numeric_cols].agg(
    ["mean", "median", "std", "skew", "kurt"]
).T

print(distribution.round(3).to_string())

distribution.to_csv(OUTPUT_DIR / "statistik_distribusi.csv")

# ==========================================
# 2. OUTLIER DENGAN METODE IQR
# ==========================================
print("\n=== OUTLIER BERDASARKAN IQR ===")

outlier_results = []

for col in numeric_cols:
    values = analysis_df[col].dropna()

    q1 = values.quantile(0.25)
    q3 = values.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    count = ((values < lower) | (values > upper)).sum()

    outlier_results.append({
        "feature": col,
        "lower_bound": lower,
        "upper_bound": upper,
        "outlier_count": count,
        "outlier_percentage": count / len(values) * 100
    })

outlier_df = pd.DataFrame(outlier_results)

print(outlier_df.round(2).to_string(index=False))

outlier_df.to_csv(
    OUTPUT_DIR / "outlier_iqr.csv",
    index=False
)

# ==========================================
# 3. BOXPLOT
# ==========================================
for col in numeric_cols:
    plt.figure(figsize=(8, 4))
    sns.boxplot(x=analysis_df[col])
    plt.title(f"Boxplot {col}")
    plt.tight_layout()

    plt.savefig(
        OUTPUT_DIR / f"boxplot_{col}.png",
        dpi=150,
        bbox_inches="tight"
    )

    plt.close()

print("\nAnalisis selesai.")
print("File hasil tersimpan di folder output.")
