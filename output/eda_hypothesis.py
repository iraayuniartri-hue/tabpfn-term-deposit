
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import mannwhitneyu, chi2_contingency

# ==========================================
# 1. LOAD DATASET
# ==========================================
DATA_PATH = Path("data") / "bank-full.csv"
OUTPUT_DIR = Path("output")
OUTPUT_DIR.mkdir(exist_ok=True)

df = pd.read_csv(DATA_PATH, sep=";")

numeric_cols = df.select_dtypes(include="number").columns.tolist()

categorical_cols = [
    col for col in df.columns
    if col != "y" and col not in numeric_cols
]

# ==========================================
# 2. BENJAMINI-HOCHBERG FDR
# ==========================================
def benjamini_hochberg(p_values):
    p = np.asarray(p_values, dtype=float)
    n = len(p)

    order = np.argsort(p)
    ranked = p[order]

    adjusted = ranked * n / np.arange(1, n + 1)
    adjusted = np.minimum.accumulate(adjusted[::-1])[::-1]
    adjusted = np.clip(adjusted, 0, 1)

    result = np.empty(n)
    result[order] = adjusted

    return result

# ==========================================
# 3. MANN-WHITNEY U TEST
# ==========================================
numeric_results = []

for col in numeric_cols:
    no = df.loc[df["y"] == "no", col].dropna()
    yes = df.loc[df["y"] == "yes", col].dropna()

    test = mannwhitneyu(
        yes,
        no,
        alternative="two-sided"
    )

    # Rank-biserial correlation
    effect = (
        2 * test.statistic / (len(yes) * len(no))
    ) - 1

    numeric_results.append({
        "feature": col,
        "median_no": no.median(),
        "median_yes": yes.median(),
        "p_value": test.pvalue,
        "rank_biserial": effect
    })

numeric_result = pd.DataFrame(numeric_results)

numeric_result["p_adjusted"] = benjamini_hochberg(
    numeric_result["p_value"]
)

numeric_result["significant"] = (
    numeric_result["p_adjusted"] < 0.05
)

print("\n=== MANN-WHITNEY U TEST ===")
print(numeric_result.round(5).to_string(index=False))

numeric_result.to_csv(
    OUTPUT_DIR / "hypothesis_numeric.csv",
    index=False
)

# ==========================================
# 4. CHI-SQUARE TEST
# ==========================================
categorical_results = []

for col in categorical_cols:
    table = pd.crosstab(df[col], df["y"])

    chi2, p_value, dof, expected = chi2_contingency(table)

    n = table.to_numpy().sum()
    rows, cols = table.shape

    cramer_v = np.sqrt(
        chi2 / (n * min(rows - 1, cols - 1))
    )

    categorical_results.append({
        "feature": col,
        "chi2": chi2,
        "dof": dof,
        "p_value": p_value,
        "cramers_v": cramer_v,
        "min_expected": expected.min()
    })

categorical_result = pd.DataFrame(categorical_results)

categorical_result["p_adjusted"] = benjamini_hochberg(
    categorical_result["p_value"]
)

categorical_result["significant"] = (
    categorical_result["p_adjusted"] < 0.05
)

print("\n=== CHI-SQUARE TEST ===")
print(categorical_result.round(5).to_string(index=False))

categorical_result.to_csv(
    OUTPUT_DIR / "hypothesis_categorical.csv",
    index=False
)

print("\nUji hipotesis selesai.")
print("Hasil tersimpan di folder output.")
