
from pathlib import Path
import pandas as pd

PROJECT_DIR = Path(__file__).resolve().parents[1]
INPUT = PROJECT_DIR / "results" / "train_size_stability.csv"
OUTPUT = PROJECT_DIR / "results" / "paired_comparison_summary.csv"

df = pd.read_csv(INPUT)

metrics = ["F1-score", "PR-AUC"]
model_a = "TabPFN_3.5_Fast"
models_b = [
    "LogisticRegression_balanced",
    "CatBoost_Balanced",
]
keys = ["Seed", "Training Samples"]

# Validasi kolom dan data
required = keys + ["Model"] + metrics
missing = [col for col in required if col not in df.columns]

if missing:
    raise ValueError(f"Kolom tidak ditemukan: {missing}")

if df.duplicated(keys + ["Model"]).any():
    raise ValueError("Ada hasil duplikat untuk kombinasi seed, ukuran, dan model.")

expected_models = [model_a] + models_b
if not set(expected_models).issubset(set(df["Model"])):
    raise ValueError("Ada model yang tidak ditemukan di file hasil.")

rows = []

for metric in metrics:
    pivot = df.pivot(
        index=keys,
        columns="Model",
        values=metric,
    )

    for baseline in models_b:
        pair = pivot[[model_a, baseline]].dropna()
        diff = pair[model_a] - pair[baseline]

        for (seed, n), value in diff.items():
            rows.append({
                "Metric": metric,
                "Comparison": f"{model_a} vs {baseline}",
                "Seed": seed,
                "Training Samples": n,
                "Difference": value,
            })

differences = pd.DataFrame(rows)

summary = (
    differences
    .groupby(["Metric", "Comparison", "Training Samples"])
    ["Difference"]
    .agg(["count", "mean", "std", "min", "max"])
    .reset_index()
    .rename(columns={
        "count": "Number of Seeds",
        "mean": "Mean Difference",
        "std": "SD Difference",
        "min": "Minimum Difference",
        "max": "Maximum Difference",
    })
)

OUTPUT.parent.mkdir(parents=True, exist_ok=True)
summary.to_csv(OUTPUT, index=False)

print("\n=== RINGKASAN SELISIH ===")
print(summary.round(4).to_string(index=False))
print(f"\nFile tersimpan: {OUTPUT}")
