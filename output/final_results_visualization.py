
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"

FIGURES.mkdir(parents=True, exist_ok=True)

# Results from the shared held-out test set.
data = [
    {
        "Model": "Logistic Regression",
        "Accuracy": 0.8604,
        "Precision": 0.4113,
        "Recall": 0.4471,
        "F1-score": 0.4284,
        "ROC-AUC": 0.7611,
        "PR-AUC": 0.3939,
        "Brier Score": 0.1813,
        "Training Time (s)": 0.08,
        "Inference Time (s)": 0.02,
    },
    {
        "Model": "CatBoost",
        "Accuracy": 0.8723,
        "Precision": 0.4507,
        "Recall": 0.4187,
        "F1-score": 0.4341,
        "ROC-AUC": 0.7572,
        "PR-AUC": 0.3879,
        "Brier Score": 0.1167,
        "Training Time (s)": 18.32,
        "Inference Time (s)": 0.04,
    },
    {
        "Model": "TabPFN 3.5-Fast",
        "Accuracy": 0.8801,
        "Precision": 0.4880,
        "Recall": 0.4981,
        "F1-score": 0.4930,
        "ROC-AUC": 0.7970,
        "PR-AUC": 0.4560,
        "Brier Score": 0.0804,
        "Training Time (s)": 0.23,
        "Inference Time (s)": 23.22,
    },
]

df = pd.DataFrame(data)

# Save final metric table.
table_path = RESULTS / "final_model_comparison.csv"
df.to_csv(table_path, index=False)

print("\nFINAL MODEL COMPARISON")
print("=" * 105)
print(df.round(4).to_string(index=False))
print(f"\nSaved: {table_path}")


def bar_chart(metric, title, ylabel, filename, decimals=3):
    fig, ax = plt.subplots(figsize=(9, 5))

    bars = ax.bar(df["Model"], df[metric])
    ax.set_title(title)
    ax.set_ylabel(ylabel)
    ax.set_xlabel("Model")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.bar_label(bars, fmt=f"%.{decimals}f", padding=3)
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()

    path = FIGURES / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


# Predictive performance.
bar_chart(
    "F1-score",
    "F1-score Comparison",
    "F1-score",
    "f1_score_comparison.png",
)

bar_chart(
    "PR-AUC",
    "Precision-Recall AUC Comparison",
    "PR-AUC",
    "pr_auc_comparison.png",
)

bar_chart(
    "ROC-AUC",
    "ROC-AUC Comparison",
    "ROC-AUC",
    "roc_auc_comparison.png",
)

# Runtime charts use a logarithmic scale because inference times
# differ substantially between models.
def runtime_chart(metric, title, filename):
    fig, ax = plt.subplots(figsize=(9, 5))
    bars = ax.bar(df["Model"], df[metric])

    ax.set_title(title)
    ax.set_ylabel("Seconds (log scale)")
    ax.set_yscale("log")
    ax.set_xlabel("Model")
    ax.grid(axis="y", alpha=0.25)
    ax.set_axisbelow(True)

    ax.bar_label(bars, fmt="%.2f", padding=3)
    ax.tick_params(axis="x", rotation=10)
    fig.tight_layout()

    path = FIGURES / filename
    fig.savefig(path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {path}")


runtime_chart(
    "Training Time (s)",
    "Model Training Time Comparison",
    "training_time_comparison.png",
)

runtime_chart(
    "Inference Time (s)",
    "Model Inference Time Comparison",
    "inference_time_comparison.png",
)

print("\nAll tables and figures have been generated.")
