
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay


# =====================================================
# 1. PATH
# =====================================================
PROJECT_DIR = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_DIR / "results"
FIGURES_DIR = RESULTS_DIR / "figures"
FIGURES_DIR.mkdir(parents=True, exist_ok=True)

COMPARISON_PATH = RESULTS_DIR / "final_test_comparison.csv"
PREDICTIONS_PATH = RESULTS_DIR / "final_test_predictions.csv"

if not COMPARISON_PATH.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {COMPARISON_PATH}"
    )

if not PREDICTIONS_PATH.exists():
    raise FileNotFoundError(
        f"File tidak ditemukan: {PREDICTIONS_PATH}"
    )

results = pd.read_csv(COMPARISON_PATH)
predictions = pd.read_csv(PREDICTIONS_PATH)

print("=" * 75)
print("VISUALISASI HASIL EKSPERIMEN")
print("=" * 75)

print("\nModel yang ditemukan:")
print(results["Model"].to_string(index=False))


# =====================================================
# 2. METRIC COMPARISON CHARTS
# =====================================================
metric_columns = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
]

metric_labels = [
    "Accuracy",
    "Precision",
    "Recall",
    "F1-score",
    "ROC-AUC",
    "PR-AUC",
]

# Grafik 1: metrik performa
fig, ax = plt.subplots(figsize=(12, 6))

x = np.arange(len(metric_columns))
n_models = len(results)
bar_width = 0.8 / n_models

for i, (_, row) in enumerate(results.iterrows()):
    values = [row[col] for col in metric_columns]
    positions = x - 0.4 + bar_width / 2 + i * bar_width

    ax.bar(
        positions,
        values,
        width=bar_width,
        label=row["Model"],
    )

ax.set_title("Perbandingan Performa Model pada Test Set")
ax.set_ylabel("Score")
ax.set_xticks(x)
ax.set_xticklabels(metric_labels)
ax.set_ylim(0, 1)
ax.legend(loc="best", fontsize=8)
ax.grid(axis="y", alpha=0.25)

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "performance_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# =====================================================
# 3. F1-SCORE COMPARISON
# =====================================================
f1_results = results.sort_values(
    "F1-score", ascending=False
)

fig, ax = plt.subplots(figsize=(9, 5))

bars = ax.bar(
    f1_results["Model"],
    f1_results["F1-score"],
)

ax.set_title("Perbandingan F1-score pada Test Set")
ax.set_ylabel("F1-score")
ax.set_ylim(0, 1)
ax.tick_params(axis="x", rotation=15)
ax.grid(axis="y", alpha=0.25)

for bar, value in zip(bars, f1_results["F1-score"]):
    ax.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height() + 0.015,
        f"{value:.4f}",
        ha="center",
        va="bottom",
    )

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "f1_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# =====================================================
# 4. CONFUSION MATRICES
# =====================================================
model_names = results["Model"].tolist()

fig, axes = plt.subplots(
    1,
    len(model_names),
    figsize=(5 * len(model_names), 4.5),
)

if len(model_names) == 1:
    axes = [axes]

for ax, model_name in zip(axes, model_names):
    subset = predictions[
        predictions["Model"] == model_name
    ]

    cm = confusion_matrix(
        subset["Actual"],
        subset["Predicted"],
        labels=[0, 1],
    )

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No subscription", "Subscription"],
    )

    display.plot(
        ax=ax,
        values_format="d",
        colorbar=False,
    )

    ax.set_title(model_name)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("Actual label")

fig.suptitle(
    "Confusion Matrix pada Test Set",
    fontsize=14,
)

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "confusion_matrices.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# =====================================================
# 5. TRAINING AND INFERENCE TIME
# =====================================================
time_columns = [
    "Training Time (s)",
    "Test Inference Time (s)",
]

time_labels = [
    "Training",
    "Test inference",
]

fig, axes = plt.subplots(1, 2, figsize=(12, 5))

for ax, column, title in zip(
    axes,
    time_columns,
    time_labels,
):
    sorted_results = results.sort_values(
        column, ascending=True
    )

    bars = ax.bar(
        sorted_results["Model"],
        sorted_results[column],
    )

    ax.set_title(f"Waktu {title}")
    ax.set_ylabel("Detik")
    ax.tick_params(axis="x", rotation=15)
    ax.grid(axis="y", alpha=0.25)

    for bar, value in zip(
        bars, sorted_results[column]
    ):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f"{value:.2f}",
            ha="center",
            va="bottom",
            fontsize=8,
        )

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "runtime_comparison.png",
    dpi=300,
    bbox_inches="tight",
)
plt.close(fig)


# =====================================================
# 6. CONFUSION MATRIX SUMMARY
# =====================================================
summary_rows = []

for model_name in model_names:
    subset = predictions[
        predictions["Model"] == model_name
    ]

    cm = confusion_matrix(
        subset["Actual"],
        subset["Predicted"],
        labels=[0, 1],
    )

    tn, fp, fn, tp = cm.ravel()

    summary_rows.append({
        "Model": model_name,
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "TP": int(tp),
    })

confusion_summary = pd.DataFrame(summary_rows)

confusion_summary.to_csv(
    RESULTS_DIR / "confusion_matrix_summary.csv",
    index=False,
)


# =====================================================
# 7. AUTOMATIC SUMMARY
# =====================================================
best_f1 = results.loc[results["F1-score"].idxmax()]
best_roc = results.loc[results["ROC-AUC"].idxmax()]
best_pr = results.loc[results["PR-AUC"].idxmax()]
best_brier = results.loc[results["Brier Score"].idxmin()]
fastest_train = results.loc[
    results["Training Time (s)"].idxmin()
]
fastest_inference = results.loc[
    results["Test Inference Time (s)"].idxmin()
]

print("\n" + "=" * 75)
print("RINGKASAN HASIL")
print("=" * 75)

print(
    f"F1-score tertinggi : {best_f1['Model']} "
    f"({best_f1['F1-score']:.4f})"
)
print(
    f"ROC-AUC tertinggi : {best_roc['Model']} "
    f"({best_roc['ROC-AUC']:.4f})"
)
print(
    f"PR-AUC tertinggi  : {best_pr['Model']} "
    f"({best_pr['PR-AUC']:.4f})"
)
print(
    f"Brier Score terendah: {best_brier['Model']} "
    f"({best_brier['Brier Score']:.4f})"
)
print(
    f"Training tercepat : {fastest_train['Model']} "
    f"({fastest_train['Training Time (s)']:.4f} detik)"
)
print(
    f"Inferensi tercepat: {fastest_inference['Model']} "
    f"({fastest_inference['Test Inference Time (s)']:.4f} detik)"
)

print("\nRingkasan confusion matrix:")
print(confusion_summary.to_string(index=False))

print("\nFile grafik tersimpan di:")
print(FIGURES_DIR)

print("\nFile ringkasan confusion matrix:")
print(RESULTS_DIR / "confusion_matrix_summary.csv")

print("\nVisualisasi selesai.")
