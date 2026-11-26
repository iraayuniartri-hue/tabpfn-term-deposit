
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score


# ============================================================
# CONFIGURATION
# ============================================================
ROOT = Path(__file__).resolve().parent.parent
INPUT_FILE = ROOT / "results" / "paired_test_predictions.csv"
OUTPUT_FILE = ROOT / "results" / "paired_permutation_holm.csv"

N_PERMUTATIONS = 20_000
RANDOM_SEED = 42
BATCH_SIZE = 200


def find_column(df, candidates):
    """Find a column without depending on capitalization."""
    normalized = {str(c).strip().lower(): c for c in df.columns}
    for candidate in candidates:
        if candidate.lower() in normalized:
            return normalized[candidate.lower()]
    raise ValueError(
        f"Column not found. Expected one of {candidates}. "
        f"Available columns: {list(df.columns)}"
    )


def find_model_name(values, keyword):
    matches = [
        value for value in values
        if keyword.lower() in str(value).lower()
    ]
    if len(matches) != 1:
        raise ValueError(
            f"Expected exactly one model containing '{keyword}', "
            f"but found: {matches}"
        )
    return matches[0]


def holm_adjust(p_values):
    """Holm-Bonferroni adjusted p-values."""
    p_values = np.asarray(p_values, dtype=float)
    m = len(p_values)
    order = np.argsort(p_values)
    sorted_p = p_values[order]

    adjusted_sorted = np.maximum.accumulate(
        (m - np.arange(m)) * sorted_p
    )
    adjusted_sorted = np.minimum(adjusted_sorted, 1.0)

    adjusted = np.empty(m, dtype=float)
    adjusted[order] = adjusted_sorted
    return adjusted


def paired_permutation_test(
    y_true, pred_a, pred_b, rng,
    n_permutations=N_PERMUTATIONS,
    batch_size=BATCH_SIZE,
):
    """
    Approximate paired randomization test.
    Predictions are swapped between models independently
    for each test observation.
    """
    observed_a = f1_score(y_true, pred_a, zero_division=0)
    observed_b = f1_score(y_true, pred_b, zero_division=0)
    observed_diff = observed_a - observed_b

    extreme = 0
    n = len(y_true)
    y = y_true.astype(bool)

    start = 0
    while start < n_permutations:
        batch = min(batch_size, n_permutations - start)

        # Randomly swap model predictions for each observation.
        swap = rng.random((batch, n)) < 0.5

        a_perm = np.where(swap, pred_b, pred_a).astype(bool)
        b_perm = np.where(swap, pred_a, pred_b).astype(bool)

        # Calculate F1 in a vectorized manner.
        tp_a = np.sum(a_perm & y, axis=1)
        fp_a = np.sum(a_perm & ~y, axis=1)
        fn_a = np.sum(~a_perm & y, axis=1)
        denom_a = 2 * tp_a + fp_a + fn_a
        f1_a = np.divide(
            2 * tp_a, denom_a,
            out=np.zeros(batch, dtype=float),
            where=denom_a != 0,
        )

        tp_b = np.sum(b_perm & y, axis=1)
        fp_b = np.sum(b_perm & ~y, axis=1)
        fn_b = np.sum(~b_perm & y, axis=1)
        denom_b = 2 * tp_b + fp_b + fn_b
        f1_b = np.divide(
            2 * tp_b, denom_b,
            out=np.zeros(batch, dtype=float),
            where=denom_b != 0,
        )

        perm_diffs = f1_a - f1_b
        extreme += np.count_nonzero(
            np.abs(perm_diffs) >= abs(observed_diff)
        )
        start += batch

    # Plus-one correction prevents a zero Monte Carlo p-value.
    p_value = (extreme + 1) / (n_permutations + 1)

    return observed_a, observed_b, observed_diff, p_value


def main():
    if not INPUT_FILE.exists():
        raise FileNotFoundError(f"Input file not found: {INPUT_FILE}")

    df = pd.read_csv(INPUT_FILE)

    model_col = find_column(df, ["model", "method", "classifier"])
    target_col = find_column(df, ["y_true", "true", "actual", "target"])
    pred_col = find_column(
        df, ["prediction", "y_pred", "pred", "predicted"]
    )

    model_names = df[model_col].dropna().unique().tolist()

    tabpfn_name = find_model_name(model_names, "TabPFN")
    lr_name = find_model_name(model_names, "Logistic")
    cat_name = find_model_name(model_names, "CatBoost")

    # Ensure predictions are aligned by test observation.
    id_candidates = ["row_index", "sample_id", "index", "id"]
    id_col = next(
        (c for c in df.columns if str(c).lower() in id_candidates),
        None,
    )

    if id_col is None:
        raise ValueError(
            "No test-observation ID column found. "
            "Add the same row_index/sample_id to each model's predictions "
            "so predictions can be paired correctly."
        )

    wide = df.pivot(
        index=id_col,
        columns=model_col,
        values=[target_col, pred_col],
    )

    y_table = wide[target_col]
    pred_table = wide[pred_col]

    required_models = [tabpfn_name, lr_name, cat_name]
    for model in required_models:
        if model not in pred_table.columns or model not in y_table.columns:
            raise ValueError(f"Missing predictions for model: {model}")

    # Confirm all models use the same true labels.
    y_ref = y_table[tabpfn_name]
    if y_table[required_models].isna().any().any():
        raise ValueError("Some test observations are missing for a model.")
    if not y_table[required_models].eq(y_ref, axis=0).all().all():
        raise ValueError("The models do not share identical true labels.")

    y_true = y_ref.to_numpy(dtype=int)
    predictions = {
        model: pred_table[model].to_numpy(dtype=int)
        for model in required_models
    }

    rng = np.random.default_rng(RANDOM_SEED)

    comparisons = [
        (tabpfn_name, lr_name),
        (tabpfn_name, cat_name),
    ]

    results = []
    for model_a, model_b in comparisons:
        f1_a, f1_b, diff, p_value = paired_permutation_test(
            y_true,
            predictions[model_a],
            predictions[model_b],
            rng,
        )

        results.append({
            "model_a": model_a,
            "model_b": model_b,
            "f1_model_a": f1_a,
            "f1_model_b": f1_b,
            "f1_difference": diff,
            "permutations": N_PERMUTATIONS,
            "permutation_p_value": p_value,
        })

    result_df = pd.DataFrame(results)
    result_df["holm_adjusted_p_value"] = holm_adjust(
        result_df["permutation_p_value"].to_numpy()
    )
    result_df["significant_holm_0_05"] = (
        result_df["holm_adjusted_p_value"] < 0.05
    )

    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    result_df.to_csv(OUTPUT_FILE, index=False)

    print("\nPAIRED PERMUTATION TEST + HOLM CORRECTION")
    print("=" * 65)
    print(result_df.to_string(index=False, float_format=lambda x: f"{x:.6f}"))
    print(f"\nSaved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    main()
