from __future__ import annotations

from io import StringIO

import numpy as np
import pandas as pd

from src import math_tasks, numpy_tasks, pandas_tasks
from src.utils import (
    DATA_PROCESSED,
    FIGURES_DIR,
    RESULTS_PATH,
    TABLES_DIR,
    ensure_output_dirs,
    load_raw_data,
)


def main() -> None:
    ensure_output_dirs()

    df_raw = load_raw_data()
    df_clean = pandas_tasks.q2_cleaning(df_raw)
    DATA_PROCESSED.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(DATA_PROCESSED, index=False)

    # Pandas module outputs
    info_buf = StringIO()
    df_raw.info(buf=info_buf)
    df_raw.describe().to_csv(TABLES_DIR / "describe_raw.csv")

    smoking_group = pandas_tasks.q3_group_smoking(df_clean)
    smoking_group.to_csv(TABLES_DIR / "smoking_group.csv")

    pivot_work_type = pandas_tasks.q6_pivot_work_type(df_clean)
    pivot_work_type.to_csv(TABLES_DIR / "work_type_pivot.csv")

    age_groups = pandas_tasks.q7_age_groups(df_clean)
    age_groups.to_csv(TABLES_DIR / "age_groups.csv")

    bmi_groups = pandas_tasks.q8_bmi_categories(df_clean)
    bmi_groups.to_csv(TABLES_DIR / "bmi_groups.csv")

    pandas_tasks.q5_basic_visuals(df_clean)
    pandas_tasks.q9_advanced_visuals(df_clean)

    glucose_bmi_corr = pandas_tasks.q4_glucose_bmi_ratio(df_clean)
    encoded = pandas_tasks.q10_one_hot_encode(df_clean)
    encoded.head(20).to_csv(TABLES_DIR / "encoded_sample.csv", index=False)

    # NumPy module outputs
    q1 = numpy_tasks.q1_load_numeric_array(df_clean)
    arr = q1["array"]
    q2 = numpy_tasks.q2_summary_stats(arr)
    q3 = numpy_tasks.q3_minmax_scale(arr)
    np.savetxt(TABLES_DIR / "minmax_scaled_sample.csv", q3[:20], delimiter=",")

    q4 = numpy_tasks.q4_boolean_filter(df_clean)
    q4.to_csv(TABLES_DIR / "age_over_50_high_glucose.csv", index=False)

    q5 = numpy_tasks.q5_correlation_matrix(arr)
    np.savetxt(TABLES_DIR / "correlation_matrix.csv", q5, delimiter=",")

    q6 = numpy_tasks.q6_pairwise_euclidean(arr[:200])
    np.savetxt(TABLES_DIR / "pairwise_distances_sample.csv", q6, delimiter=",")

    q7 = numpy_tasks.q7_compare_scalers(arr)
    q8 = numpy_tasks.q8_cosine_similarity(arr)
    q9 = numpy_tasks.q9_pca_projection(arr)
    np.savetxt(TABLES_DIR / "pca_projection.csv", q9["projected"][:200], delimiter=",")

    q10 = numpy_tasks.q10_batch_means(arr)
    np.savetxt(TABLES_DIR / "batch_means.csv", q10, delimiter=",")

    # Math module outputs
    m1 = math_tasks.q1_matrix_shape_rank(df_clean)
    m2 = math_tasks.q2_linear_regression_weights(df_clean)
    m3 = math_tasks.q3_base_and_conditional_probs(df_clean)
    m4 = math_tasks.q4_mse_gradient(df_clean, m2["weights"])
    m5 = math_tasks.q5_variance_covariance(df_clean)
    m6 = math_tasks.q6_cov_eigen(df_clean)
    m7 = math_tasks.q7_svd(df_clean)
    m8 = math_tasks.q8_gradient_descent(df_clean)
    m9 = math_tasks.q9_bayes_diabetes(df_clean)
    m10 = math_tasks.q10_regularization(df_clean)

    np.savetxt(TABLES_DIR / "cov_eigenvalues.csv", m6["eigenvalues"], delimiter=",")

    loss = m8["losses"]
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7, 5))
    plt.plot(loss)
    plt.title("Gradient Descent Loss")
    plt.xlabel("Iteration")
    plt.ylabel("MSE")
    plt.tight_layout()
    plt.savefig(FIGURES_DIR / "gd_loss.png", dpi=150)
    plt.close()

    results = []
    results.append("PANDAS OVERVIEW")
    results.append(info_buf.getvalue())
    results.append(f"glucose_to_bmi_ratio corr with stroke: {glucose_bmi_corr:.4f}")
    results.append("")

    results.append("NUMPY TASKS")
    results.append(f"array shape: {q1['shape']}, dtype: {q1['dtype']}")
    results.append(f"mean: {q2['mean']}")
    results.append(f"median: {q2['median']}")
    results.append(f"std: {q2['std']}")
    results.append(f"scaler comparison: {q7}")
    results.append(f"cosine similarity (row 0 vs 1): {q8:.4f}")
    results.append("")

    results.append("MATH TASKS")
    results.append(f"matrix shape: {m1['shape']}, rank: {m1['rank']}")
    results.append(f"linear regression weights: {m2['weights']}")
    results.append(f"linear regression mse: {m2['mse']:.6f}")
    results.append(f"base/conditional probs: {m3}")
    results.append(f"mse gradient: {m4}")
    results.append(f"variance/covariance: {m5}")
    results.append(f"svd shapes: {m7}")
    results.append(f"bayes results: {m9}")
    results.append(f"ridge/lasso: {m10}")

    RESULTS_PATH.write_text("\n".join(results), encoding="utf-8")


if __name__ == "__main__":
    main()
