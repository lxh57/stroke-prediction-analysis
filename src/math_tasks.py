from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import Lasso, Ridge
from sklearn.metrics import mean_squared_error

from .utils import get_numeric_array, train_test_split_numpy


def q1_matrix_shape_rank(df: pd.DataFrame) -> dict:
    x = get_numeric_array(df)
    return {"shape": x.shape, "rank": int(np.linalg.matrix_rank(x))}


def _design_matrix(df: pd.DataFrame) -> np.ndarray:
    x = df[["age", "avg_glucose_level"]].to_numpy(dtype=float)
    ones = np.ones((x.shape[0], 1))
    return np.hstack([ones, x])


def q2_linear_regression_weights(df: pd.DataFrame) -> dict:
    x = _design_matrix(df)
    y = df["stroke"].to_numpy(dtype=float)
    weights = np.linalg.pinv(x.T @ x) @ x.T @ y
    preds = x @ weights
    mse = float(np.mean((preds - y) ** 2))
    return {"weights": weights, "mse": mse}


def q3_base_and_conditional_probs(df: pd.DataFrame) -> dict:
    total = len(df)
    stroke_rate = df["stroke"].mean()
    prob_hyper = df["hypertension"].mean()
    prob_heart = df["heart_disease"].mean()
    prob_stroke_given_hyper = df.loc[df["hypertension"] == 1, "stroke"].mean()
    prob_stroke_given_heart = df.loc[df["heart_disease"] == 1, "stroke"].mean()
    return {
        "p_stroke": float(stroke_rate),
        "p_hypertension": float(prob_hyper),
        "p_heart_disease": float(prob_heart),
        "p_stroke_given_hypertension": float(prob_stroke_given_hyper),
        "p_stroke_given_heart_disease": float(prob_stroke_given_heart),
        "total": total,
    }


def q4_mse_gradient(df: pd.DataFrame, weights: np.ndarray) -> np.ndarray:
    x = _design_matrix(df)
    y = df["stroke"].to_numpy(dtype=float)
    preds = x @ weights
    grad = (2 / x.shape[0]) * (x.T @ (preds - y))
    return grad


def q5_variance_covariance(df: pd.DataFrame) -> dict:
    glucose = df["avg_glucose_level"].to_numpy(dtype=float)
    age = df["age"].to_numpy(dtype=float)
    variance = float(np.var(glucose))
    cov = float(np.cov(glucose, age, bias=True)[0, 1])
    return {"variance_glucose": variance, "cov_glucose_age": cov}


def q6_cov_eigen(df: pd.DataFrame) -> dict:
    x = get_numeric_array(df)
    cov = np.cov(x, rowvar=False)
    eig_vals, eig_vecs = np.linalg.eigh(cov)
    order = np.argsort(eig_vals)[::-1]
    return {"covariance": cov, "eigenvalues": eig_vals[order], "eigenvectors": eig_vecs[:, order]}


def q7_svd(df: pd.DataFrame) -> dict:
    x = get_numeric_array(df)
    u, s, vt = np.linalg.svd(x, full_matrices=False)
    return {"u_shape": u.shape, "s_shape": s.shape, "vt_shape": vt.shape}


def q8_gradient_descent(df: pd.DataFrame, lr: float = 1e-5, epochs: int = 2000) -> dict:
    x = _design_matrix(df)
    y = df["stroke"].to_numpy(dtype=float)
    weights = np.zeros(x.shape[1])
    losses = []
    for _ in range(epochs):
        preds = x @ weights
        error = preds - y
        loss = np.mean(error ** 2)
        losses.append(loss)
        grad = (2 / x.shape[0]) * (x.T @ error)
        weights -= lr * grad
    return {"weights": weights, "losses": np.array(losses)}


def q9_bayes_diabetes(df: pd.DataFrame) -> dict:
    glucose = df["avg_glucose_level"]
    bins = pd.cut(
        glucose,
        bins=[0, 140, 200, np.inf],
        labels=["Normal", "Prediabetic", "Diabetic"],
        right=False,
    )
    df_local = df.copy()
    df_local["glucose_bin"] = bins
    p_diabetic = (df_local["glucose_bin"] == "Diabetic").mean()
    p_stroke = df_local["stroke"].mean()
    p_diabetic_given_stroke = (
        df_local.loc[df_local["stroke"] == 1, "glucose_bin"] == "Diabetic"
    ).mean()
    p_stroke_given_diabetic = (p_diabetic_given_stroke * p_stroke) / p_diabetic if p_diabetic else 0.0
    return {
        "p_diabetic": float(p_diabetic),
        "p_stroke": float(p_stroke),
        "p_diabetic_given_stroke": float(p_diabetic_given_stroke),
        "p_stroke_given_diabetic": float(p_stroke_given_diabetic),
    }


def q10_regularization(df: pd.DataFrame) -> dict:
    x = df[["age", "avg_glucose_level"]].to_numpy(dtype=float)
    y = df["stroke"].to_numpy(dtype=float)
    x_train, x_test, y_train, y_test = train_test_split_numpy(x, y)

    ridge = Ridge(alpha=0.1)
    ridge.fit(x_train, y_train)
    ridge_mse = mean_squared_error(y_test, ridge.predict(x_test))

    lasso = Lasso(alpha=0.01, max_iter=10000)
    lasso.fit(x_train, y_train)
    lasso_mse = mean_squared_error(y_test, lasso.predict(x_test))

    return {
        "ridge_coef": ridge.coef_,
        "ridge_intercept": float(ridge.intercept_),
        "ridge_mse": float(ridge_mse),
        "lasso_coef": lasso.coef_,
        "lasso_intercept": float(lasso.intercept_),
        "lasso_mse": float(lasso_mse),
    }
