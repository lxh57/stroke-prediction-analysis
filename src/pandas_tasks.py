from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns

from .utils import FIGURES_DIR


def q1_overview(df: pd.DataFrame) -> dict:
    head = df.head()
    info = df.info()
    describe = df.describe()
    return {"head": head, "info": info, "describe": describe}


def q2_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned = cleaned[cleaned["gender"] != "Other"].reset_index(drop=True)
    cleaned["bmi"] = cleaned["bmi"].fillna(cleaned["bmi"].median())
    return cleaned


def q3_group_smoking(df: pd.DataFrame) -> pd.DataFrame:
    grouped = df.groupby("smoking_status").agg(
        total_patients=("id", "count"), stroke_rate=("stroke", "mean")
    )
    return grouped


def q4_glucose_bmi_ratio(df: pd.DataFrame) -> float:
    df_local = df.copy()
    df_local["glucose_to_bmi_ratio"] = df_local["avg_glucose_level"] / df_local["bmi"]
    return float(df_local["glucose_to_bmi_ratio"].corr(df_local["stroke"]))


def q5_basic_visuals(df: pd.DataFrame) -> list[Path]:
    paths = []

    plt.figure(figsize=(8, 5))
    sns.histplot(df["age"], bins=30, kde=False)
    plt.title("Age Distribution")
    plt.tight_layout()
    age_path = FIGURES_DIR / "age_hist.png"
    plt.savefig(age_path, dpi=150)
    plt.close()
    paths.append(age_path)

    plt.figure(figsize=(7, 5))
    sns.countplot(data=df, x="gender", hue="stroke")
    plt.title("Stroke Counts by Gender")
    plt.tight_layout()
    bar_path = FIGURES_DIR / "stroke_by_gender.png"
    plt.savefig(bar_path, dpi=150)
    plt.close()
    paths.append(bar_path)

    return paths


def q6_pivot_work_type(df: pd.DataFrame) -> pd.DataFrame:
    pivot = pd.pivot_table(
        df,
        index="work_type",
        columns="stroke",
        values="id",
        aggfunc="count",
        fill_value=0,
    )
    return pivot


def q7_age_groups(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 18, 60, 200]
    labels = ["Child", "Adult", "Senior"]
    df_local = df.copy()
    df_local["age_group"] = pd.cut(df_local["age"], bins=bins, labels=labels, right=False)
    result = df_local.groupby("age_group").agg(
        total_patients=("id", "count"), stroke_rate=("stroke", "mean")
    )
    return result


def q8_bmi_categories(df: pd.DataFrame) -> pd.DataFrame:
    bins = [0, 18.5, 25, 30, 100]
    labels = ["Underweight", "Normal", "Overweight", "Obese"]
    df_local = df.copy()
    df_local["bmi_group"] = pd.cut(df_local["bmi"], bins=bins, labels=labels, right=False)
    result = df_local.groupby("bmi_group").agg(
        total_patients=("id", "count"), stroke_rate=("stroke", "mean")
    )
    return result


def q9_advanced_visuals(df: pd.DataFrame) -> list[Path]:
    paths = []

    plt.figure(figsize=(8, 6))
    numeric_cols = df[["age", "avg_glucose_level", "bmi", "hypertension", "heart_disease", "stroke"]]
    corr = numeric_cols.corr()
    sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    heatmap_path = FIGURES_DIR / "correlation_heatmap.png"
    plt.savefig(heatmap_path, dpi=150)
    plt.close()
    paths.append(heatmap_path)

    plt.figure(figsize=(7, 5))
    sns.boxplot(data=df, x="stroke", y="avg_glucose_level")
    plt.title("Avg Glucose Level by Stroke")
    plt.tight_layout()
    box_path = FIGURES_DIR / "glucose_boxplot.png"
    plt.savefig(box_path, dpi=150)
    plt.close()
    paths.append(box_path)

    return paths


def q10_one_hot_encode(df: pd.DataFrame) -> pd.DataFrame:
    categorical = ["gender", "ever_married", "work_type", "Residence_type", "smoking_status"]
    encoded = pd.get_dummies(df, columns=categorical, drop_first=True)
    return encoded
