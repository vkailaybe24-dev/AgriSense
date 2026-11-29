"""Multi-model training and benchmarking pipeline for AgriSense AI."""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / "data" / "Crop_recommendation.csv"
ROOT_CSV_PATH = PROJECT_ROOT / "Crop_recommendation.csv"
MODELS_DIR = PROJECT_ROOT / "models"
PIPELINE_PATH = MODELS_DIR / "crop_pipeline.joblib"
METRICS_PATH = MODELS_DIR / "metrics.json"

FEATURE_COLS = ["N", "P", "K", "temperature", "humidity", "ph", "rainfall"]
REQUIRED_COLS = FEATURE_COLS + ["label"]


def load_and_clean_dataset() -> pd.DataFrame:
    """Load Crop_recommendation.csv (moving from root if needed) and clean it."""
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not DATA_PATH.exists() and ROOT_CSV_PATH.exists():
        shutil.move(str(ROOT_CSV_PATH), str(DATA_PATH))

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset not found at {DATA_PATH}. Place Crop_recommendation.csv inside data/."
        )

    df = pd.read_csv(DATA_PATH, encoding="utf-8")
    df.columns = [str(col).strip() for col in df.columns]

    missing = [col for col in REQUIRED_COLS if col not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {missing}")

    df = df[REQUIRED_COLS].copy()
    df["label"] = df["label"].astype(str).str.strip()
    df = df.replace({"label": {"": np.nan, "nan": np.nan, "None": np.nan}})
    df = df.dropna().drop_duplicates().reset_index(drop=True)

    for col in FEATURE_COLS:
        df[col] = pd.to_numeric(df[col], errors="raise")

    return df


def build_models() -> dict[str, object]:
    """Instantiate the three candidate classifiers with specified hyperparameters."""
    return {
        "RandomForest": RandomForestClassifier(n_estimators=200, random_state=42),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            learning_rate=0.08,
            max_depth=6,
            random_state=42,
            eval_metric="mlogloss",
        ),
        "LightGBM": LGBMClassifier(
            n_estimators=200,
            learning_rate=0.08,
            random_state=42,
            verbose=-1,
        ),
    }


def select_best_model(
    trained_models: dict[str, object],
    results: dict[str, dict[str, float]],
) -> tuple[str, object]:
    """Select LightGBM vs RandomForest by test accuracy, or XGBoost if it beats both by >0.5%."""
    rf_acc = results["RandomForest"]["test_accuracy"]
    lgbm_acc = results["LightGBM"]["test_accuracy"]
    xgb_acc = results["XGBoost"]["test_accuracy"]

    if xgb_acc > max(rf_acc, lgbm_acc) + 0.005:
        best_name = "XGBoost"
    elif lgbm_acc > rf_acc:
        best_name = "LightGBM"
    elif rf_acc > lgbm_acc:
        best_name = "RandomForest"
    else:
        best_name = max(
            ["LightGBM", "RandomForest"],
            key=lambda name: (
                results[name]["cv_accuracy_mean"],
                results[name]["macro_f1"],
            ),
        )

    return best_name, trained_models[best_name]


def print_benchmark_table(
    results: dict[str, dict[str, float]], selected_name: str
) -> None:
    """Print a formatted model benchmark comparison table to stdout."""
    header = (
        f"{'Model':<16} | {'Test Acc':>9} | {'Macro F1':>9} | "
        f"{'5-Fold CV Mean ± Std':>22} | {'Selected':>8}"
    )
    divider = "-" * len(header)
    print("\nAgriSense AI — Crop Recommendation Model Benchmark")
    print(divider)
    print(header)
    print(divider)
    for name, metrics in results.items():
        cv_str = f"{metrics['cv_accuracy_mean']:.4f} ± {metrics['cv_accuracy_std']:.4f}"
        selected_mark = "YES" if name == selected_name else "-"
        print(
            f"{name:<16} | {metrics['test_accuracy']:>9.4f} | "
            f"{metrics['macro_f1']:>9.4f} | {cv_str:>22} | {selected_mark:>8}"
        )
    print(divider)


def train_and_benchmark() -> None:
    """Run full training, evaluation, model selection, and artifact serialization."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    df = load_and_clean_dataset()

    label_encoder = LabelEncoder()
    X = df[FEATURE_COLS]
    y = label_encoder.fit_transform(df["label"])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42
    )

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = build_models()
    trained_models: dict[str, object] = {}
    results: dict[str, dict[str, float]] = {}

    for name, clf in models.items():
        cv_scores = cross_val_score(clf, X_train, y_train, cv=cv, scoring="accuracy", n_jobs=1)
        clf.fit(X_train, y_train)
        y_pred = clf.predict(X_test)

        trained_models[name] = clf
        results[name] = {
            "test_accuracy": round(float(accuracy_score(y_test, y_pred)), 6),
            "macro_f1": round(float(f1_score(y_test, y_pred, average="macro")), 6),
            "cv_accuracy_mean": round(float(np.mean(cv_scores)), 6),
            "cv_accuracy_std": round(float(np.std(cv_scores)), 6),
        }

    best_name, best_model = select_best_model(trained_models, results)

    pipeline_bundle = {
        "model": best_model,
        "model_name": best_name,
        "label_encoder": label_encoder,
        "feature_names": FEATURE_COLS,
    }
    joblib.dump(pipeline_bundle, PIPELINE_PATH)

    feature_ranges = {
        col: {
            "min": round(float(df[col].min()), 4),
            "max": round(float(df[col].max()), 4),
            "mean": round(float(df[col].mean()), 4),
        }
        for col in FEATURE_COLS
    }

    crops = [str(c) for c in label_encoder.classes_.tolist()]
    metrics_payload = {
        "selected_model": best_name,
        "models": results,
        "dataset": {
            "row_count": int(len(df)),
            "num_crops": int(len(crops)),
            "crops": crops,
            "feature_names": FEATURE_COLS,
            "feature_ranges": feature_ranges,
        },
    }

    with METRICS_PATH.open("w", encoding="utf-8") as fh:
        json.dump(metrics_payload, fh, indent=2)

    print_benchmark_table(results, best_name)
    print(f"Saved pipeline artifact to: {PIPELINE_PATH}")
    print(f"Saved benchmark metrics to: {METRICS_PATH}")


if __name__ == "__main__":
    train_and_benchmark()
