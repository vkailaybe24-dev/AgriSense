"""SHAP explainability, counterfactual simulator, and sensitivity sweep engine."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import shap

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PIPELINE_PATH = PROJECT_ROOT / "models" / "crop_pipeline.joblib"
DATA_PATH = PROJECT_ROOT / "data" / "Crop_recommendation.csv"

_PIPELINE_CACHE: dict[str, Any] = {}
_CROP_MEDIANS_CACHE: dict[str, dict[str, float]] = {}

SWEEP_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 140.0),
    "P": (5.0, 145.0),
    "K": (5.0, 205.0),
    "temperature": (10.0, 42.0),
    "humidity": (15.0, 99.0),
    "ph": (4.0, 9.0),
    "rainfall": (20.0, 300.0),
}

CONTROLLABLE_FEATURES = {"N", "P", "K", "ph", "rainfall"}

FEATURE_UNITS: dict[str, str] = {
    "N": "kg/ha",
    "P": "kg/ha",
    "K": "kg/ha",
    "temperature": "°C",
    "humidity": "%",
    "ph": "pH",
    "rainfall": "mm",
}


def _get_pipeline_and_explainer() -> dict[str, Any]:
    """Load the serialized model bundle and initialize TreeExplainer once."""
    if not _PIPELINE_CACHE:
        if not PIPELINE_PATH.exists():
            raise FileNotFoundError(
                f"Trained pipeline not found at {PIPELINE_PATH}. Run src/train.py first."
            )
        bundle = joblib.load(PIPELINE_PATH)
        model = bundle["model"]
        explainer = shap.TreeExplainer(model)
        _PIPELINE_CACHE["model"] = model
        _PIPELINE_CACHE["model_name"] = bundle["model_name"]
        _PIPELINE_CACHE["label_encoder"] = bundle["label_encoder"]
        _PIPELINE_CACHE["feature_names"] = list(bundle["feature_names"])
        _PIPELINE_CACHE["explainer"] = explainer
    return _PIPELINE_CACHE


def _get_crop_medians() -> dict[str, dict[str, float]]:
    """Compute and cache per-crop median soil/climate profiles from the dataset."""
    if not _CROP_MEDIANS_CACHE:
        if not DATA_PATH.exists():
            raise FileNotFoundError(f"Dataset not found at {DATA_PATH} for counterfactual profiles.")
        ctx = _get_pipeline_and_explainer()
        feature_names: list[str] = ctx["feature_names"]

        df = pd.read_csv(DATA_PATH, encoding="utf-8")
        df.columns = [str(col).strip() for col in df.columns]
        df["label"] = df["label"].astype(str).str.strip().str.lower()
        medians = df.groupby("label")[feature_names].median()

        for crop_name, row in medians.iterrows():
            _CROP_MEDIANS_CACHE[str(crop_name)] = {
                feat: round(float(row[feat]), 2) for feat in feature_names
            }
    return _CROP_MEDIANS_CACHE


def get_crop_profile(target_crop: str) -> dict[str, float]:
    """Return the dataset median soil/climate profile for a crop."""
    medians = _get_crop_medians()
    crop_key = target_crop.strip().lower()
    if crop_key not in medians:
        supported = ", ".join(sorted(medians.keys()))
        raise ValueError(f"Unknown target crop '{target_crop}'. Supported crops: {supported}")
    return dict(medians[crop_key])


def _extract_class_shap_vector(
    raw_shap: Any, class_idx: int, n_features: int, n_classes: int
) -> np.ndarray:
    """Normalize TreeExplainer outputs across SHAP versions into a 1D (n_features,) vector."""
    if hasattr(raw_shap, "values"):
        raw_shap = raw_shap.values

    if isinstance(raw_shap, list):
        arr = np.asarray(raw_shap[class_idx], dtype=float)
        return arr.reshape(-1)[:n_features]

    arr = np.asarray(raw_shap, dtype=float)
    if arr.ndim == 3:
        if arr.shape == (1, n_features, n_classes):
            return arr[0, :, class_idx]
        if arr.shape == (n_classes, 1, n_features):
            return arr[class_idx, 0, :]
        if arr.shape == (1, n_classes, n_features):
            return arr[0, class_idx, :]
    elif arr.ndim == 2:
        if arr.shape == (n_features, n_classes):
            return arr[:, class_idx]
        if arr.shape == (n_classes, n_features):
            return arr[class_idx, :]
        if arr.shape == (1, n_features):
            return arr[0, :]
    elif arr.ndim == 1 and arr.shape[0] == n_features:
        return arr

    raise ValueError(
        f"Unexpected SHAP output shape {arr.shape} for n_features={n_features}, n_classes={n_classes}"
    )


def _build_summary(
    top_crop: str, confidence: float, contributions: list[dict[str, Any]]
) -> str:
    """Create a human-readable explanation sentence from positive and negative SHAP drivers."""
    positives = [c for c in contributions if c["shap_value"] > 0]
    negatives = [c for c in contributions if c["shap_value"] < 0]

    pos_str = (
        ", ".join(f"{c['feature']} ({c['value']:.2f}, +{c['shap_value']:.3f})" for c in positives[:2])
        if positives
        else "no strong positive drivers"
    )
    neg_str = (
        ", ".join(f"{c['feature']} ({c['value']:.2f}, {c['shap_value']:.3f})" for c in negatives[:2])
        if negatives
        else "no negative drivers"
    )

    return (
        f"Recommended '{top_crop}' ({confidence:.2f}% confidence), primarily driven upward by "
        f"{pos_str} and offset slightly by {neg_str}."
    )


def _validate_input(input_dict: dict[str, float], feature_names: list[str]) -> dict[str, float]:
    missing = [feat for feat in feature_names if feat not in input_dict]
    if missing:
        raise ValueError(f"Missing required soil/climate features: {missing}")
    return {feat: float(input_dict[feat]) for feat in feature_names}


def explain_prediction(input_dict: dict[str, float]) -> dict[str, Any]:
    """Predict Top-3 crops and explain the Top-1 prediction using SHAP TreeExplainer."""
    ctx = _get_pipeline_and_explainer()
    model = ctx["model"]
    label_encoder = ctx["label_encoder"]
    feature_names: list[str] = ctx["feature_names"]
    explainer = ctx["explainer"]

    ordered_row = _validate_input(input_dict, feature_names)
    X_row = pd.DataFrame([ordered_row], columns=feature_names)

    probabilities = np.asarray(model.predict_proba(X_row)[0], dtype=float)
    ranked_indices = np.argsort(probabilities)[::-1]
    top1_idx = int(ranked_indices[0])

    top_crops = [
        {
            "crop": str(label_encoder.inverse_transform([int(idx)])[0]),
            "confidence": round(float(probabilities[int(idx)]) * 100.0, 2),
        }
        for idx in ranked_indices[:3]
    ]

    raw_shap = explainer.shap_values(X_row)
    shap_vec = _extract_class_shap_vector(
        raw_shap=raw_shap,
        class_idx=top1_idx,
        n_features=len(feature_names),
        n_classes=len(label_encoder.classes_),
    )

    contributions = [
        {
            "feature": feat,
            "value": float(ordered_row[feat]),
            "shap_value": float(shap_vec[i]),
        }
        for i, feat in enumerate(feature_names)
    ]
    contributions.sort(key=lambda item: abs(item["shap_value"]), reverse=True)

    top_crop = top_crops[0]["crop"]
    top_confidence = top_crops[0]["confidence"]

    return {
        "model_name": ctx["model_name"],
        "predicted_crop": top_crop,
        "confidence": top_confidence,
        "top_crops": top_crops,
        "shap_contributions": contributions,
        "summary": _build_summary(top_crop, top_confidence, contributions),
    }


def compute_counterfactual(
    input_dict: dict[str, float],
    target_crop: str,
) -> dict[str, Any]:
    """Compute soil/irrigation deltas toward a target crop's median profile and updated probability."""
    ctx = _get_pipeline_and_explainer()
    model = ctx["model"]
    label_encoder = ctx["label_encoder"]
    feature_names: list[str] = ctx["feature_names"]

    ordered_row = _validate_input(input_dict, feature_names)
    crop_key = target_crop.strip().lower()
    target_profile = get_crop_profile(crop_key)

    class_names = [str(c).lower() for c in label_encoder.classes_]
    if crop_key not in class_names:
        raise ValueError(f"Crop '{target_crop}' is not present in trained model classes.")
    target_idx = class_names.index(crop_key)

    adjusted_controllable = dict(ordered_row)
    for feat in CONTROLLABLE_FEATURES:
        if feat in target_profile:
            adjusted_controllable[feat] = target_profile[feat]

    full_target_row = {feat: target_profile[feat] for feat in feature_names}
    batch_df = pd.DataFrame([ordered_row, adjusted_controllable, full_target_row], columns=feature_names)
    probs = np.asarray(model.predict_proba(batch_df), dtype=float)

    current_prob = round(float(probs[0, target_idx]) * 100.0, 2)
    adjusted_prob = round(float(probs[1, target_idx]) * 100.0, 2)
    full_prob = round(float(probs[2, target_idx]) * 100.0, 2)

    current_top_idx = int(np.argmax(probs[0]))
    adjusted_top_idx = int(np.argmax(probs[1]))
    current_top_crop = str(label_encoder.inverse_transform([current_top_idx])[0])
    adjusted_top_crop = str(label_encoder.inverse_transform([adjusted_top_idx])[0])

    deltas: list[dict[str, Any]] = []
    for feat in feature_names:
        cur = float(ordered_row[feat])
        tgt = float(target_profile[feat])
        delta = round(tgt - cur, 2)
        deltas.append(
            {
                "feature": feat,
                "unit": FEATURE_UNITS.get(feat, ""),
                "current": round(cur, 2),
                "target": round(tgt, 2),
                "delta": delta,
                "controllable": feat in CONTROLLABLE_FEATURES,
            }
        )

    soil_actions = [
        f"{d['delta']:+.1f} {d['unit']} {d['feature']}"
        for d in deltas
        if d["controllable"] and abs(d["delta"]) >= 0.2
    ]
    action_summary = (
        f"To shift suitability toward '{crop_key}', adjust: {', '.join(soil_actions)}."
        if soil_actions
        else f"Your soil and water levels already closely match the median profile for '{crop_key}'."
    )

    temp_gap = abs(ordered_row["temperature"] - target_profile["temperature"])
    hum_gap = abs(ordered_row["humidity"] - target_profile["humidity"])
    climate_note = (
        f"Ambient climate note: target '{crop_key}' prefers ~{target_profile['temperature']:.1f}°C "
        f"and {target_profile['humidity']:.0f}% humidity (current: {ordered_row['temperature']:.1f}°C, "
        f"{ordered_row['humidity']:.0f}%). Full ideal climate + soil yields {full_prob:.2f}% suitability."
        if (temp_gap > 4.0 or hum_gap > 15.0)
        else f"Current ambient temperature and humidity are already favorable for '{crop_key}'."
    )

    return {
        "target_crop": crop_key,
        "current_top_crop": current_top_crop,
        "adjusted_top_crop": adjusted_top_crop,
        "current_probability": current_prob,
        "adjusted_probability": adjusted_prob,
        "full_profile_probability": full_prob,
        "probability_gain": round(adjusted_prob - current_prob, 2),
        "target_profile": target_profile,
        "deltas": deltas,
        "action_summary": action_summary,
        "climate_note": climate_note,
    }


def compute_sensitivity_curve(
    input_dict: dict[str, float],
    feature_name: str,
    num_points: int = 25,
) -> list[dict[str, Any]]:
    """Sweep one feature across its agronomic range and return Top-3 crop probability trajectories."""
    ctx = _get_pipeline_and_explainer()
    model = ctx["model"]
    label_encoder = ctx["label_encoder"]
    feature_names: list[str] = ctx["feature_names"]

    ordered_row = _validate_input(input_dict, feature_names)
    alias_lookup = {f.lower(): f for f in feature_names}
    alias_lookup.update(
        {
            "nitrogen": "N",
            "phosphorus": "P",
            "potassium": "K",
            "temp": "temperature",
        }
    )
    resolved = alias_lookup.get(feature_name.strip().lower())
    if resolved not in feature_names:
        raise ValueError(f"Unsupported sensitivity feature '{feature_name}'.")

    lo, hi = SWEEP_BOUNDS[resolved]
    num_points = max(5, int(num_points))
    sweep_vals = np.linspace(lo, hi, num_points)

    rows = []
    for val in sweep_vals:
        row = dict(ordered_row)
        row[resolved] = float(val)
        rows.append(row)

    sweep_df = pd.DataFrame(rows, columns=feature_names)
    probs = np.asarray(model.predict_proba(sweep_df), dtype=float)  # (num_points, n_classes)

    # Track baseline Top-1 plus the strongest competing crops across the sweep (Top-3 total).
    base_probs = np.asarray(
        model.predict_proba(pd.DataFrame([ordered_row], columns=feature_names))[0], dtype=float
    )
    base_top_idx = int(np.argmax(base_probs))
    peak_indices = np.argsort(probs.max(axis=0))[::-1].tolist()
    tracked_indices = [base_top_idx]
    for idx in peak_indices:
        if idx not in tracked_indices:
            tracked_indices.append(int(idx))
        if len(tracked_indices) == 3:
            break

    tracked_crops = [str(label_encoder.inverse_transform([idx])[0]) for idx in tracked_indices]
    curve: list[dict[str, Any]] = []
    for i, val in enumerate(sweep_vals):
        top_idx = int(np.argmax(probs[i]))
        curve.append(
            {
                "feature": resolved,
                "feature_value": round(float(val), 3),
                "top_crop": str(label_encoder.inverse_transform([top_idx])[0]),
                "probabilities": {
                    crop: round(float(probs[i, cls_idx]) * 100.0, 2)
                    for crop, cls_idx in zip(tracked_crops, tracked_indices)
                },
            }
        )
    return curve
