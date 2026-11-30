"""End-to-end automated verification script for the AgriSense AI backend."""

from __future__ import annotations

import sys
from pathlib import Path

from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.disease_detector import get_supported_crops, predict_leaf_disease
from src.economics_engine import calculate_crop_economics
from src.explainer import (
    compute_counterfactual,
    compute_sensitivity_curve,
    explain_prediction,
)
from src.fertilizer_engine import calculate_fertilizer_plan
from src.report_generator import generate_agronomy_dossier
from src.weather_service import fetch_live_weather, search_locations


def main() -> None:
    print("1. Testing SHAP Crop Explainer...")
    sample_input = {
        "N": 90,
        "P": 42,
        "K": 43,
        "temperature": 20.8,
        "humidity": 82.0,
        "ph": 6.5,
        "rainfall": 202.9,
    }
    explain_result = explain_prediction(sample_input)
    top1_crop = explain_result["top_crops"][0]["crop"]
    shap_contribs = explain_result["shap_contributions"]
    print(f"   Model: {explain_result['model_name']}")
    print(f"   Top-3 Crops: {explain_result['top_crops']}")
    print(f"   Summary: {explain_result['summary']}")
    assert top1_crop.lower() == "rice", f"Expected Top-1 crop 'rice', got '{top1_crop}'"
    assert len(shap_contribs) == 7, f"Expected 7 SHAP entries, got {len(shap_contribs)}"
    for item in shap_contribs:
        assert isinstance(item["shap_value"], float), f"Non-float SHAP value: {item}"
        assert item["shap_value"] != 0.0, f"Expected non-zero SHAP value for {item['feature']}"

    print("\n2. Testing Fertilizer Dosage Optimizer...")
    fert_plan = calculate_fertilizer_plan("rice", 60, 25, 30, 5.4)
    dosages = fert_plan["dosages_kg_per_ha"]
    ph_advice = fert_plan["ph_advice"]
    print(f"   Dosages (kg/ha): DAP={dosages['DAP']}, Urea={dosages['Urea']}, MOP={dosages['MOP']}")
    print(f"   pH Advice ({ph_advice['status']}): {ph_advice['advice']}")
    assert dosages["DAP"] > 0 and dosages["Urea"] > 0 and dosages["MOP"] > 0
    assert "Lime" in ph_advice["amendment"]

    print("\n3. Testing Live Open-Meteo Geocoding & 7-Day Weather Service (Patiala)...")
    geo_matches = search_locations("Patiala")
    print(f"   Geocoding matches for 'Patiala': {len(geo_matches)}")
    if geo_matches:
        assert {"display_name", "name", "admin1", "country", "lat", "lon", "elevation", "timezone"} <= set(geo_matches[0].keys())
    weather = fetch_live_weather(30.3398, 76.3869)
    print(f"   Weather: source={weather['source']}, temp={weather['temperature']}, wind={weather['wind_speed']}, 7d_rain={weather['weekly_rain_sum']}")
    assert {
        "temperature", "humidity", "precipitation", "wind_speed",
        "daily_forecast", "weekly_rain_sum", "source",
    } <= set(weather.keys())
    assert len(weather["daily_forecast"]) == 7

    print("\n4. Testing Two-Stage YOLOv8 + MobileNetV2 Leaf Disease Detector...")
    supported_crops = get_supported_crops()
    print(f"   Supported vision crops ({len(supported_crops) - 1}): {supported_crops}")
    assert supported_crops[0] == "Auto-Detect" and len(supported_crops) > 1

    dummy_leaf = Image.new("RGB", (224, 224), color=(34, 139, 34))
    disease_result = predict_leaf_disease(dummy_leaf)
    print(f"   Model source: {disease_result['model_source']} | Detected leaves: {disease_result['leaf_count']}")
    print(f"   Top-3 Predictions: {disease_result['top_predictions']}")
    print(
        f"   Parsed -> Crop: {disease_result['crop']}, "
        f"Condition: {disease_result['condition']}, Healthy: {disease_result['is_healthy']}"
    )
    print(f"   Nutrient Warning: {disease_result['nutrient_warning']}")
    assert isinstance(disease_result["annotated_image"], Image.Image)
    assert isinstance(disease_result["gradcam_image"], Image.Image)
    assert isinstance(disease_result["leaf_count"], int)
    assert len(disease_result["leaf_results"]) >= 1
    assert len(disease_result["top_predictions"]) == 3
    assert disease_result["organic_remedy"] and disease_result["chemical_treatment"]

    filtered_result = predict_leaf_disease(dummy_leaf, crop_filter="Tomato")
    assert filtered_result["crop"].lower() == "tomato"

    print("\n5. Testing Economics Engine, Counterfactuals, Sensitivity & Report Dossier...")
    cf = compute_counterfactual(sample_input, "cotton")
    assert "adjusted_probability" in cf and len(cf["deltas"]) == 7
    curve = compute_sensitivity_curve(sample_input, "ph", num_points=15)
    assert len(curve) == 15 and len(curve[0]["probabilities"]) == 3

    econ = calculate_crop_economics("rice", 60, 25, 30, 5.4, fert_plan=fert_plan)
    assert 0.0 <= econ["soil_health_index"]["score"] <= 100.0
    assert econ["fertilizer_cost_inr"] > 0 and econ["gross_revenue_inr"] > 0
    assert len(econ["rotation"]["next_crops"]) == 2

    dossier = generate_agronomy_dossier(
        {
            "location": "Patiala, Punjab",
            "lat": 30.3398,
            "lon": 76.3869,
            "elevation": 251.0,
            "weather": weather,
            "soil_inputs": sample_input,
            "prediction": explain_result,
            "economics": econ,
            "disease_scan": disease_result,
        }
    )
    assert "# AgriSense AI" in dossier["markdown"] and "30.3398" in dossier["markdown"]
    assert "<html" in dossier["html"].lower() and "30.3398" in dossier["html"]
    print(
        f"   Rice ROI: {econ['roi_percent']}% | SHI: {econ['soil_health_index']['score']}/100 | "
        f"Cotton CF gain: {cf['probability_gain']:+.2f}%"
    )

    print("\nALL BACKEND PIPELINE CHECKS PASSED")


if __name__ == "__main__":
    main()
