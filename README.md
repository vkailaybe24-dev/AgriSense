# 🌱 AgriSense AI — Precision Agriculture Suite
[View Project Files on Google Drive]([https://google.com...](https://drive.google.com/drive/folders/1wYwaYPzX0KDlWfUsRx2LDmuvRTVH-kb7?usp=sharing))
AgriSense AI is a Streamlit app that combines:
- explainable crop recommendation,
- NPK fertilizer optimization,
- computer-vision leaf disease scanning,
- live weather telemetry for Indian farms.

## Architecture

| Module | File | What it does |
| --- | --- | --- |
| **Crop & XAI Advisor** | `src/train.py`, `src/explainer.py` | Trains and benchmarks RandomForest, XGBoost and LightGBM on 7 soil/climate features. Serves the Top-3 crop predictions with a per-feature **SHAP TreeExplainer** breakdown and a plain-English summary. |
| **NPK Fertilizer Optimizer** | `src/fertilizer_engine.py` | Compares current soil N/P/K with ideal targets for 22 crops. Calculates **DAP → Urea → MOP** doses in kg/ha (crediting the nitrogen DAP supplies), pH amendment advice (Lime / Gypsum) and a split-application schedule. |
| **Live Weather Telemetry** | `src/weather_service.py` | Gets current temperature, humidity and precipitation from the **Open-Meteo** API for 6 preset Indian farming hubs or custom coordinates. Falls back to offline values (26 °C, 65 %, 0 mm) if the request fails. |
| **Leaf Disease Scanner** | `src/disease_detector.py` | Runs a pretrained Hugging Face **MobileNetV2** model (`linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification`, 38 PlantVillage classes) on CPU. Returns the Top-3 diagnoses with organic/chemical treatment, prevention and nutrient-interaction advice. |

`app.py` connects all four modules in a 4-tab Streamlit dashboard. It caches the models with `st.cache_resource` and caches metrics and weather with `st.cache_data`. Soil inputs are kept in session state and shared across tabs.

## Benchmark Results

Dataset: `Crop_recommendation.csv`, 2,200 samples, 22 crop classes, 80/20 stratified split (`random_state=42`).

| Model | Test Accuracy | Macro F1 | 5-Fold CV (Mean ± Std) |
| --- | :---: | :---: | :---: |
| **RandomForest** ✅ (production) | **99.55%** | 0.9955 | 0.9943 ± 0.0048 |
| LightGBM | 98.86% | 0.9886 | 0.9920 ± 0.0045 |
| XGBoost | 98.64% | 0.9862 | 0.9920 ± 0.0033 |

How the production model is chosen: the more accurate of RandomForest and LightGBM wins. XGBoost is only chosen if it beats both by more than 0.5%. All three are tree models, so SHAP `TreeExplainer` works with any of them.

## Project Structure

```
Project-Agrisense/
├── app.py                     # Streamlit frontend (4 tabs + sidebar)
├── test_pipeline.py           # End-to-end backend verification script
├── requirements.txt
├── data/
│   └── Crop_recommendation.csv
├── models/
│   ├── crop_pipeline.joblib   # Best model + LabelEncoder + feature names
│   └── metrics.json           # Benchmarks + dataset metadata (UI slider ranges)
└── src/
    ├── __init__.py
    ├── train.py               # Multi-model training & benchmarking
    ├── explainer.py           # SHAP explainability engine
    ├── fertilizer_engine.py   # NPK deficit & fertilizer dosage optimizer
    ├── weather_service.py     # Open-Meteo live weather client
    └── disease_detector.py    # MobileNetV2 leaf disease scanner
```

## Setup & Run

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Train models (creates models/crop_pipeline.joblib and models/metrics.json)
python src/train.py

# 3. Verify the backend end-to-end
python test_pipeline.py        # -> "ALL BACKEND PIPELINE CHECKS PASSED"

# 4. Launch the dashboard
streamlit run app.py
```

> **Note:** The leaf scanner downloads the MobileNetV2 weights from Hugging Face the first time it runs (about 10 MB), and the weather feed needs internet access. Without a connection, the weather module uses its offline fallback values. The disease model works offline once it has been cached.

## Dashboard Tabs

1. **🌱 Crop & XAI Advisor:** enter soil and climate values to get the Top-3 crops, a SHAP explanation and a green/red SHAP impact chart.
2. **🧪 NPK Fertilizer & Soil Optimizer:** this tab is pre-filled with the crop and soil values from Tab 1. It shows a current-vs-target NPK chart, Urea/DAP/MOP doses, pH advice and the split schedule.
3. **🔬 Leaf Disease & Pest Scanner:** upload a leaf photo, or use the built-in synthetic sample leaf, to get a diagnosis with confidence bars and treatment advice.
4. **📊 Model Benchmarks & Dataset Insights:** KPIs, a model comparison table, a zoomed benchmark chart and dataset feature ranges.

The sidebar lets you auto-fill temperature and humidity from live Open-Meteo data. It also shows a summary of the system architecture.
