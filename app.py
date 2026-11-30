"""AgriSense AI — Glassmorphic Precision Agronomy & XAI Command Center.

Run with:  streamlit run app.py
"""

from __future__ import annotations

import html
import io
import json
import math
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from PIL import Image, ImageDraw, ImageFilter

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.economics_engine import (  # noqa: E402
    calculate_crop_economics,
    compare_top_crops_economics,
)
from src.fertilizer_engine import IDEAL_CROP_NPK, calculate_fertilizer_plan  # noqa: E402
from src.report_generator import generate_agronomy_dossier  # noqa: E402
from src.weather_service import (  # noqa: E402
    PRESET_LOCATIONS,
    _build_fallback_weather,
    fetch_live_weather,
    search_locations,
)

METRICS_PATH = PROJECT_ROOT / "models" / "metrics.json"
PIPELINE_PATH = PROJECT_ROOT / "models" / "crop_pipeline.joblib"
PLANTDOC_DIR = PROJECT_ROOT / "data" / "plant_doc_extended"

EMERALD = "#10B981"
EMERALD_BRIGHT = "#34D399"
AMBER = "#F59E0B"
CRIMSON = "#EF4444"
SKY = "#38BDF8"
SLATE = "#94A3B8"
CUSTOM_LOCATION = "Custom Coordinates"

VIEWS = [
    "🌱 Soil & XAI Command Center",
    "🎯 Counterfactual Simulator",
    "💰 Fertilizer, MSP & Rotation",
    "🔬 Leaf & Grad-CAM Scanner",
    "📊 Benchmarks & Export Dossier",
]

DEFAULT_BOUNDS: dict[str, tuple[float, float]] = {
    "N": (0.0, 140.0),
    "P": (5.0, 145.0),
    "K": (5.0, 205.0),
    "temperature": (8.0, 44.0),
    "humidity": (14.0, 100.0),
    "ph": (3.0, 10.0),
    "rainfall": (20.0, 299.0),
}

CROP_FORM_FIELDS: list[tuple[str, str, str, float, str]] = [
    ("soil_n", "N", "Nitrogen — N (kg/ha)", 1.0, "%.1f"),
    ("soil_p", "P", "Phosphorus — P (kg/ha)", 1.0, "%.1f"),
    ("soil_k", "K", "Potassium — K (kg/ha)", 1.0, "%.1f"),
    ("soil_ph", "ph", "Soil pH", 0.1, "%.2f"),
    ("temp", "temperature", "Temperature (°C)", 0.1, "%.1f"),
    ("humidity", "humidity", "Humidity (%)", 0.5, "%.1f"),
    ("rainfall", "rainfall", "Rainfall (mm)", 1.0, "%.1f"),
]

FERT_BOUNDS: dict[str, tuple[float, float]] = {
    "fert_n": (0.0, 300.0),
    "fert_p": (0.0, 300.0),
    "fert_k": (0.0, 300.0),
    "fert_ph": (3.0, 10.0),
}

SOIL_PRESETS: dict[str, dict[str, float]] = {
    "Punjab Alluvial Loam": {
        "soil_n": 90.0, "soil_p": 42.0, "soil_k": 43.0, "soil_ph": 6.5,
        "temp": 21.0, "humidity": 82.0, "rainfall": 202.0,
    },
    "Deccan Black Cotton Soil": {
        "soil_n": 118.0, "soil_p": 46.0, "soil_k": 20.0, "soil_ph": 6.9,
        "temp": 24.0, "humidity": 80.0, "rainfall": 80.0,
    },
    "Acidic Laterite Orchard": {
        "soil_n": 24.0, "soil_p": 135.0, "soil_k": 200.0, "soil_ph": 5.6,
        "temp": 22.5, "humidity": 92.0, "rainfall": 113.0,
    },
}

st.set_page_config(
    page_title="AgriSense AI | Precision Agronomy & XAI Command Center",
    page_icon="🌱",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Glassmorphic CSS & Dark-Emerald Theme Helpers
# ---------------------------------------------------------------------------
def inject_custom_css() -> None:
    st.markdown(
        """
        <style>
        .stApp {
            background: radial-gradient(circle at top right, rgba(16, 185, 129, 0.08), transparent 45%),
                        radial-gradient(circle at bottom left, rgba(6, 95, 70, 0.12), transparent 50%),
                        #0A110E;
        }
        .hero-banner {
            background: linear-gradient(135deg, rgba(6, 78, 59, 0.88), rgba(17, 29, 24, 0.92));
            border: 1px solid rgba(16, 185, 129, 0.35);
            backdrop-filter: blur(12px);
            border-radius: 16px;
            padding: 1.35rem 1.75rem;
            margin-bottom: 1.1rem;
            box-shadow: 0 10px 30px rgba(0, 0, 0, 0.35);
        }
        .hero-title {
            font-size: 1.65rem;
            font-weight: 700;
            color: #ECFDF5;
            margin: 0 0 0.3rem 0;
            letter-spacing: -0.01em;
        }
        .hero-subtitle {
            font-size: 0.92rem;
            color: #A7F3D0;
            margin: 0 0 0.85rem 0;
        }
        .telemetry-row {
            display: flex;
            flex-wrap: wrap;
            gap: 0.55rem;
        }
        .tele-pill {
            display: inline-flex;
            align-items: center;
            gap: 0.35rem;
            background: rgba(16, 185, 129, 0.14);
            border: 1px solid rgba(16, 185, 129, 0.32);
            color: #ECFDF5;
            padding: 0.28rem 0.72rem;
            border-radius: 999px;
            font-size: 0.8rem;
            font-weight: 500;
        }
        .glass-card {
            background: rgba(17, 29, 24, 0.72);
            backdrop-filter: blur(12px);
            -webkit-backdrop-filter: blur(12px);
            border: 1px solid rgba(16, 185, 129, 0.25);
            border-radius: 14px;
            padding: 1rem 1.15rem;
            margin-bottom: 0.75rem;
            transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
        }
        .glass-card:hover {
            transform: translateY(-2px);
            border-color: rgba(52, 211, 153, 0.55);
            box-shadow: 0 8px 22px rgba(16, 185, 129, 0.12);
        }
        .glass-label {
            font-size: 0.75rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #6EE7B7;
            margin-bottom: 0.25rem;
            font-weight: 600;
        }
        .glass-value {
            font-size: 1.45rem;
            font-weight: 700;
            color: #ECFDF5;
            line-height: 1.2;
        }
        .glass-sub {
            font-size: 0.8rem;
            color: #A7F3D0;
            margin-top: 0.3rem;
        }
        .status-pill {
            display: inline-block;
            padding: 0.2rem 0.65rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }
        .pill-optimal, .pill-healthy {
            background: rgba(16, 185, 129, 0.18);
            color: #34D399;
            border: 1px solid rgba(16, 185, 129, 0.45);
        }
        .pill-deficient, .pill-alert {
            background: rgba(239, 68, 68, 0.18);
            color: #FCA5A5;
            border: 1px solid rgba(239, 68, 68, 0.45);
        }
        .pill-surplus {
            background: rgba(245, 158, 11, 0.18);
            color: #FCD34D;
            border: 1px solid rgba(245, 158, 11, 0.45);
        }
        div[data-baseweb="tab-list"] {
            gap: 0.45rem;
            background: rgba(17, 29, 24, 0.72);
            padding: 0.4rem;
            border-radius: 14px;
            border: 1px solid rgba(16, 185, 129, 0.22);
        }
        button[data-baseweb="tab"] {
            border-radius: 10px !important;
            padding: 0.45rem 0.9rem !important;
            color: #A7F3D0 !important;
            font-weight: 600 !important;
        }
        button[data-baseweb="tab"][aria-selected="true"] {
            background: rgba(16, 185, 129, 0.22) !important;
            color: #ECFDF5 !important;
            border: 1px solid rgba(16, 185, 129, 0.5) !important;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def glass_card(label: str, value: str, sub: str = "", badge: tuple[str, str] | None = None) -> None:
    """Render a glassmorphic KPI card with optional styled pill badge."""
    badge_html = ""
    if badge:
        b_text, b_cls = badge
        badge_html = f'<div style="margin-top:0.45rem;"><span class="status-pill {html.escape(b_cls)}">{html.escape(b_text)}</span></div>'
    sub_html = f'<div class="glass-sub">{html.escape(sub)}</div>' if sub else ""
    st.markdown(
        f"""
        <div class="glass-card">
            <div class="glass-label">{html.escape(label)}</div>
            <div class="glass-value">{html.escape(value)}</div>
            {sub_html}
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def style_plotly(fig: go.Figure, height: int = 380) -> go.Figure:
    """Apply cohesive dark-emerald glass styling to Plotly figures."""
    fig.update_layout(
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(17, 29, 24, 0.35)",
        font=dict(color="#ECFDF5", size=12),
        height=height,
    )
    fig.update_xaxes(gridcolor="rgba(16, 185, 129, 0.12)", zerolinecolor="rgba(16, 185, 129, 0.25)")
    fig.update_yaxes(gridcolor="rgba(16, 185, 129, 0.12)", zerolinecolor="rgba(16, 185, 129, 0.25)")
    return fig


def status_pill_html(status: str) -> str:
    cls_map = {
        "Optimal": "pill-optimal",
        "Healthy": "pill-healthy",
        "Deficient": "pill-deficient",
        "Pathogen Alert": "pill-alert",
        "Surplus": "pill-surplus",
    }
    cls = cls_map.get(status, "pill-surplus")
    return f'<span class="status-pill {cls}">{html.escape(status)}</span>'


# ---------------------------------------------------------------------------
# Cached Resources & Data
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Loading crop model, SHAP TreeExplainer & profiles…")
def load_crop_engine() -> Any:
    from src import explainer as crop_explainer

    crop_explainer._get_pipeline_and_explainer()
    crop_explainer._get_crop_medians()
    return crop_explainer


@st.cache_resource(show_spinner="Loading YOLOv8 & MobileNetV2 vision pipeline…")
def load_disease_engine() -> Any:
    from src import disease_detector

    disease_detector._get_detector()
    return disease_detector


@st.cache_data(ttl=600, show_spinner=False)
def get_vision_crops() -> list[str]:
    try:
        return load_disease_engine().get_supported_crops()
    except Exception:
        return ["Auto-Detect"]


@st.cache_data(ttl=600, show_spinner=False)
def load_metrics() -> dict[str, Any]:
    if not METRICS_PATH.exists():
        return {}
    with METRICS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)


@st.cache_data(ttl=900, show_spinner=False)
def _fetch_live_weather_cached(lat: float, lon: float) -> dict[str, Any]:
    """Cache only successful live responses so transient errors never poison the cache."""
    res = fetch_live_weather(lat, lon)
    if res.get("source") != "live":
        raise RuntimeError("Live weather unavailable")
    return res


def get_live_weather(lat: float, lon: float) -> dict[str, Any]:
    try:
        return _fetch_live_weather_cached(round(float(lat), 4), round(float(lon), 4))
    except RuntimeError:
        return _build_fallback_weather()


@st.cache_data(ttl=900, show_spinner=False)
def _search_locations_cached(query: str) -> list[dict[str, Any]]:
    results = search_locations(query)
    if not results:
        raise RuntimeError("Empty geocoding result")
    return results


def cached_search_locations(query: str) -> list[dict[str, Any]]:
    if not query.strip():
        return []
    try:
        return _search_locations_cached(query.strip())
    except RuntimeError:
        return []


@st.cache_data(show_spinner=False, max_entries=32)
def scan_leaf(image_bytes: bytes, crop_filter: str = "Auto-Detect") -> dict[str, Any]:
    engine = load_disease_engine()
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    active_filter = None if crop_filter == "Auto-Detect" else crop_filter
    return engine.predict_leaf_disease(image, crop_filter=active_filter)


@st.cache_data(show_spinner=False)
def synthetic_leaf_bytes() -> bytes:
    """Procedurally draw a demo leaf with lesions so the scanner can run without an external image."""
    size = 448
    img = Image.new("RGB", (size, size), (238, 232, 213))
    draw = ImageDraw.Draw(img)
    cx, top, bottom = size // 2, 34, 400
    length = bottom - top

    def half_width(y: float) -> float:
        t = (y - top) / length
        return 150.0 * math.sin(math.pi * t) ** 0.85 if 0.0 <= t <= 1.0 else 0.0

    ys = list(range(top, bottom + 1, 4))
    right_edge = [(cx + half_width(y), y) for y in ys]
    left_edge = [(cx - half_width(y), y) for y in reversed(ys)]
    draw.polygon(right_edge + left_edge, fill=(58, 140, 62), outline=(36, 96, 40))

    draw.line([(cx, bottom), (cx, size - 8)], fill=(110, 84, 50), width=7)
    draw.line([(cx, top + 6), (cx, bottom)], fill=(176, 214, 132), width=4)
    for y in range(top + 50, bottom - 20, 38):
        reach = 0.85 * half_width(y)
        draw.line([(cx, y), (cx + reach, y - 34)], fill=(150, 196, 112), width=2)
        draw.line([(cx, y), (cx - reach, y - 34)], fill=(150, 196, 112), width=2)

    for lx, ly, r in [(170, 170, 15), (275, 230, 19), (195, 290, 12), (262, 128, 10), (150, 245, 9)]:
        draw.ellipse((lx - r - 5, ly - r - 5, lx + r + 5, ly + r + 5), fill=(196, 182, 70))
        draw.ellipse((lx - r, ly - r, lx + r, ly + r), fill=(112, 78, 46))

    img = img.filter(ImageFilter.GaussianBlur(radius=1.1))
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue()


@st.cache_data(show_spinner=False)
def sample_plantdoc_leaf() -> tuple[bytes, str] | None:
    """Return a cached real-world PlantDoc sample image if available locally."""
    if not PLANTDOC_DIR.exists():
        return None
    for pattern in ("Tomato___Septoria_leaf_spot/*.jpg", "*/*.jpg"):
        matches = sorted(PLANTDOC_DIR.glob(pattern))
        if matches:
            sample = matches[0]
            return sample.read_bytes(), f"PlantDoc sample: {sample.parent.name}"
    return None


# ---------------------------------------------------------------------------
# State & Sync Helpers
# ---------------------------------------------------------------------------
def clamp(value: float, lo: float, hi: float) -> float:
    return float(min(max(float(value), lo), hi))


def feature_bounds(metrics: dict[str, Any]) -> dict[str, tuple[float, float]]:
    ranges = metrics.get("dataset", {}).get("feature_ranges", {})
    bounds: dict[str, tuple[float, float]] = {}
    for feat, fallback in DEFAULT_BOUNDS.items():
        rng = ranges.get(feat, {})
        if "min" in rng and "max" in rng:
            bounds[feat] = (float(math.floor(rng["min"])), float(math.ceil(rng["max"])))
        else:
            bounds[feat] = fallback
    return bounds


def init_session_state(bounds: dict[str, tuple[float, float]]) -> None:
    defaults: dict[str, Any] = {
        "soil_n": 90.0,
        "soil_p": 42.0,
        "soil_k": 43.0,
        "soil_ph": 6.5,
        "temp": 21.0,
        "humidity": 82.0,
        "rainfall": 202.0,
        "selected_crop": "rice",
        "last_prediction": None,
        "weather_result": None,
        "last_disease_scan": None,
        "active_preset": "Punjab Alluvial Loam",
        "selected_location_name": "Patiala, Punjab",
        "lat": 30.3398,
        "lon": 76.3869,
        "elevation": 251.0,
        "location_search_results": [],
        "location_search_ran": False,
        "weather_applied_banner": "",
    }
    for key, value in defaults.items():
        st.session_state.setdefault(key, value)

    for key, feat, *_ in CROP_FORM_FIELDS:
        clamped = clamp(st.session_state[key], *bounds[feat])
        if st.session_state[key] != clamped:
            st.session_state[key] = clamped

    st.session_state.setdefault("fert_crop", st.session_state["selected_crop"])
    st.session_state.setdefault("fert_n", st.session_state["soil_n"])
    st.session_state.setdefault("fert_p", st.session_state["soil_p"])
    st.session_state.setdefault("fert_k", st.session_state["soil_k"])
    st.session_state.setdefault("fert_ph", st.session_state["soil_ph"])
    st.session_state.setdefault("cf_target_crop", "cotton")


def sync_advisor_to_downstream(predicted_crop: str) -> None:
    """Sync Tab 1's Top-1 crop and soil values to Fertilizer/Economics & Vision filter."""
    crop_key = predicted_crop.strip().lower()
    st.session_state["selected_crop"] = crop_key
    if crop_key in IDEAL_CROP_NPK:
        st.session_state["fert_crop"] = crop_key
    for src_key, dst_key in [
        ("soil_n", "fert_n"),
        ("soil_p", "fert_p"),
        ("soil_k", "fert_k"),
        ("soil_ph", "fert_ph"),
    ]:
        st.session_state[dst_key] = clamp(st.session_state[src_key], *FERT_BOUNDS[dst_key])

    vision_crops = get_vision_crops()
    matched_vision = "Auto-Detect"
    alias_map = {"maize": "corn (maize)", "grapes": "grape"}
    target_alias = alias_map.get(crop_key, crop_key)
    for vc in vision_crops:
        if vc.lower() in {crop_key, target_alias}:
            matched_vision = vc
            break
    st.session_state["vision_crop_filter"] = matched_vision


def _apply_soil_preset(preset_name: str) -> None:
    """Callback for sidebar soil preset quick-loaders."""
    values = SOIL_PRESETS[preset_name]
    for key, val in values.items():
        st.session_state[key] = float(val)
    st.session_state["active_preset"] = preset_name
    st.session_state["last_prediction"] = None


def _apply_weather_to_soil(bounds_map: dict[str, tuple[float, float]]) -> None:
    """Callback applying current weather temperature & humidity into the Soil Analyzer."""
    weather = st.session_state.get("weather_result")
    if not weather:
        return
    t = clamp(weather["temperature"], *bounds_map["temperature"])
    h = clamp(weather["humidity"], *bounds_map["humidity"])
    st.session_state["temp"] = t
    st.session_state["humidity"] = h
    st.session_state["last_prediction"] = None
    loc_name = st.session_state.get("selected_location_name", "selected location")
    st.session_state["weather_applied_banner"] = (
        f"Applied {t:.1f}°C and {h:.0f}% RH from {loc_name} into Soil & Climate Telemetry."
    )


def _set_location_and_fetch(
    loc_name: str,
    lat_val: float,
    lon_val: float,
    elev_val: float,
    bounds_map: dict[str, tuple[float, float]],
) -> None:
    """Callback to pin a location, fetch live 7-day weather, and sync soil telemetry."""
    weather = get_live_weather(float(lat_val), float(lon_val))
    resolved_elev = float(elev_val) if float(elev_val) > 0 else float(weather.get("elevation") or 0.0)
    st.session_state["selected_location_name"] = loc_name
    st.session_state["lat"] = float(lat_val)
    st.session_state["lon"] = float(lon_val)
    st.session_state["elevation"] = resolved_elev
    st.session_state["weather_result"] = weather
    _apply_weather_to_soil(bounds_map)


def _sync_fertilizer_to_session(bounds_map: dict[str, tuple[float, float]]) -> None:
    """Persist Fertilizer Planner edits back into shared session_state before rerun."""
    st.session_state["selected_crop"] = str(st.session_state["fert_crop"])
    st.session_state["soil_n"] = clamp(st.session_state["fert_n"], *bounds_map["N"])
    st.session_state["soil_p"] = clamp(st.session_state["fert_p"], *bounds_map["P"])
    st.session_state["soil_k"] = clamp(st.session_state["fert_k"], *bounds_map["K"])
    st.session_state["soil_ph"] = clamp(st.session_state["fert_ph"], *bounds_map["ph"])


def current_soil_inputs() -> dict[str, float]:
    return {feat: float(st.session_state[key]) for key, feat, *_ in CROP_FORM_FIELDS}


# ---------------------------------------------------------------------------
# Chart Builders
# ---------------------------------------------------------------------------
def build_shi_gauge(shi: dict[str, Any], crop_name: str) -> go.Figure:
    score = float(shi["score"])
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=score,
            number={"suffix": " / 100", "font": {"size": 24, "color": "#ECFDF5"}},
            title={"text": f"Soil Health Index ({crop_name.title()}) · {shi['grade']}", "font": {"size": 14, "color": "#A7F3D0"}},
            gauge={
                "axis": {"range": [0, 100], "tickcolor": "#6EE7B7"},
                "bar": {"color": EMERALD},
                "bgcolor": "rgba(17, 29, 24, 0.6)",
                "borderwidth": 1,
                "bordercolor": "rgba(16, 185, 129, 0.3)",
                "steps": [
                    {"range": [0, 50], "color": "rgba(239, 68, 68, 0.25)"},
                    {"range": [50, 75], "color": "rgba(245, 158, 11, 0.22)"},
                    {"range": [75, 100], "color": "rgba(16, 185, 129, 0.22)"},
                ],
            },
        )
    )
    return style_plotly(fig, height=235).update_layout(margin=dict(l=20, r=20, t=45, b=10))


def build_soil_radar(soil_inputs: dict[str, float], target_crop: str) -> go.Figure:
    """Radar chart comparing Current Soil NPK/pH against Ideal Crop Baseline (% of target)."""
    spec = IDEAL_CROP_NPK.get(target_crop.lower(), IDEAL_CROP_NPK["rice"])
    ideal_ph = sum(spec["ph_range"]) / 2.0
    axes = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)", "Soil pH"]
    current_ratios = [
        min(150.0, (soil_inputs["N"] / max(spec["N"], 1.0)) * 100.0),
        min(150.0, (soil_inputs["P"] / max(spec["P"], 1.0)) * 100.0),
        min(150.0, (soil_inputs["K"] / max(spec["K"], 1.0)) * 100.0),
        min(150.0, (soil_inputs["ph"] / max(ideal_ph, 1.0)) * 100.0),
    ]
    ideal_ratios = [100.0, 100.0, 100.0, 100.0]

    fig = go.Figure()
    fig.add_trace(
        go.Scatterpolar(
            r=ideal_ratios + [ideal_ratios[0]],
            theta=axes + [axes[0]],
            fill="toself",
            name=f"Ideal {target_crop.title()} (100%)",
            line=dict(color=AMBER, dash="dot"),
            fillcolor="rgba(245, 158, 11, 0.12)",
        )
    )
    fig.add_trace(
        go.Scatterpolar(
            r=current_ratios + [current_ratios[0]],
            theta=axes + [axes[0]],
            fill="toself",
            name="Current Soil (% of Ideal)",
            line=dict(color=EMERALD_BRIGHT, width=2.5),
            fillcolor="rgba(16, 185, 129, 0.25)",
        )
    )
    fig.update_layout(
        title="Current Soil vs. Ideal Crop Baseline (%)",
        polar=dict(
            bgcolor="rgba(17, 29, 24, 0.45)",
            radialaxis=dict(visible=True, range=[0, 150], gridcolor="rgba(16,185,129,0.2)", ticksuffix="%"),
            angularaxis=dict(gridcolor="rgba(16,185,129,0.2)"),
        ),
        margin=dict(l=35, r=35, t=50, b=20),
        legend=dict(orientation="h", yanchor="bottom", y=-0.2, x=0),
    )
    return style_plotly(fig, height=320)


def build_shap_chart(result: dict[str, Any]) -> go.Figure:
    crop = result["predicted_crop"]
    ordered = list(reversed(result["shap_contributions"]))
    shap_vals = [item["shap_value"] for item in ordered]
    y_labels = [f"{item['feature']} = {round(item['value'], 2):g}" for item in ordered]
    colors = [EMERALD if val >= 0 else CRIMSON for val in shap_vals]
    direction = ["supports" if val >= 0 else "argues against" for val in shap_vals]

    fig = go.Figure(
        go.Bar(
            x=shap_vals,
            y=y_labels,
            orientation="h",
            marker_color=colors,
            text=[f"{val:+.3f}" for val in shap_vals],
            textposition="outside",
            cliponaxis=False,
            customdata=[[item["feature"], item["value"], d] for item, d in zip(ordered, direction)],
            hovertemplate=(
                "<b>%{customdata[0]}</b> = %{customdata[1]:.2f}<br>"
                "SHAP impact: %{x:+.4f}<br>"
                f"This feature %{{customdata[2]}} <b>{crop}</b><extra></extra>"
            ),
        )
    )
    fig.add_vline(x=0, line_width=1, line_color=SLATE)
    fig.update_layout(
        title=f"SHAP Feature Contributions → '{crop.title()}'",
        xaxis_title=f"SHAP impact on predicted probability of '{crop.title()}'",
        yaxis_title=None,
        margin=dict(l=10, r=45, t=50, b=10),
        showlegend=False,
    )
    return style_plotly(fig, height=340)


def build_sensitivity_chart(
    curve: list[dict[str, Any]],
    feature_label: str,
    current_val: float,
) -> go.Figure:
    x_vals = [pt["feature_value"] for pt in curve]
    tracked_crops = list(curve[0]["probabilities"].keys())
    palette = [EMERALD_BRIGHT, SKY, AMBER]
    fig = go.Figure()
    for idx, crop in enumerate(tracked_crops):
        y_vals = [pt["probabilities"][crop] for pt in curve]
        fig.add_trace(
            go.Scatter(
                x=x_vals,
                y=y_vals,
                mode="lines+markers",
                name=crop.title(),
                line=dict(color=palette[idx % len(palette)], width=2.5),
                marker=dict(size=5),
                hovertemplate=f"<b>{crop.title()}</b><br>{feature_label}: %{{x:.2f}}<br>Probability: %{{y:.1f}}%<extra></extra>",
            )
        )
    fig.add_vline(
        x=current_val,
        line_dash="dash",
        line_color="#ECFDF5",
        annotation_text=f"Current ({current_val:.2f})",
        annotation_position="top right",
    )
    fig.update_layout(
        title=f"Continuous Sensitivity Sweep across {feature_label}",
        xaxis_title=feature_label,
        yaxis=dict(title="Predicted Probability (%)", range=[0, 105]),
        margin=dict(l=10, r=20, t=50, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return style_plotly(fig, height=330)


def build_forecast_chart(
    daily_forecast: list[dict[str, Any]],
    weekly_rain_sum: float,
    source: str = "live",
) -> go.Figure:
    """Dual-axis 7-day temperature (min/max) and daily rainfall forecast chart."""
    dates = [d["date"] for d in daily_forecast]
    t_max = [d["temp_max"] for d in daily_forecast]
    t_min = [d["temp_min"] for d in daily_forecast]
    rain = [d["rain_mm"] for d in daily_forecast]
    rain_top = max(5.0, round(max(rain, default=0.0) * 1.25, 1))
    suffix = " [Offline Fallback]" if source != "live" else ""

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Rainfall (mm)",
            x=dates,
            y=rain,
            yaxis="y2",
            marker_color="rgba(56, 189, 248, 0.55)",
            hovertemplate="%{x}<br>Rain: %{y:.1f} mm<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Max Temp (°C)",
            x=dates,
            y=t_max,
            mode="lines+markers",
            line=dict(color=AMBER, width=2.5),
            hovertemplate="%{x}<br>Max: %{y:.1f} °C<extra></extra>",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Min Temp (°C)",
            x=dates,
            y=t_min,
            mode="lines+markers",
            line=dict(color=EMERALD_BRIGHT, width=2.2, dash="dot"),
            hovertemplate="%{x}<br>Min: %{y:.1f} °C<extra></extra>",
        )
    )
    fig.update_layout(
        title=dict(
            text=f"7-Day Agro-Weather Forecast (Total Expected Rain: {weekly_rain_sum:.1f} mm){suffix}",
            y=0.96,
            x=0,
            xanchor="left",
        ),
        yaxis=dict(title="Temperature (°C)"),
        yaxis2=dict(
            title="Rainfall (mm)",
            overlaying="y",
            side="right",
            range=[0, rain_top],
            showgrid=False,
        ),
        margin=dict(l=10, r=15, t=78, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
    )
    return style_plotly(fig, height=325)


# ---------------------------------------------------------------------------
# Bootstrap
# ---------------------------------------------------------------------------
inject_custom_css()
metrics = load_metrics()
bounds = feature_bounds(metrics)
init_session_state(bounds)

if not PIPELINE_PATH.exists():
    st.error("`models/crop_pipeline.joblib` not found. Run `python src/train.py` first.")
    st.stop()

selected_model = metrics.get("selected_model", "RandomForest")
model_table: dict[str, dict[str, float]] = metrics.get("models", {})
selected_acc = model_table.get(selected_model, {}).get("test_accuracy")
acc_pct = f"{selected_acc * 100:.2f}%" if selected_acc is not None else "N/A"

# ---------------------------------------------------------------------------
# Sidebar — Global Location Search, Weather Telemetry & Soil Presets
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("🛰️ Farm Location & Weather")
    loc_mode = st.radio(
        "Location Selector",
        ["Quick Preset Hubs", "Search City / PIN Code", "Manual GPS Coordinates"],
        key="location_mode",
    )

    cand_name = st.session_state["selected_location_name"]
    cand_lat = float(st.session_state["lat"])
    cand_lon = float(st.session_state["lon"])
    cand_elev = float(st.session_state["elevation"])

    if loc_mode == "Search City / PIN Code":
        query_val = st.text_input(
            "City, District, or PIN Code",
            value="Patiala",
            key="location_query_input",
            help="Search any global city/district or postal code (e.g. 'Patiala', 'Ludhiana', 'Nashik', '10001').",
        )
        if st.button("🔍 Search Location", width="stretch"):
            with st.spinner("Searching Open-Meteo Geocoding…"):
                st.session_state["location_search_results"] = cached_search_locations(query_val)
                st.session_state["location_search_ran"] = True

        results = st.session_state.get("location_search_results", [])
        if results:
            labels = [r["display_name"] for r in results]
            chosen_label = st.selectbox("Matching Locations", labels, key="searched_location_select")
            chosen = next((r for r in results if r["display_name"] == chosen_label), results[0])
            cand_name = chosen["display_name"]
            cand_lat = float(chosen["lat"])
            cand_lon = float(chosen["lon"])
            cand_elev = float(chosen["elevation"])
        elif st.session_state.get("location_search_ran"):
            st.warning("No matching locations found. Try a city or district name like 'Patiala' or 'Nashik'.")

    elif loc_mode == "Quick Preset Hubs":
        preset_loc = st.selectbox(
            "Agricultural Hub",
            list(PRESET_LOCATIONS.keys()),
            key="preset_hub_select",
        )
        preset_info = PRESET_LOCATIONS[preset_loc]
        cand_name = preset_loc
        cand_lat = float(preset_info["lat"])
        cand_lon = float(preset_info["lon"])
        cand_elev = float(preset_info.get("elevation", 0.0))

    else:
        cand_lat = float(
            st.number_input("Latitude", -90.0, 90.0, float(st.session_state["lat"]), step=0.0001, format="%.4f", key="manual_lat")
        )
        cand_lon = float(
            st.number_input("Longitude", -180.0, 180.0, float(st.session_state["lon"]), step=0.0001, format="%.4f", key="manual_lon")
        )
        cand_name = f"Custom GPS ({cand_lat:.4f}, {cand_lon:.4f})"
        cand_elev = 0.0

    st.button(
        "📍 Set Location & Fetch Weather",
        type="primary",
        on_click=_set_location_and_fetch,
        args=(cand_name, cand_lat, cand_lon, cand_elev, bounds),
        width="stretch",
    )

    if st.session_state["weather_result"] is None or st.session_state["weather_result"].get("source") != "live":
        st.session_state["weather_result"] = get_live_weather(
            float(st.session_state["lat"]), float(st.session_state["lon"])
        )

    weather_state = st.session_state["weather_result"]
    active_loc = str(st.session_state["selected_location_name"])
    active_lat = float(st.session_state["lat"])
    active_lon = float(st.session_state["lon"])
    active_elev = float(st.session_state["elevation"])

    provider_name = weather_state.get("provider", "Open-Meteo")
    badge_cls = "pill-optimal" if weather_state["source"] == "live" else "pill-surplus"
    badge_txt = f"Live · {provider_name}" if weather_state["source"] == "live" else "Offline Fallback"
    st.markdown(f'<span class="status-pill {badge_cls}">{html.escape(badge_txt)}</span>', unsafe_allow_html=True)
    if weather_state["source"] != "live":
        if st.button("🔄 Retry Live Weather", key="retry_live_weather", width="stretch"):
            st.session_state["weather_result"] = get_live_weather(active_lat, active_lon)
            st.rerun()
    st.caption(f"📌 **{active_loc}**  \n`{active_lat:.4f}, {active_lon:.4f}` · Elev `{active_elev:.0f} m`")
    w1, w2 = st.columns(2)
    w1.metric("Temp", f"{weather_state['temperature']:.1f} °C")
    w2.metric("Humidity", f"{weather_state['humidity']:.0f} %")
    w3, w4 = st.columns(2)
    w3.metric("Wind", f"{weather_state.get('wind_speed', 0.0):.1f} km/h")
    w4.metric("7-Day Rain", f"{weather_state.get('weekly_rain_sum', 0.0):.1f} mm")

    st.divider()
    st.header("⚡ One-Click Soil Presets")
    st.caption("Load contrasting Indian agro-climatic profiles instantly:")
    for preset_name in SOIL_PRESETS:
        st.button(
            preset_name,
            key=f"preset_{preset_name}",
            on_click=_apply_soil_preset,
            args=(preset_name,),
            width="stretch",
        )

    st.divider()
    st.header("🧠 System Architecture")
    vision_ready = (PROJECT_ROOT / "models" / "finetuned_disease_model" / "config.json").exists()
    with st.container(border=True):
        st.markdown(
            f"**Tabular ML:** {selected_model} ({acc_pct} Acc)  \n"
            "**XAI Suite:** SHAP + Counterfactual + Grad-CAM  \n"
            f"**Vision:** YOLOv8 + {'Fine-Tuned' if vision_ready else 'Pretrained'} MobileNetV2  \n"
            "**Economics:** 2026–27 Indian MSP & Bags"
        )

# ---------------------------------------------------------------------------
# Ensure Default Prediction Exists Before Hero Banner Renders
# ---------------------------------------------------------------------------
soil_inputs = current_soil_inputs()
if st.session_state["last_prediction"] is None:
    try:
        engine = load_crop_engine()
        pred = engine.explain_prediction(soil_inputs)
        st.session_state["last_prediction"] = {"inputs": soil_inputs, "result": pred}
        sync_advisor_to_downstream(pred["predicted_crop"])
    except Exception as exc:
        st.session_state["last_prediction"] = {"inputs": soil_inputs, "result": None, "error": str(exc)}

last_pred_bundle = st.session_state["last_prediction"]
pred_result = last_pred_bundle.get("result") if last_pred_bundle else None
top_crop_now = pred_result["predicted_crop"] if pred_result else st.session_state["selected_crop"]

# ---------------------------------------------------------------------------
# Top Gradient Hero Banner
# ---------------------------------------------------------------------------
live_badge = "Live" if weather_state["source"] == "live" else "Fallback"
st.markdown(
    f"""
    <div class="hero-banner">
        <div class="hero-title">🌱 AgriSense AI — Multi-Modal Precision Agronomy &amp; XAI Command Center</div>
        <div class="hero-subtitle">
            Explainable Crop Recommendation · Counterfactual Simulator · 2026–27 Indian MSP Economics · YOLOv8 &amp; Grad-CAM Leaf Diagnostics
        </div>
        <div class="telemetry-row">
            <span class="tele-pill">📍 {html.escape(active_loc)} ({active_lat:.2f}, {active_lon:.2f})</span>
            <span class="tele-pill">🌡️ {soil_inputs['temperature']:.1f} °C ({live_badge})</span>
            <span class="tele-pill">💧 {soil_inputs['humidity']:.0f}% RH · 🌬️ {weather_state.get('wind_speed', 0.0):.1f} km/h</span>
            <span class="tele-pill">🌧️ 7-Day Forecast: {weather_state.get('weekly_rain_sum', 0.0):.1f} mm</span>
            <span class="tele-pill">🤖 {html.escape(selected_model)}: {acc_pct} Test Acc</span>
            <span class="tele-pill">🌾 Active Crop: {html.escape(str(st.session_state['selected_crop']).title())}</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---------------------------------------------------------------------------
# Interactive Location Map & 7-Day Agro-Forecast Panel
# ---------------------------------------------------------------------------
with st.expander("🗺️ Farm Location Map & 7-Day Agro-Weather Forecast", expanded=True):
    map_col, fc_col = st.columns([1, 1.65], gap="large")
    with map_col:
        st.map(
            pd.DataFrame([{"lat": active_lat, "lon": active_lon}]),
            zoom=10,
            color=EMERALD,
            height=300,
        )
        st.caption(
            f"Pinned Farm: **{active_loc}** · Lat `{active_lat:.4f}`, Lon `{active_lon:.4f}` · "
            f"Elevation `{active_elev:.0f} m`"
        )
    with fc_col:
        daily_fc = weather_state.get("daily_forecast") or []
        if daily_fc:
            st.plotly_chart(
                build_forecast_chart(
                    daily_fc,
                    float(weather_state.get("weekly_rain_sum", 0.0)),
                    source=str(weather_state.get("source", "live")),
                ),
                width="stretch",
            )
        else:
            st.info("7-day forecast unavailable.")

    act_col, msg_col = st.columns([1.1, 2.2])
    act_col.button(
        "✅ Apply Live Temp & Humidity to Soil Analyzer",
        on_click=_apply_weather_to_soil,
        args=(bounds,),
        width="stretch",
    )
    if st.session_state.get("weather_applied_banner"):
        msg_col.success(st.session_state["weather_applied_banner"], icon="✅")

# ---------------------------------------------------------------------------
# 5-View Workspace Navigation (Styled Glass Tabs)
# ---------------------------------------------------------------------------
tab_soil, tab_cf, tab_econ, tab_vision, tab_bench = st.tabs(VIEWS)

# ===========================================================================
# VIEW 1: Soil & XAI Command Center
# ===========================================================================
with tab_soil:
    left_col, right_col = st.columns([1, 1.55], gap="large")

    with left_col:
        st.subheader("Soil & Climate Telemetry")
        with st.form("crop_advisor_form"):
            f_left, f_right = st.columns(2)
            for idx, (key, feat, label, step, fmt) in enumerate(CROP_FORM_FIELDS):
                lo, hi = bounds[feat]
                target = f_left if idx % 2 == 0 else f_right
                target.number_input(
                    label, min_value=lo, max_value=hi, step=step, format=fmt, key=key,
                    help=f"Dataset range: {lo:g} – {hi:g}",
                )
            submitted = st.form_submit_button(
                "Analyze Soil & Recommend Crop", type="primary", width="stretch"
            )

        if submitted:
            soil_inputs = current_soil_inputs()
            try:
                engine = load_crop_engine()
                pred_result = engine.explain_prediction(soil_inputs)
                st.session_state["last_prediction"] = {"inputs": soil_inputs, "result": pred_result}
                sync_advisor_to_downstream(pred_result["predicted_crop"])
                top_crop_now = pred_result["predicted_crop"]
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")

        econ_now = calculate_crop_economics(
            top_crop_now,
            soil_inputs["N"],
            soil_inputs["P"],
            soil_inputs["K"],
            soil_inputs["ph"],
        )
        st.plotly_chart(build_shi_gauge(econ_now["soil_health_index"], top_crop_now), width="stretch")
        st.plotly_chart(build_soil_radar(soil_inputs, top_crop_now), width="stretch")

    with right_col:
        if pred_result is None:
            st.error("Unable to generate recommendation. Check trained model artifacts.")
        else:
            st.subheader("Top-3 Recommended Crops")
            medals = ["🥇 Rank #1", "🥈 Rank #2", "🥉 Rank #3"]
            for col, label, item in zip(st.columns(3), medals, pred_result["top_crops"]):
                with col:
                    glass_card(
                        label=label,
                        value=item["crop"].title(),
                        sub=f"{item['confidence']:.2f}% suitability",
                        badge=("Primary Choice", "pill-optimal") if label.startswith("🥇") else None,
                    )

            st.info(pred_result["summary"], icon="💡")
            st.plotly_chart(build_shap_chart(pred_result), width="stretch")

            st.markdown("#### Interactive Parameter Sensitivity Curve")
            sweep_options = {
                "Soil pH": ("ph", soil_inputs["ph"]),
                "Rainfall (mm)": ("rainfall", soil_inputs["rainfall"]),
                "Nitrogen — N (kg/ha)": ("N", soil_inputs["N"]),
                "Temperature (°C)": ("temperature", soil_inputs["temperature"]),
            }
            sweep_choice = st.selectbox(
                "Select feature to sweep across agronomic range",
                list(sweep_options.keys()),
                key="sensitivity_feature_select",
            )
            feat_code, cur_feat_val = sweep_options[sweep_choice]
            curve = load_crop_engine().compute_sensitivity_curve(soil_inputs, feat_code, num_points=25)
            st.plotly_chart(build_sensitivity_chart(curve, sweep_choice, cur_feat_val), width="stretch")

# ===========================================================================
# VIEW 2: Counterfactual "Target Crop" Simulator
# ===========================================================================
with tab_cf:
    st.subheader("🎯 Counterfactual 'Target Crop' Simulator")
    st.caption(
        "Ask 'What soil or irrigation adjustments would make my current field optimal for a specific target crop?'"
    )
    crop_list = sorted(IDEAL_CROP_NPK.keys())
    if st.session_state["cf_target_crop"] not in crop_list:
        st.session_state["cf_target_crop"] = crop_list[0]

    target_crop = st.selectbox(
        "Select Desired Target Crop",
        crop_list,
        key="cf_target_crop",
        format_func=str.title,
    )

    cf = load_crop_engine().compute_counterfactual(soil_inputs, target_crop)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        glass_card("Current Suitability", f"{cf['current_probability']:.2f}%", f"Current Top: {cf['current_top_crop'].title()}")
    with k2:
        glass_card(
            "Soil-Adjusted Suitability",
            f"{cf['adjusted_probability']:.2f}%",
            f"Projected Top: {cf['adjusted_top_crop'].title()}",
            badge=(f"{cf['probability_gain']:+.2f}% gain", "pill-optimal" if cf["probability_gain"] >= 0 else "pill-surplus"),
        )
    with k3:
        glass_card("Full Ideal Soil + Climate", f"{cf['full_profile_probability']:.2f}%", f"Median {target_crop.title()} profile")
    with k4:
        shi_cf = calculate_crop_economics(
            target_crop, soil_inputs["N"], soil_inputs["P"], soil_inputs["K"], soil_inputs["ph"]
        )["soil_health_index"]
        glass_card("Current Soil Fit (SHI)", f"{shi_cf['score']:.1f} / 100", f"Grade: {shi_cf['grade']}")

    st.info(cf["action_summary"], icon="🛠️")
    st.caption(cf["climate_note"])

    c_table, c_chart = st.columns([1.15, 1.25], gap="large")
    with c_table:
        st.markdown("#### Before vs. After Soil & Climate Deltas")
        delta_df = pd.DataFrame(
            [
                {
                    "Feature": f"{d['feature']} ({d['unit']})",
                    "Current": d["current"],
                    "Target Median": d["target"],
                    "Delta Needed": d["delta"],
                    "Adjustable": "Soil / Water" if d["controllable"] else "Ambient Climate",
                }
                for d in cf["deltas"]
            ]
        )
        st.dataframe(
            delta_df,
            hide_index=True,
            width="stretch",
            column_config={
                "Current": st.column_config.NumberColumn(format="%.2f"),
                "Target Median": st.column_config.NumberColumn(format="%.2f"),
                "Delta Needed": st.column_config.NumberColumn(format="%+.2f"),
            },
        )

    with c_chart:
        controllable_deltas = [d for d in cf["deltas"] if d["controllable"]]
        d_labels = [f"{d['feature']} ({d['unit']})" for d in controllable_deltas]
        d_vals = [d["delta"] for d in controllable_deltas]
        d_colors = [EMERALD if v >= 0 else AMBER for v in d_vals]
        cf_fig = go.Figure(
            go.Bar(
                x=d_labels,
                y=d_vals,
                marker_color=d_colors,
                text=[f"{v:+.1f}" for v in d_vals],
                textposition="outside",
                cliponaxis=False,
                hovertemplate="<b>%{x}</b><br>Required adjustment: %{y:+.2f}<extra></extra>",
            )
        )
        cf_fig.add_hline(y=0, line_width=1, line_color=SLATE)
        cf_fig.update_layout(
            title=f"Required Soil & Water Adjustments → {target_crop.title()}",
            yaxis_title="Delta (Target − Current)",
            margin=dict(l=10, r=10, t=50, b=10),
        )
        st.plotly_chart(style_plotly(cf_fig, height=360), width="stretch")

# ===========================================================================
# VIEW 3: Fertilizer, MSP Economics & Rotation Planner
# ===========================================================================
with tab_econ:
    st.subheader("💰 Fertilizer Prescription, 2026–27 MSP Economics & Rotation")
    crop_options = sorted(IDEAL_CROP_NPK.keys())
    if st.session_state["fert_crop"] not in crop_options:
        st.session_state["fert_crop"] = crop_options[0]

    c_crop, c_n, c_p, c_k, c_ph = st.columns([1.4, 1, 1, 1, 1])
    c_crop.selectbox(
        "Target Crop",
        crop_options,
        key="fert_crop",
        format_func=str.title,
        on_change=_sync_fertilizer_to_session,
        args=(bounds,),
    )
    c_n.number_input(
        "Current N (kg/ha)",
        *FERT_BOUNDS["fert_n"],
        step=1.0,
        format="%.1f",
        key="fert_n",
        on_change=_sync_fertilizer_to_session,
        args=(bounds,),
    )
    c_p.number_input(
        "Current P (kg/ha)",
        *FERT_BOUNDS["fert_p"],
        step=1.0,
        format="%.1f",
        key="fert_p",
        on_change=_sync_fertilizer_to_session,
        args=(bounds,),
    )
    c_k.number_input(
        "Current K (kg/ha)",
        *FERT_BOUNDS["fert_k"],
        step=1.0,
        format="%.1f",
        key="fert_k",
        on_change=_sync_fertilizer_to_session,
        args=(bounds,),
    )
    c_ph.number_input(
        "Current Soil pH",
        *FERT_BOUNDS["fert_ph"],
        step=0.1,
        format="%.2f",
        key="fert_ph",
        on_change=_sync_fertilizer_to_session,
        args=(bounds,),
    )
    st.session_state["selected_crop"] = st.session_state["fert_crop"]

    econ = calculate_crop_economics(
        st.session_state["fert_crop"],
        float(st.session_state["fert_n"]),
        float(st.session_state["fert_p"]),
        float(st.session_state["fert_k"]),
        float(st.session_state["fert_ph"]),
    )
    plan = econ["fertilizer_plan"]
    analysis = plan["nutrient_analysis"]
    bags = econ["bags"]

    # Top Economics KPI Cards
    e1, e2, e3, e4 = st.columns(4)
    with e1:
        glass_card("Gross Revenue / ha", f"₹{econ['gross_revenue_inr']:,.0f}", f"{econ['price_basis']} · ₹{econ['price_inr_per_qtl']:,.0f}/qtl × {econ['avg_yield_qtl_per_ha']:.0f} qtl")
    with e2:
        glass_card("Total Input Cost / ha", f"₹{econ['total_cost_inr']:,.0f}", f"Fertilizer ₹{econ['fertilizer_cost_inr']:,.0f} + Base ₹{econ['base_cultivation_cost_inr']:,.0f}")
    with e3:
        glass_card(
            "Projected Net Profit",
            f"₹{econ['net_profit_inr']:,.0f} / ha",
            f"ROI: {econ['roi_percent']:.1f}%",
            badge=("Profitable" if econ["net_profit_inr"] > 0 else "Loss Risk", "pill-optimal" if econ["net_profit_inr"] > 0 else "pill-deficient"),
        )
    with e4:
        shi = econ["soil_health_index"]
        glass_card("Soil Health Index", f"{shi['score']:.1f} / 100", f"Grade: {shi['grade']}")

    col_npk, col_bags = st.columns([1.2, 1], gap="large")
    with col_npk:
        nutrient_labels = ["Nitrogen (N)", "Phosphorus (P)", "Potassium (K)"]
        current_vals = [analysis[n]["current"] for n in ("N", "P", "K")]
        target_vals = [analysis[n]["target"] for n in ("N", "P", "K")]
        npk_fig = go.Figure(
            [
                go.Bar(
                    name="Current Soil", x=nutrient_labels, y=current_vals,
                    marker_color=SLATE, text=[f"{v:.0f}" for v in current_vals],
                    textposition="outside", cliponaxis=False,
                ),
                go.Bar(
                    name=f"Ideal Target ({econ['crop'].title()})", x=nutrient_labels, y=target_vals,
                    marker_color=EMERALD, text=[f"{v:.0f}" for v in target_vals],
                    textposition="outside", cliponaxis=False,
                ),
            ]
        )
        npk_fig.update_layout(
            title=f"Current Soil vs. Ideal {econ['crop'].title()} Target NPK (kg/ha)",
            barmode="group",
            yaxis_title="kg/ha",
            margin=dict(l=10, r=10, t=50, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(style_plotly(npk_fig, height=380), width="stretch")

    with col_bags:
        st.markdown("#### Fertilizer Bags & Cost Breakdown")
        for fert_name, nutrient_key, label in [
            ("Urea", "N", "Urea (46% N · 45 kg bag)"),
            ("DAP", "P", "DAP (18% N, 46% P · 50 kg bag)"),
            ("MOP", "K", "MOP (60% K · 50 kg bag)"),
        ]:
            b = bags[fert_name]
            status = analysis[nutrient_key]["status"]
            pill_cls = {"Deficient": "pill-deficient", "Optimal": "pill-optimal", "Surplus": "pill-surplus"}[status]
            glass_card(
                label=label,
                value=f"{b['kg_ha']:.2f} kg/ha  ({b['bags']:.2f} bags)",
                sub=f"Cost: ₹{b['cost_inr']:,.2f}/ha  ·  {nutrient_key} Gap: {analysis[nutrient_key]['gap']:+.1f} kg/ha",
                badge=(f"{nutrient_key}: {status}", pill_cls),
            )

    # Top-3 Crop Profitability Comparison
    top_names = [item["crop"] for item in (pred_result["top_crops"] if pred_result else [{"crop": econ["crop"]}])]
    if econ["crop"] not in [c.lower() for c in top_names]:
        top_names = [econ["crop"]] + top_names[:2]
    comp = compare_top_crops_economics(
        top_names,
        float(st.session_state["fert_n"]),
        float(st.session_state["fert_p"]),
        float(st.session_state["fert_k"]),
        float(st.session_state["fert_ph"]),
    )
    if comp:
        comp_crops = [c["crop"].title() for c in comp]
        econ_fig = go.Figure(
            [
                go.Bar(name="Gross Revenue", x=comp_crops, y=[c["gross_revenue_inr"] for c in comp], marker_color=SKY),
                go.Bar(name="Total Cost", x=comp_crops, y=[c["total_cost_inr"] for c in comp], marker_color=AMBER),
                go.Bar(name="Net Profit", x=comp_crops, y=[c["net_profit_inr"] for c in comp], marker_color=EMERALD),
            ]
        )
        econ_fig.update_layout(
            title="2026–27 Indian MSP Profitability Comparison Across Candidate Crops (₹/ha)",
            barmode="group",
            yaxis_title="₹ / hectare",
            margin=dict(l=10, r=10, t=55, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(style_plotly(econ_fig, height=360), width="stretch")

    ph_col, split_col, rot_col = st.columns(3, gap="medium")
    ph_advice = plan["ph_advice"]
    with ph_col:
        st.markdown("#### Soil pH Amendment")
        msg = f"**{ph_advice['status']}** (pH {ph_advice['current_ph']:.2f}, ideal {ph_advice['ideal_range'][0]:.1f}–{ph_advice['ideal_range'][1]:.1f}) — **{ph_advice['amendment']}**\n\n{ph_advice['advice']}"
        if ph_advice["status"] == "Optimal":
            st.success(msg, icon="✅")
        else:
            st.warning(msg, icon="⚠️")
    with split_col:
        st.markdown("#### Split-Application Timing")
        lines = [
            f"- **{s['stage']}:** Urea {s['urea_kg_ha']:.1f} · DAP {s['dap_kg_ha']:.1f} · MOP {s['mop_kg_ha']:.1f} kg/ha"
            for s in plan["split_application_advice"]
        ]
        st.info("\n".join(lines), icon="🗓️")
    with rot_col:
        st.markdown("#### 2-Season Crop Rotation")
        rot = econ["rotation"]
        st.success(f"**{rot['two_season_plan']}**\n\n{rot['rationale']}", icon="🔄")

# ===========================================================================
# VIEW 4: Multi-Leaf Disease & Grad-CAM Scanner
# ===========================================================================
with tab_vision:
    st.subheader("🔬 Multi-Leaf Disease & Grad-CAM Attention Scanner")
    up_col, filter_col, sample_col, mode_col = st.columns([1.6, 1.1, 1.1, 1.1], gap="medium")

    uploaded = up_col.file_uploader("Upload Crop Leaf Photo (JPG / PNG)", type=["jpg", "jpeg", "png"], key="leaf_upload")
    vision_crops = get_vision_crops()
    if st.session_state.get("vision_crop_filter") not in vision_crops:
        st.session_state["vision_crop_filter"] = "Auto-Detect"
    crop_filter = filter_col.selectbox("Crop Species Filter", vision_crops, key="vision_crop_filter")

    sample_options = ["None", "Synthetic Sample Leaf"]
    plantdoc_sample = sample_plantdoc_leaf()
    if plantdoc_sample is not None:
        sample_options.append("Real PlantDoc Field Sample")
    sample_choice = sample_col.selectbox("Demo Sample Preset", sample_options, key="vision_sample_choice")

    visual_mode = mode_col.radio(
        "Visual Overlay",
        ["Side-by-Side (YOLOv8 + Grad-CAM)", "YOLOv8 Multi-Leaf Boxes", "Grad-CAM Heatmap"],
        key="vision_visual_mode",
    )

    image_bytes: bytes | None = None
    image_caption = ""
    if uploaded is not None:
        image_bytes = uploaded.getvalue()
        image_caption = f"Uploaded: {uploaded.name}"
    elif sample_choice == "Synthetic Sample Leaf":
        image_bytes = synthetic_leaf_bytes()
        image_caption = "Synthetic sample leaf (demo only)"
    elif sample_choice == "Real PlantDoc Field Sample" and plantdoc_sample is not None:
        image_bytes, image_caption = plantdoc_sample

    if image_bytes is None:
        st.info(
            "Upload a field leaf photo or choose a **Demo Sample Preset** above to run two-stage YOLOv8 localization, MobileNetV2 diagnosis, and Grad-CAM explainability.",
            icon="📷",
        )
    else:
        try:
            Image.open(io.BytesIO(image_bytes)).verify()
            valid_img = True
        except Exception:
            valid_img = False
            st.error("Invalid image file. Please upload a valid JPG or PNG.")

        if valid_img:
            scan: dict[str, Any] | None = None
            with st.spinner("Running YOLOv8 localization + MobileNetV2 TTA + Grad-CAM…"):
                try:
                    scan = scan_leaf(image_bytes, crop_filter=crop_filter)
                    st.session_state["last_disease_scan"] = scan
                except Exception as exc:
                    st.error(f"Leaf scanner error: {exc}")

            if scan is not None:
                left_vis, right_diag = st.columns([1.15, 1.25], gap="large")
                with left_vis:
                    if visual_mode == "YOLOv8 Multi-Leaf Boxes":
                        st.image(scan["annotated_image"], caption=f"YOLOv8 Localization · {image_caption}", width="stretch")
                    elif visual_mode == "Grad-CAM Heatmap":
                        st.image(scan["gradcam_image"], caption="Grad-CAM Spatial Attention Heatmap", width="stretch")
                    else:
                        v1, v2 = st.columns(2)
                        v1.image(scan["annotated_image"], caption="YOLOv8 Multi-Leaf Boxes", width="stretch")
                        v2.image(scan["gradcam_image"], caption="Grad-CAM Attention", width="stretch")

                    st.caption(
                        f"YOLOv8 detected **{scan['leaf_count']}** leaf region(s) · "
                        f"Classifier: **{'Fine-tuned PlantDoc MobileNetV2' if scan['model_source'] == 'finetuned' else 'Pretrained MobileNetV2'}** · "
                        f"Filter: **{crop_filter}**"
                    )

                with right_diag:
                    all_healthy = all(leaf["is_healthy"] for leaf in scan["leaf_results"])
                    banner = f"**Primary / Worst-Case:** {scan['crop']} — {scan['condition']} ({scan['confidence']:.2f}%) · **Regions Analyzed:** {len(scan['leaf_results'])}"
                    if all_healthy:
                        st.success(f"**Healthy foliage detected**\n\n{banner}", icon="✅")
                    else:
                        st.error(f"**Pathogen Alert**\n\n{banner}", icon="⚠️")

                    for leaf in scan["leaf_results"]:
                        with st.container(border=True):
                            h_col, b_col = st.columns([2.2, 1])
                            h_col.markdown(f"**Leaf #{leaf['leaf_id']} — {leaf['crop']} · {leaf['condition']}**")
                            pill = status_pill_html("Healthy" if leaf["is_healthy"] else "Pathogen Alert")
                            b_col.markdown(pill, unsafe_allow_html=True)
                            for rank, p in enumerate(leaf["top_predictions"], start=1):
                                st.progress(
                                    clamp(p["confidence"] / 100.0, 0.0, 1.0),
                                    text=f"{rank}. {p['label']} — {p['confidence']:.2f}%",
                                )

                    with st.expander("🌿 Organic Remedy", expanded=True):
                        st.write(scan["organic_remedy"])
                    with st.expander("🧴 Chemical Treatment"):
                        st.write(scan["chemical_treatment"])
                    with st.expander("🛡️ Preventive Measures"):
                        st.write(scan["preventive_measures"])
                    with st.expander("⚖️ Agronomic Nutrient Interaction Warning", expanded=True):
                        st.warning(scan["nutrient_warning"])

# ===========================================================================
# VIEW 5: Model Benchmarks & Export Dossier
# ===========================================================================
with tab_bench:
    st.subheader("📊 Model Benchmarks & Export Agronomy Dossier")
    if not metrics or not model_table:
        st.warning("`models/metrics.json` not found — run `python src/train.py`.")
    else:
        dataset = metrics.get("dataset", {})
        best_acc = max(m["test_accuracy"] for m in model_table.values())

        k1, k2, k3, k4 = st.columns(4)
        with k1:
            glass_card("Total Samples", f"{dataset.get('row_count', 0):,}", "Crop_recommendation.csv")
        with k2:
            glass_card("Crop Classes", f"{dataset.get('num_crops', 0)}", "Stratified 80/20 split")
        with k3:
            glass_card("Production Model", selected_model, "Selected for SHAP TreeExplainer")
        with k4:
            glass_card("Best Test Accuracy", f"{best_acc * 100:.2f}%", "5-Fold CV validated")

        bench_rows = [
            {
                "Model": name,
                "Test Accuracy": m["test_accuracy"],
                "Macro F1-Score": m["macro_f1"],
                "5-Fold CV (Mean ± Std)": f"{m['cv_accuracy_mean']:.4f} ± {m['cv_accuracy_std']:.4f}",
                "Production": "✅ Selected" if name == selected_model else "",
            }
            for name, m in model_table.items()
        ]
        st.dataframe(
            pd.DataFrame(bench_rows),
            hide_index=True,
            width="stretch",
            column_config={
                "Test Accuracy": st.column_config.NumberColumn(format="%.4f"),
                "Macro F1-Score": st.column_config.NumberColumn(format="%.4f"),
            },
        )

        metric_defs = [("Test Accuracy", "test_accuracy"), ("Macro F1", "macro_f1"), ("5-Fold CV Accuracy", "cv_accuracy_mean")]
        model_colors = {"RandomForest": EMERALD, "XGBoost": SKY, "LightGBM": AMBER}
        bench_fig = go.Figure()
        for name, m in model_table.items():
            values = [m[key] for _, key in metric_defs]
            bench_fig.add_trace(
                go.Bar(
                    name=name,
                    x=[lbl for lbl, _ in metric_defs],
                    y=values,
                    marker_color=model_colors.get(name, SLATE),
                    text=[f"{v:.4f}" for v in values],
                    textposition="outside",
                    cliponaxis=False,
                    error_y=dict(type="data", array=[0.0, 0.0, m["cv_accuracy_std"]], visible=True),
                )
            )
        all_values = [m[key] for m in model_table.values() for _, key in metric_defs]
        y_floor = min(0.95, math.floor((min(all_values) - 0.005) * 100) / 100)
        bench_fig.update_layout(
            title="Classifier Benchmark Comparison (Zoomed Y-Axis)",
            barmode="group",
            yaxis=dict(range=[y_floor, 1.0], title="Score", tickformat=".1%"),
            margin=dict(l=10, r=10, t=55, b=10),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0),
        )
        st.plotly_chart(style_plotly(bench_fig, height=390), width="stretch")

    st.divider()
    st.markdown("### 📄 Downloadable Field Agronomy & ML Diagnostic Dossier")
    report_crop = str(st.session_state["selected_crop"])
    report_soil_inputs = {
        **soil_inputs,
        "N": float(st.session_state["fert_n"]),
        "P": float(st.session_state["fert_p"]),
        "K": float(st.session_state["fert_k"]),
        "ph": float(st.session_state["fert_ph"]),
    }
    econ_for_report = calculate_crop_economics(
        report_crop,
        report_soil_inputs["N"],
        report_soil_inputs["P"],
        report_soil_inputs["K"],
        report_soil_inputs["ph"],
    )
    dossier = generate_agronomy_dossier(
        {
            "generated_at": datetime.now().strftime("%Y-%m-%d %H:%M"),
            "location": active_loc,
            "lat": active_lat,
            "lon": active_lon,
            "elevation": active_elev,
            "weather": weather_state,
            "soil_inputs": report_soil_inputs,
            "prediction": pred_result,
            "economics": econ_for_report,
            "disease_scan": st.session_state.get("last_disease_scan"),
        }
    )

    d1, d2 = st.columns(2)
    d1.download_button(
        "⬇️ Download Agronomy Report (.md)",
        data=dossier["markdown"],
        file_name=f"agrisense_dossier_{report_crop.lower()}.md",
        mime="text/markdown",
        type="primary",
        width="stretch",
    )
    d2.download_button(
        "⬇️ Download Printable Report (.html)",
        data=dossier["html"],
        file_name=f"agrisense_dossier_{report_crop.lower()}.html",
        mime="text/html",
        width="stretch",
    )

    with st.expander("Preview Live Agronomy Dossier (Markdown)", expanded=True):
        st.markdown(dossier["markdown"])
