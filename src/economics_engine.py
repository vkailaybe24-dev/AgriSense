"""Indian MSP economics, fertilizer bag costing, Soil Health Index, and crop rotation engine."""

from __future__ import annotations

from typing import Any

from src.fertilizer_engine import IDEAL_CROP_NPK, calculate_fertilizer_plan

UREA_BAG_KG = 45.0
UREA_PRICE_INR = 266.50
DAP_BAG_KG = 50.0
DAP_PRICE_INR = 1350.00
MOP_BAG_KG = 50.0
MOP_PRICE_INR = 1700.00

# 2026-27 Indian MSP / mandi benchmarks, yields (qtl/ha), cultivation costs (excl. fertilizer), and rotations.
CROP_ECONOMICS: dict[str, dict[str, Any]] = {
    "rice": {
        "msp_or_market_inr_per_qtl": 2441.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 42.0,
        "base_cultivation_cost_inr_per_ha": 42000.0,
        "rotation_next_crops": ["lentil", "chickpea"],
        "rotation_rationale": "Follow paddy with Rabi legumes (lentil or chickpea) to fix atmospheric nitrogen (35-50 kg N/ha) and break cereal pest cycles.",
    },
    "maize": {
        "msp_or_market_inr_per_qtl": 2400.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 36.0,
        "base_cultivation_cost_inr_per_ha": 34000.0,
        "rotation_next_crops": ["chickpea", "mungbean"],
        "rotation_rationale": "Rotate exhaustive maize with chickpea or mungbean to replenish topsoil nitrogen and improve organic carbon.",
    },
    "chickpea": {
        "msp_or_market_inr_per_qtl": 5875.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 14.0,
        "base_cultivation_cost_inr_per_ha": 26000.0,
        "rotation_next_crops": ["maize", "rice"],
        "rotation_rationale": "Cereals such as maize or rice capitalize on residual biological nitrogen fixed by chickpea root nodules.",
    },
    "kidneybeans": {
        "msp_or_market_inr_per_qtl": 8500.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 15.0,
        "base_cultivation_cost_inr_per_ha": 30000.0,
        "rotation_next_crops": ["maize", "rice"],
        "rotation_rationale": "Pair rajma/kidneybeans with maize or upland rice in rotation to balance potassium uptake and soil structure.",
    },
    "pigeonpeas": {
        "msp_or_market_inr_per_qtl": 8000.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 13.0,
        "base_cultivation_cost_inr_per_ha": 28000.0,
        "rotation_next_crops": ["maize", "cotton"],
        "rotation_rationale": "Deep-rooted pigeonpea loosens compacted subsoil and leaves rich leaf-litter nitrogen for subsequent maize or cotton.",
    },
    "mothbeans": {
        "msp_or_market_inr_per_qtl": 7400.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 9.0,
        "base_cultivation_cost_inr_per_ha": 18000.0,
        "rotation_next_crops": ["cotton", "maize"],
        "rotation_rationale": "Drought-hardy mothbean acts as a protective cover legume before arid-zone cotton or Kharif maize.",
    },
    "mungbean": {
        "msp_or_market_inr_per_qtl": 8768.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 11.0,
        "base_cultivation_cost_inr_per_ha": 22000.0,
        "rotation_next_crops": ["rice", "maize"],
        "rotation_rationale": "Short-duration summer mungbean supplies green manure and nitrogen ahead of Kharif rice or maize.",
    },
    "blackgram": {
        "msp_or_market_inr_per_qtl": 7800.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 11.5,
        "base_cultivation_cost_inr_per_ha": 23000.0,
        "rotation_next_crops": ["rice", "jute"],
        "rotation_rationale": "Blackgram suppresses weeds and enriches soil nitrogen before high-biomass rice or jute.",
    },
    "lentil": {
        "msp_or_market_inr_per_qtl": 7390.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 13.0,
        "base_cultivation_cost_inr_per_ha": 24000.0,
        "rotation_next_crops": ["rice", "maize"],
        "rotation_rationale": "Post-lentil fields support high-yielding Kharif rice or maize with reduced basal urea requirements.",
    },
    "pomegranate": {
        "msp_or_market_inr_per_qtl": 7500.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 110.0,
        "base_cultivation_cost_inr_per_ha": 145000.0,
        "rotation_next_crops": ["mungbean", "chickpea"],
        "rotation_rationale": "Intercrop orchard alleys with nitrogen-fixing mungbean or chickpea to boost moisture retention and soil biology.",
    },
    "banana": {
        "msp_or_market_inr_per_qtl": 1800.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 350.0,
        "base_cultivation_cost_inr_per_ha": 185000.0,
        "rotation_next_crops": ["mungbean", "blackgram"],
        "rotation_rationale": "Rotate ratoon banana blocks with short-cycle pulses (mungbean/blackgram) to break Fusarium wilt pressure.",
    },
    "mango": {
        "msp_or_market_inr_per_qtl": 4500.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 95.0,
        "base_cultivation_cost_inr_per_ha": 110000.0,
        "rotation_next_crops": ["pigeonpeas", "mungbean"],
        "rotation_rationale": "Perennial mango orchards benefit from pulse intercropping (pigeonpea/mungbean) to add organic biomass.",
    },
    "grapes": {
        "msp_or_market_inr_per_qtl": 5500.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 160.0,
        "base_cultivation_cost_inr_per_ha": 240000.0,
        "rotation_next_crops": ["mungbean", "blackgram"],
        "rotation_rationale": "Grow shallow-rooted cover legumes between vineyard rows to prevent erosion and buffer potassium.",
    },
    "watermelon": {
        "msp_or_market_inr_per_qtl": 1200.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 220.0,
        "base_cultivation_cost_inr_per_ha": 72000.0,
        "rotation_next_crops": ["mungbean", "maize"],
        "rotation_rationale": "Rotate cucurbits with mungbean or maize to disrupt soil-borne wilt and vine borers.",
    },
    "muskmelon": {
        "msp_or_market_inr_per_qtl": 1800.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 150.0,
        "base_cultivation_cost_inr_per_ha": 68000.0,
        "rotation_next_crops": ["chickpea", "maize"],
        "rotation_rationale": "Follow summer muskmelon with chickpea or maize to avoid continuous cucurbit nematode buildup.",
    },
    "apple": {
        "msp_or_market_inr_per_qtl": 6500.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 110.0,
        "base_cultivation_cost_inr_per_ha": 165000.0,
        "rotation_next_crops": ["kidneybeans", "lentil"],
        "rotation_rationale": "Temperate apple orchards pair well with kidneybeans or lentil understory cover to stabilize soil N.",
    },
    "orange": {
        "msp_or_market_inr_per_qtl": 3800.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 115.0,
        "base_cultivation_cost_inr_per_ha": 115000.0,
        "rotation_next_crops": ["chickpea", "mungbean"],
        "rotation_rationale": "Citrus basins thrive with seasonal chickpea or mungbean intercrops that suppress weeds and add N.",
    },
    "papaya": {
        "msp_or_market_inr_per_qtl": 1600.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 320.0,
        "base_cultivation_cost_inr_per_ha": 135000.0,
        "rotation_next_crops": ["blackgram", "maize"],
        "rotation_rationale": "After a 2-year papaya cycle, rotate with blackgram or maize to break ringspot and root-rot cycles.",
    },
    "coconut": {
        "msp_or_market_inr_per_qtl": 3200.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 95.0,
        "base_cultivation_cost_inr_per_ha": 85000.0,
        "rotation_next_crops": ["banana", "blackgram"],
        "rotation_rationale": "Multi-tier coconut gardens maximize income per hectare when intercropped with banana or blackgram.",
    },
    "cotton": {
        "msp_or_market_inr_per_qtl": 8267.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 20.0,
        "base_cultivation_cost_inr_per_ha": 52000.0,
        "rotation_next_crops": ["chickpea", "pigeonpeas"],
        "rotation_rationale": "Rotate deep-feeding cotton with chickpea or pigeonpea to restore soil nitrogen and break bollworm cycles.",
    },
    "jute": {
        "msp_or_market_inr_per_qtl": 5650.0,
        "price_basis": "MSP 2026-27",
        "avg_yield_qtl_per_ha": 26.0,
        "base_cultivation_cost_inr_per_ha": 46000.0,
        "rotation_next_crops": ["rice", "lentil"],
        "rotation_rationale": "Follow jute with transplanted rice or Rabi lentil; decaying jute leaves return substantial organic potash.",
    },
    "coffee": {
        "msp_or_market_inr_per_qtl": 24000.0,
        "price_basis": "Mandi Benchmark",
        "avg_yield_qtl_per_ha": 11.0,
        "base_cultivation_cost_inr_per_ha": 95000.0,
        "rotation_next_crops": ["pigeonpeas", "orange"],
        "rotation_rationale": "Shade-grown coffee estates pair naturally with orange trees or leguminous pigeonpea shade cover.",
    },
}


def compute_soil_health_index(
    crop: str,
    current_n: float,
    current_p: float,
    current_k: float,
    current_ph: float,
) -> dict[str, Any]:
    """Compute a 0-100 composite Soil Health Index scoring NPK balance and pH optimality."""
    crop_key = crop.strip().lower()
    if crop_key not in IDEAL_CROP_NPK:
        raise ValueError(f"Unsupported crop '{crop}' for Soil Health Index.")

    spec = IDEAL_CROP_NPK[crop_key]
    factor_scores: dict[str, float] = {}

    for nutrient, current_val in (("N", current_n), ("P", current_p), ("K", current_k)):
        target_val = max(float(spec[nutrient]), 1.0)
        rel_dev = abs(float(current_val) - target_val) / max(target_val, 25.0)
        # Mild surplus penalizes less sharply than severe deficiency.
        if float(current_val) > target_val:
            rel_dev *= 0.65
        factor_scores[nutrient] = round(max(0.0, 25.0 * (1.0 - min(rel_dev, 1.0))), 1)

    min_ph, max_ph = spec["ph_range"]
    if min_ph <= current_ph <= max_ph:
        ph_score = 25.0
    else:
        dist = (min_ph - current_ph) if current_ph < min_ph else (current_ph - max_ph)
        ph_score = max(0.0, 25.0 * (1.0 - min(dist / 2.0, 1.0)))
    factor_scores["pH"] = round(ph_score, 1)

    total_score = round(min(100.0, max(0.0, sum(factor_scores.values()))), 1)
    if total_score >= 85.0:
        grade = "Excellent"
    elif total_score >= 70.0:
        grade = "Good"
    elif total_score >= 50.0:
        grade = "Moderate"
    else:
        grade = "Needs Attention"

    return {
        "score": total_score,
        "grade": grade,
        "breakdown": factor_scores,
    }


def calculate_crop_economics(
    crop: str,
    current_n: float,
    current_p: float,
    current_k: float,
    current_ph: float,
    fert_plan: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Compute Indian MSP gross revenue, bag counts, fertilizer cost, net profit, ROI, and rotation."""
    crop_key = crop.strip().lower()
    if crop_key not in CROP_ECONOMICS:
        supported = ", ".join(sorted(CROP_ECONOMICS.keys()))
        raise ValueError(f"Unsupported crop '{crop}'. Supported crops: {supported}")

    if fert_plan is None:
        fert_plan = calculate_fertilizer_plan(crop_key, current_n, current_p, current_k, current_ph)

    econ = CROP_ECONOMICS[crop_key]
    dosages = fert_plan["dosages_kg_per_ha"]

    urea_kg = float(dosages["Urea"])
    dap_kg = float(dosages["DAP"])
    mop_kg = float(dosages["MOP"])

    urea_bags = round(urea_kg / UREA_BAG_KG, 2)
    dap_bags = round(dap_kg / DAP_BAG_KG, 2)
    mop_bags = round(mop_kg / MOP_BAG_KG, 2)

    urea_cost = round(urea_bags * UREA_PRICE_INR, 2)
    dap_cost = round(dap_bags * DAP_PRICE_INR, 2)
    mop_cost = round(mop_bags * MOP_PRICE_INR, 2)
    fertilizer_cost = round(urea_cost + dap_cost + mop_cost, 2)

    base_cost = float(econ["base_cultivation_cost_inr_per_ha"])
    total_cost = round(base_cost + fertilizer_cost, 2)

    price_per_qtl = float(econ["msp_or_market_inr_per_qtl"])
    avg_yield = float(econ["avg_yield_qtl_per_ha"])
    gross_revenue = round(price_per_qtl * avg_yield, 2)
    net_profit = round(gross_revenue - total_cost, 2)
    roi_percent = round((net_profit / total_cost) * 100.0, 1) if total_cost > 0 else 0.0

    shi = compute_soil_health_index(crop_key, current_n, current_p, current_k, current_ph)
    next_crops = list(econ["rotation_next_crops"])

    return {
        "crop": crop_key,
        "price_basis": econ["price_basis"],
        "price_inr_per_qtl": price_per_qtl,
        "avg_yield_qtl_per_ha": avg_yield,
        "gross_revenue_inr": gross_revenue,
        "base_cultivation_cost_inr": base_cost,
        "fertilizer_cost_inr": fertilizer_cost,
        "total_cost_inr": total_cost,
        "net_profit_inr": net_profit,
        "roi_percent": roi_percent,
        "bags": {
            "Urea": {"kg_ha": urea_kg, "bag_size_kg": UREA_BAG_KG, "bags": urea_bags, "cost_inr": urea_cost, "bag_price_inr": UREA_PRICE_INR},
            "DAP": {"kg_ha": dap_kg, "bag_size_kg": DAP_BAG_KG, "bags": dap_bags, "cost_inr": dap_cost, "bag_price_inr": DAP_PRICE_INR},
            "MOP": {"kg_ha": mop_kg, "bag_size_kg": MOP_BAG_KG, "bags": mop_bags, "cost_inr": mop_cost, "bag_price_inr": MOP_PRICE_INR},
        },
        "soil_health_index": shi,
        "rotation": {
            "next_crops": next_crops,
            "rationale": econ["rotation_rationale"],
            "two_season_plan": f"Season 1: {crop_key.title()} -> Season 2: {' / '.join(c.title() for c in next_crops)}",
        },
        "fertilizer_plan": fert_plan,
    }


def compare_top_crops_economics(
    crops: list[str],
    current_n: float,
    current_p: float,
    current_k: float,
    current_ph: float,
) -> list[dict[str, Any]]:
    """Compute economic projections for a list of candidate crops."""
    return [
        calculate_crop_economics(crop, current_n, current_p, current_k, current_ph)
        for crop in crops
        if crop.strip().lower() in CROP_ECONOMICS
    ]
