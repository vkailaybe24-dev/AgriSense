"""NPK deficit analysis and Indian fertilizer dosage optimizer for AgriSense AI."""

from __future__ import annotations

from typing import Any

IDEAL_CROP_NPK: dict[str, dict[str, Any]] = {
    "rice": {"N": 90.0, "P": 45.0, "K": 45.0, "ph_range": (5.8, 7.0)},
    "maize": {"N": 100.0, "P": 50.0, "K": 40.0, "ph_range": (5.8, 7.0)},
    "chickpea": {"N": 40.0, "P": 65.0, "K": 80.0, "ph_range": (6.0, 7.5)},
    "kidneybeans": {"N": 25.0, "P": 65.0, "K": 25.0, "ph_range": (5.8, 7.0)},
    "pigeonpeas": {"N": 25.0, "P": 65.0, "K": 25.0, "ph_range": (5.5, 7.0)},
    "mothbeans": {"N": 20.0, "P": 45.0, "K": 25.0, "ph_range": (6.0, 7.5)},
    "mungbean": {"N": 20.0, "P": 45.0, "K": 25.0, "ph_range": (6.0, 7.5)},
    "blackgram": {"N": 40.0, "P": 65.0, "K": 25.0, "ph_range": (6.0, 7.5)},
    "lentil": {"N": 20.0, "P": 65.0, "K": 25.0, "ph_range": (6.0, 7.5)},
    "pomegranate": {"N": 25.0, "P": 25.0, "K": 45.0, "ph_range": (5.5, 7.2)},
    "banana": {"N": 110.0, "P": 80.0, "K": 55.0, "ph_range": (5.5, 7.0)},
    "mango": {"N": 25.0, "P": 30.0, "K": 35.0, "ph_range": (5.5, 7.0)},
    "grapes": {"N": 25.0, "P": 130.0, "K": 200.0, "ph_range": (5.5, 7.0)},
    "watermelon": {"N": 100.0, "P": 20.0, "K": 50.0, "ph_range": (6.0, 7.0)},
    "muskmelon": {"N": 100.0, "P": 20.0, "K": 50.0, "ph_range": (6.0, 7.0)},
    "apple": {"N": 25.0, "P": 130.0, "K": 200.0, "ph_range": (5.5, 6.8)},
    "orange": {"N": 25.0, "P": 20.0, "K": 15.0, "ph_range": (6.0, 7.5)},
    "papaya": {"N": 50.0, "P": 60.0, "K": 50.0, "ph_range": (6.0, 7.0)},
    "coconut": {"N": 25.0, "P": 20.0, "K": 35.0, "ph_range": (5.5, 7.0)},
    "cotton": {"N": 120.0, "P": 45.0, "K": 25.0, "ph_range": (6.0, 7.5)},
    "jute": {"N": 80.0, "P": 45.0, "K": 40.0, "ph_range": (6.0, 7.2)},
    "coffee": {"N": 100.0, "P": 30.0, "K": 35.0, "ph_range": (5.5, 6.8)},
}


def _classify_nutrient_status(gap: float) -> str:
    """Classify nutrient gap (target - current) as Deficient, Optimal, or Surplus."""
    if gap > 10.0:
        return "Deficient"
    if gap < -10.0:
        return "Surplus"
    return "Optimal"


def _build_ph_advice(current_ph: float, ph_range: tuple[float, float]) -> dict[str, Any]:
    """Generate pH status and soil amendment recommendation."""
    min_ph, max_ph = ph_range
    if current_ph < min_ph:
        return {
            "status": "Acidic",
            "current_ph": round(float(current_ph), 2),
            "ideal_range": [min_ph, max_ph],
            "amendment": "Agricultural Lime (CaCO3)",
            "advice": (
                f"Soil pH ({current_ph:.2f}) is below the ideal {min_ph:.1f}-{max_ph:.1f} range. "
                "Apply Agricultural Lime (CaCO3) at 250-500 kg/ha 2-3 weeks before sowing to "
                "neutralize acidity and improve phosphorus availability."
            ),
        }
    if current_ph > max_ph:
        return {
            "status": "Alkaline",
            "current_ph": round(float(current_ph), 2),
            "ideal_range": [min_ph, max_ph],
            "amendment": "Gypsum / Organic Compost",
            "advice": (
                f"Soil pH ({current_ph:.2f}) is above the ideal {min_ph:.1f}-{max_ph:.1f} range. "
                "Apply Gypsum (CaSO4) and well-decomposed Organic Compost to lower pH and "
                "prevent micronutrient lockup."
            ),
        }
    return {
        "status": "Optimal",
        "current_ph": round(float(current_ph), 2),
        "ideal_range": [min_ph, max_ph],
        "amendment": "None required",
        "advice": (
            f"Soil pH ({current_ph:.2f}) is within the ideal {min_ph:.1f}-{max_ph:.1f} range; "
            "no pH amendment is required."
        ),
    }


def calculate_fertilizer_plan(
    crop: str,
    current_n: float,
    current_p: float,
    current_k: float,
    current_ph: float,
) -> dict[str, Any]:
    """Calculate NPK gaps, Indian fertilizer dosages (kg/ha), pH advice, and split timing."""
    crop_key = crop.strip().lower()
    if crop_key not in IDEAL_CROP_NPK:
        supported = ", ".join(sorted(IDEAL_CROP_NPK.keys()))
        raise ValueError(f"Unsupported crop '{crop}'. Supported crops: {supported}")

    spec = IDEAL_CROP_NPK[crop_key]
    target_n = float(spec["N"])
    target_p = float(spec["P"])
    target_k = float(spec["K"])

    n_gap = round(target_n - float(current_n), 2)
    p_gap = round(target_p - float(current_p), 2)
    k_gap = round(target_k - float(current_k), 2)

    p_deficit = max(0.0, p_gap)
    dap_kg = round(p_deficit / 0.46, 2)
    n_supplied_by_dap = dap_kg * 0.18

    rem_n_deficit = max(0.0, max(0.0, n_gap) - n_supplied_by_dap)
    urea_kg = round(rem_n_deficit / 0.46, 2)

    k_deficit = max(0.0, k_gap)
    mop_kg = round(k_deficit / 0.60, 2)

    ph_advice = _build_ph_advice(float(current_ph), spec["ph_range"])

    split_schedule = [
        {
            "stage": "Basal Dose (At Sowing / Transplanting)",
            "urea_kg_ha": round(urea_kg / 3.0, 2),
            "dap_kg_ha": dap_kg,
            "mop_kg_ha": mop_kg,
        },
        {
            "stage": "1st Top-Dressing (25-30 Days After Sowing)",
            "urea_kg_ha": round(urea_kg / 3.0, 2),
            "dap_kg_ha": 0.0,
            "mop_kg_ha": 0.0,
        },
        {
            "stage": "2nd Top-Dressing (50-60 Days / Panicle Initiation)",
            "urea_kg_ha": round(urea_kg - 2.0 * round(urea_kg / 3.0, 2), 2),
            "dap_kg_ha": 0.0,
            "mop_kg_ha": 0.0,
        },
    ]

    return {
        "crop": crop_key,
        "nutrient_analysis": {
            "N": {
                "current": float(current_n),
                "target": target_n,
                "gap": n_gap,
                "status": _classify_nutrient_status(n_gap),
            },
            "P": {
                "current": float(current_p),
                "target": target_p,
                "gap": p_gap,
                "status": _classify_nutrient_status(p_gap),
            },
            "K": {
                "current": float(current_k),
                "target": target_k,
                "gap": k_gap,
                "status": _classify_nutrient_status(k_gap),
            },
        },
        "dosages_kg_per_ha": {
            "DAP": dap_kg,
            "Urea": urea_kg,
            "MOP": mop_kg,
            "nitrogen_credited_from_dap": round(n_supplied_by_dap, 2),
        },
        "ph_advice": ph_advice,
        "split_application_advice": split_schedule,
    }
