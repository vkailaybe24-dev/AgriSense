"""Downloadable Agronomy & ML Diagnostic Dossier generator (Markdown + printable HTML)."""

from __future__ import annotations

import html
from datetime import datetime
from typing import Any


def _fmt_inr(value: float) -> str:
    return f"₹{value:,.2f}"


def _format_location_header(context: dict[str, Any], weather: dict[str, Any]) -> str:
    location = str(context.get("location", "Custom Field Coordinates"))
    lat = context.get("lat")
    lon = context.get("lon")
    elevation = context.get("elevation", weather.get("elevation"))
    coords_parts = []
    if lat is not None and lon is not None:
        coords_parts.append(f"{float(lat):.4f}, {float(lon):.4f}")
    if elevation is not None:
        coords_parts.append(f"Elev: {float(elevation):.0f} m")
    if coords_parts:
        return f"{location} ({' | '.join(coords_parts)})"
    return location


def generate_markdown_report(context: dict[str, Any]) -> str:
    """Render a structured Markdown field agronomy & ML diagnostic dossier."""
    generated_at = context.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M")
    weather = context.get("weather") or {}
    location_line = _format_location_header(context, weather)
    soil = context.get("soil_inputs") or {}
    prediction = context.get("prediction") or {}
    economics = context.get("economics") or {}
    fert_plan = economics.get("fertilizer_plan") or context.get("fertilizer_plan") or {}
    disease_scan = context.get("disease_scan")

    temp = weather.get("temperature", soil.get("temperature", 0.0))
    humidity = weather.get("humidity", soil.get("humidity", 0.0))
    precip = weather.get("precipitation", 0.0)
    wind = weather.get("wind_speed")
    weekly_rain = weather.get("weekly_rain_sum")
    weather_source = str(weather.get("source", "manual")).upper()

    extra_weather = ""
    if wind is not None:
        extra_weather += f" | Wind: {float(wind):.1f} km/h"
    if weekly_rain is not None:
        extra_weather += f" | 7-Day Forecast Rain: {float(weekly_rain):.1f} mm"

    shi = economics.get("soil_health_index", {})
    shi_score = shi.get("score", "N/A")
    shi_grade = shi.get("grade", "N/A")

    lines = [
        "# AgriSense AI — Field Agronomy & ML Diagnostic Dossier",
        f"**Generated:** {generated_at}  ",
        f"**Location:** {location_line}  ",
        f"**Telemetry Source:** {weather_source} (Temp: {float(temp):.1f} °C | Humidity: {float(humidity):.0f}% | Precip: {float(precip):.1f} mm{extra_weather})",
        "",
        "---",
        "## 1. Soil Profile & Composite Soil Health Index",
        f"- **Soil Health Index (SHI):** **{shi_score} / 100** ({shi_grade})",
        f"- **Nitrogen (N):** {soil.get('N', 0):.1f} kg/ha | **Phosphorus (P):** {soil.get('P', 0):.1f} kg/ha | **Potassium (K):** {soil.get('K', 0):.1f} kg/ha",
        f"- **Soil pH:** {soil.get('ph', 0):.2f} | **Rainfall:** {soil.get('rainfall', 0):.1f} mm",
        "",
        "## 2. Crop Recommendation, SHAP Drivers & 2-Season Rotation",
        f"- **Active ML Model:** {prediction.get('model_name', 'RandomForest')}",
        f"- **XAI Summary:** {prediction.get('summary', 'N/A')}",
        "",
        "| Rank | Recommended Crop | Confidence |",
        "| :---: | :--- | :---: |",
    ]
    for rank, item in enumerate(prediction.get("top_crops", []), start=1):
        lines.append(f"| #{rank} | {str(item['crop']).title()} | {item['confidence']:.2f}% |")

    lines.extend(["", "**Top SHAP Feature Drivers:**"])
    for contrib in prediction.get("shap_contributions", [])[:5]:
        lines.append(
            f"- `{contrib['feature']}` = `{contrib['value']:.2f}` -> SHAP impact `{contrib['shap_value']:+.4f}`"
        )

    rotation = economics.get("rotation", {})
    if rotation:
        lines.extend(
            [
                "",
                f"**2-Season Crop Rotation Plan:** {rotation.get('two_season_plan', '')}  ",
                f"*Agronomic Rationale:* {rotation.get('rationale', '')}",
            ]
        )

    planned_crop = str(economics.get("crop") or prediction.get("predicted_crop") or "N/A").title()
    lines.extend(["", f"## 3. Fertilizer Prescription & 2026–27 MSP Economics ({planned_crop})"])
    bags = economics.get("bags", {})
    if bags:
        lines.extend(
            [
                "| Input | Dosage (kg/ha) | Bag Equivalent | Estimated Cost (INR/ha) |",
                "| :--- | :---: | :---: | :---: |",
            ]
        )
        for name, b in bags.items():
            lines.append(
                f"| {name} ({int(b['bag_size_kg'])} kg bag) | {b['kg_ha']:.2f} | {b['bags']:.2f} bags | {_fmt_inr(b['cost_inr'])} |"
            )

    ph_advice = fert_plan.get("ph_advice", {})
    if ph_advice:
        lines.extend(
            [
                "",
                f"- **Soil pH Amendment ({ph_advice.get('status', 'N/A')}):** {ph_advice.get('amendment', 'None')} — {ph_advice.get('advice', '')}",
            ]
        )

    if economics:
        lines.extend(
            [
                "",
                f"**Economic Projection ({economics.get('price_basis', 'MSP 2026-27')} @ {_fmt_inr(economics.get('price_inr_per_qtl', 0))}/qtl × {economics.get('avg_yield_qtl_per_ha', 0):.1f} qtl/ha):**",
                f"- **Gross Revenue:** {_fmt_inr(economics.get('gross_revenue_inr', 0))} / ha",
                f"- **Fertilizer Cost:** {_fmt_inr(economics.get('fertilizer_cost_inr', 0))} / ha | **Base Cultivation Cost:** {_fmt_inr(economics.get('base_cultivation_cost_inr', 0))} / ha",
                f"- **Total Input Cost:** {_fmt_inr(economics.get('total_cost_inr', 0))} / ha",
                f"- **Projected Net Profit:** **{_fmt_inr(economics.get('net_profit_inr', 0))} / ha** (**ROI: {economics.get('roi_percent', 0):.1f}%**)",
            ]
        )

    lines.extend(["", "## 4. Leaf Disease & Pest Scan Summary"])
    if disease_scan:
        lines.extend(
            [
                f"- **Leaves Detected (YOLOv8):** {disease_scan.get('leaf_count', 0)} (Analyzed regions: {len(disease_scan.get('leaf_results', []))})",
                f"- **Primary / Worst-Case Finding:** **{disease_scan.get('crop', '')} — {disease_scan.get('condition', '')}** ({disease_scan.get('confidence', 0):.2f}% confidence)",
                f"- **Organic Remedy:** {disease_scan.get('organic_remedy', '')}",
                f"- **Chemical Treatment:** {disease_scan.get('chemical_treatment', '')}",
                f"- **Preventive Measures:** {disease_scan.get('preventive_measures', '')}",
                f"- **Nutrient Warning:** {disease_scan.get('nutrient_warning', '')}",
            ]
        )
    else:
        lines.append("- No leaf image was scanned during this session.")

    return "\n".join(lines) + "\n"


def generate_html_report(context: dict[str, Any]) -> str:
    """Render a self-contained styled HTML dossier suitable for browser viewing or PDF printing."""
    e = lambda v: html.escape(str(v))
    generated_at = context.get("generated_at") or datetime.now().strftime("%Y-%m-%d %H:%M")
    weather = context.get("weather") or {}
    location_line = _format_location_header(context, weather)
    soil = context.get("soil_inputs") or {}
    prediction = context.get("prediction") or {}
    economics = context.get("economics") or {}
    fert_plan = economics.get("fertilizer_plan") or context.get("fertilizer_plan") or {}
    disease_scan = context.get("disease_scan")

    temp = float(weather.get("temperature", soil.get("temperature", 0.0)))
    humidity = float(weather.get("humidity", soil.get("humidity", 0.0)))
    precip = float(weather.get("precipitation", 0.0))
    wind = weather.get("wind_speed")
    weekly_rain = weather.get("weekly_rain_sum")
    weather_source = str(weather.get("source", "manual")).upper()
    extra_html = ""
    if wind is not None:
        extra_html += f", Wind {float(wind):.1f} km/h"
    if weekly_rain is not None:
        extra_html += f", 7-Day Rain {float(weekly_rain):.1f} mm"

    shi = economics.get("soil_health_index", {})
    bags = economics.get("bags", {})
    rotation = economics.get("rotation", {})
    ph_advice = fert_plan.get("ph_advice", {})

    crop_rows = "".join(
        f"<tr><td>#{rank}</td><td><strong>{e(str(item['crop']).title())}</strong></td><td>{item['confidence']:.2f}%</td></tr>"
        for rank, item in enumerate(prediction.get("top_crops", []), start=1)
    )
    shap_rows = "".join(
        f"<tr><td>{e(c['feature'])}</td><td>{c['value']:.2f}</td><td>{c['shap_value']:+.4f}</td></tr>"
        for c in prediction.get("shap_contributions", [])[:5]
    )
    bag_rows = "".join(
        f"<tr><td>{e(name)} ({int(b['bag_size_kg'])} kg)</td><td>{b['kg_ha']:.2f} kg/ha</td>"
        f"<td>{b['bags']:.2f} bags</td><td>{e(_fmt_inr(b['cost_inr']))}</td></tr>"
        for name, b in bags.items()
    )

    if disease_scan:
        disease_html = f"""
        <p><strong>Leaves Detected (YOLOv8):</strong> {disease_scan.get('leaf_count', 0)} &nbsp;|&nbsp;
           <strong>Primary Finding:</strong> {e(disease_scan.get('crop', ''))} — {e(disease_scan.get('condition', ''))}
           ({disease_scan.get('confidence', 0):.2f}%)</p>
        <ul>
          <li><strong>Organic Remedy:</strong> {e(disease_scan.get('organic_remedy', ''))}</li>
          <li><strong>Chemical Treatment:</strong> {e(disease_scan.get('chemical_treatment', ''))}</li>
          <li><strong>Preventive Measures:</strong> {e(disease_scan.get('preventive_measures', ''))}</li>
          <li><strong>Nutrient Warning:</strong> {e(disease_scan.get('nutrient_warning', ''))}</li>
        </ul>
        """
    else:
        disease_html = "<p>No leaf image was scanned during this session.</p>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>AgriSense AI — Field Agronomy Dossier</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif; background: #0A110E; color: #ECFDF5; margin: 0; padding: 32px; line-height: 1.55; }}
  .container {{ max-width: 920px; margin: 0 auto; background: #111D18; border: 1px solid rgba(16,185,129,0.3); border-radius: 16px; padding: 32px; }}
  .hero {{ background: linear-gradient(135deg, #064E3B, #065F46); padding: 24px; border-radius: 12px; margin-bottom: 24px; }}
  .hero h1 {{ margin: 0 0 6px 0; font-size: 24px; }}
  .meta {{ font-size: 13px; color: #A7F3D0; }}
  .kpis {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 24px; }}
  .kpi {{ background: rgba(16,185,129,0.08); border: 1px solid rgba(16,185,129,0.25); border-radius: 10px; padding: 12px; }}
  .kpi .lbl {{ font-size: 11px; text-transform: uppercase; color: #6EE7B7; letter-spacing: 0.05em; }}
  .kpi .val {{ font-size: 18px; font-weight: 700; margin-top: 4px; }}
  h2 {{ color: #34D399; border-bottom: 1px solid rgba(16,185,129,0.2); padding-bottom: 6px; margin-top: 26px; font-size: 17px; }}
  table {{ width: 100%; border-collapse: collapse; margin: 12px 0; font-size: 14px; }}
  th, td {{ text-align: left; padding: 9px 10px; border-bottom: 1px solid rgba(255,255,255,0.08); }}
  th {{ color: #6EE7B7; font-weight: 600; }}
  .callout {{ background: rgba(16,185,129,0.1); border-left: 4px solid #10B981; padding: 12px 14px; border-radius: 8px; margin: 12px 0; }}
  @media print {{
    body {{ background: #ffffff; color: #111827; padding: 0; }}
    .container {{ background: #ffffff; border: none; padding: 0; }}
    .hero {{ background: #ecfdf5; color: #064e3b; border: 1px solid #10b981; }}
    .meta, .kpi .lbl, h2, th {{ color: #065f46; }}
    .kpi {{ border: 1px solid #d1fae5; background: #f0fdf4; }}
    th, td {{ border-bottom: 1px solid #e5e7eb; }}
  }}
</style>
</head>
<body>
<div class="container">
  <div class="hero">
    <h1>AgriSense AI — Field Agronomy &amp; ML Diagnostic Dossier</h1>
    <div class="meta">Generated: {e(generated_at)} &nbsp;|&nbsp; Location: {e(location_line)} &nbsp;|&nbsp; Weather ({e(weather_source)}): {temp:.1f}°C, {humidity:.0f}% RH, {precip:.1f} mm{e(extra_html)}</div>
  </div>
  <div class="kpis">
    <div class="kpi"><div class="lbl">Planned Crop</div><div class="val">{e(str(economics.get('crop') or prediction.get('predicted_crop') or 'N/A').title())}</div></div>
    <div class="kpi"><div class="lbl">Soil Health Index</div><div class="val">{e(shi.get('score', 'N/A'))} / 100 ({e(shi.get('grade', ''))})</div></div>
    <div class="kpi"><div class="lbl">Net Profit / ha</div><div class="val">{e(_fmt_inr(economics.get('net_profit_inr', 0)))}</div></div>
    <div class="kpi"><div class="lbl">Projected ROI</div><div class="val">{economics.get('roi_percent', 0):.1f}%</div></div>
  </div>
  <h2>1. Soil Profile &amp; XAI Crop Recommendation</h2>
  <p><strong>Soil Inputs:</strong> N={soil.get('N', 0):.1f}, P={soil.get('P', 0):.1f}, K={soil.get('K', 0):.1f} kg/ha &nbsp;|&nbsp; pH={soil.get('ph', 0):.2f} &nbsp;|&nbsp; Rainfall={soil.get('rainfall', 0):.1f} mm</p>
  <div class="callout">{e(prediction.get('summary', ''))}</div>
  <table><thead><tr><th>Rank</th><th>Crop</th><th>Confidence</th></tr></thead><tbody>{crop_rows}</tbody></table>
  <table><thead><tr><th>Feature</th><th>Input Value</th><th>SHAP Impact</th></tr></thead><tbody>{shap_rows}</tbody></table>
  <h2>2. Fertilizer Prescription &amp; 2026–27 MSP Economics ({e(str(economics.get('crop') or prediction.get('predicted_crop') or 'N/A').title())})</h2>
  <table><thead><tr><th>Fertilizer</th><th>Dosage</th><th>Bag Count</th><th>Cost</th></tr></thead><tbody>{bag_rows}</tbody></table>
  <p><strong>pH Advice ({e(ph_advice.get('status', 'N/A'))}):</strong> {e(ph_advice.get('amendment', ''))} — {e(ph_advice.get('advice', ''))}</p>
  <p><strong>Revenue &amp; Cost Breakdown ({e(economics.get('price_basis', ''))}):</strong> Gross Revenue {e(_fmt_inr(economics.get('gross_revenue_inr', 0)))} − Total Cost {e(_fmt_inr(economics.get('total_cost_inr', 0)))} = <strong>Net Profit {e(_fmt_inr(economics.get('net_profit_inr', 0)))} / ha</strong></p>
  <p><strong>2-Season Rotation Plan:</strong> {e(rotation.get('two_season_plan', ''))} — {e(rotation.get('rationale', ''))}</p>
  <h2>3. Leaf Disease &amp; Pest Scan Summary</h2>
  {disease_html}
</div>
</body>
</html>
"""


def generate_agronomy_dossier(context: dict[str, Any]) -> dict[str, str]:
    """Generate both Markdown and printable HTML versions of the agronomy dossier."""
    return {
        "markdown": generate_markdown_report(context),
        "html": generate_html_report(context),
    }
