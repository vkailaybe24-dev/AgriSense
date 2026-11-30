"""Two-stage YOLOv8 multi-leaf localization + MobileNetV2 plant leaf disease scanner."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from PIL import Image
from transformers import (
    AutoImageProcessor,
    AutoModelForImageClassification,
    MobileNetV2ImageProcessor,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FINETUNED_MODEL_DIR = PROJECT_ROOT / "models" / "finetuned_disease_model"
FALLBACK_MODEL_ID = "linkanjarad/mobilenet_v2_1.0_224-plant-disease-identification"
YOLO_WEIGHTS_PATH = PROJECT_ROOT / "models" / "leaf_yolo" / "best.pt"
YOLO_CONFIG_DIR = PROJECT_ROOT / "models" / ".ultralytics"

os.environ.setdefault("YOLO_CONFIG_DIR", str(YOLO_CONFIG_DIR))

_MODEL_CACHE: dict[str, Any] = {}

CROP_ALIASES: dict[str, set[str]] = {
    "corn": {"corn", "maize", "corn (maize)"},
    "maize": {"corn", "maize", "corn (maize)"},
    "corn (maize)": {"corn", "maize", "corn (maize)"},
    "grape": {"grape", "grapes"},
    "grapes": {"grape", "grapes"},
    "bell pepper": {"bell pepper", "pepper, bell", "pepper,bell", "pepper"},
    "pepper, bell": {"bell pepper", "pepper, bell", "pepper,bell", "pepper"},
}


def _get_detector() -> dict[str, Any]:
    """Load the fine-tuned (or fallback) MobileNetV2 classifier and YOLOv8 leaf detector once."""
    if not _MODEL_CACHE:
        use_finetuned = (FINETUNED_MODEL_DIR / "config.json").exists()
        model_ref = str(FINETUNED_MODEL_DIR) if use_finetuned else FALLBACK_MODEL_ID

        try:
            processor = AutoImageProcessor.from_pretrained(model_ref)
        except ValueError:
            processor = MobileNetV2ImageProcessor.from_pretrained(model_ref)

        model = AutoModelForImageClassification.from_pretrained(model_ref)
        model.to(torch.device("cpu"))
        model.eval()

        yolo_model = None
        if YOLO_WEIGHTS_PATH.exists():
            YOLO_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
            from ultralytics import YOLO

            yolo_model = YOLO(str(YOLO_WEIGHTS_PATH))

        _MODEL_CACHE["processor"] = processor
        _MODEL_CACHE["model"] = model
        _MODEL_CACHE["yolo"] = yolo_model
        _MODEL_CACHE["model_source"] = "finetuned" if use_finetuned else "pretrained"
    return _MODEL_CACHE


def _normalize_crop_name(raw_crop: str) -> str:
    """Normalize dataset-specific crop strings into clean display names."""
    cleaned = raw_crop.replace("_", " ").strip()
    lowered = cleaned.lower()
    if lowered in {"pepper,bell", "pepper, bell"}:
        return "Bell Pepper"
    if lowered in {"corn", "corn (maize)"}:
        return "Corn (Maize)"
    return " ".join(part.capitalize() if part.islower() else part for part in cleaned.split())


def _parse_label(raw_label: str) -> tuple[str, str, bool]:
    """Parse 'Crop___Condition' or natural-language label into (crop, condition, is_healthy)."""
    cleaned = raw_label.strip()
    is_healthy = "healthy" in cleaned.lower()

    if "___" in cleaned:
        crop_part, cond_part = cleaned.split("___", 1)
        crop = _normalize_crop_name(crop_part)
        condition = cond_part.replace("_", " ").strip()
        # Clean repeated crop prefix in labels like "Tomato___Tomato_Yellow_Leaf_Curl_Virus".
        crop_first_word = crop.split()[0]
        if condition.lower().startswith(f"{crop_first_word.lower()} "):
            condition = condition[len(crop_first_word) :].strip()
        condition = " ".join(w.capitalize() if w.islower() else w for w in condition.split())
    elif " with " in cleaned.lower():
        parts = re.split(r"\s+with\s+", cleaned, maxsplit=1, flags=re.IGNORECASE)
        crop = _normalize_crop_name(parts[0])
        condition = parts[1].strip() if len(parts) > 1 else "Unknown Condition"
    elif is_healthy:
        crop_raw = re.sub(r"\bhealthy\b", "", cleaned, flags=re.IGNORECASE)
        crop_raw = re.sub(r"\bplant\b$", "", crop_raw.strip(), flags=re.IGNORECASE).strip(" -_") or "Plant"
        crop = _normalize_crop_name(crop_raw)
        condition = "Healthy"
    elif "cedar apple rust" in cleaned.lower():
        crop = "Apple"
        condition = "Cedar Apple Rust"
    else:
        tokens = cleaned.split(maxsplit=1)
        crop = _normalize_crop_name(tokens[0])
        condition = tokens[1].strip() if len(tokens) > 1 else cleaned

    return crop, condition, is_healthy


def _format_display_label(raw_label: str) -> str:
    """Format a raw class label into readable text."""
    crop, condition, is_healthy = _parse_label(raw_label)
    if is_healthy:
        return f"{crop} - Healthy"
    return f"{crop} - {condition}"


def get_supported_crops() -> list[str]:
    """Return ['Auto-Detect'] followed by sorted unique crop names supported by the classifier."""
    ctx = _get_detector()
    id2label = ctx["model"].config.id2label
    crops = {_parse_label(str(label))[0] for label in id2label.values()}
    return ["Auto-Detect"] + sorted(crops)


def _crop_matches_filter(parsed_crop: str, crop_filter: str) -> bool:
    """Case-insensitive crop matching with agricultural aliases (e.g. maize <-> Corn (Maize))."""
    a = parsed_crop.strip().lower()
    b = crop_filter.strip().lower()
    if a == b:
        return True
    aliases_a = CROP_ALIASES.get(a, {a})
    aliases_b = CROP_ALIASES.get(b, {b})
    return bool(aliases_a & aliases_b)


def _normalize_white_background(image: Image.Image) -> Image.Image:
    """Replace near-white studio backgrounds (R,G,B > 235) with neutral gray (128,128,128)."""
    arr = np.asarray(image.convert("RGB"), dtype=np.uint8).copy()
    white_mask = (arr[:, :, 0] > 235) & (arr[:, :, 1] > 235) & (arr[:, :, 2] > 235)
    if np.any(white_mask):
        arr[white_mask] = (128, 128, 128)
    return Image.fromarray(arr)


def detect_and_crop_leaves(
    image: Image.Image,
    conf: float = 0.25,
    iou: float = 0.45,
) -> tuple[list[dict[str, Any]], bool]:
    """Stage 1: Locate individual leaves via YOLOv8 and pad crops by 8%, or fallback to full image."""
    rgb_image = image.convert("RGB")
    width, height = rgb_image.size
    ctx = _get_detector()
    yolo = ctx.get("yolo")

    boxes_to_crop: list[tuple[int, int, int, int, float]] = []
    if yolo is not None:
        results = yolo.predict(source=rgb_image, conf=conf, iou=iou, verbose=False)
        if results and results[0].boxes is not None and len(results[0].boxes) > 0:
            xyxy = results[0].boxes.xyxy.cpu().numpy()
            confs = results[0].boxes.conf.cpu().numpy()
            for coords, box_conf in zip(xyxy, confs):
                x1, y1, x2, y2 = [float(v) for v in coords]
                bw, bh = x2 - x1, y2 - y1
                if bw < 16 or bh < 16:
                    continue
                pad_x = bw * 0.08
                pad_y = bh * 0.08
                px1 = max(0, int(round(x1 - pad_x)))
                py1 = max(0, int(round(y1 - pad_y)))
                px2 = min(width, int(round(x2 + pad_x)))
                py2 = min(height, int(round(y2 + pad_y)))
                if px2 - px1 >= 16 and py2 - py1 >= 16:
                    boxes_to_crop.append((px1, py1, px2, py2, float(box_conf)))

    if boxes_to_crop:
        boxes_to_crop.sort(key=lambda b: (b[0], b[1]))
        leaves = [
            {
                "leaf_id": idx,
                "bbox": [px1, py1, px2, py2],
                "det_confidence": round(box_conf * 100.0, 2),
                "crop_image": rgb_image.crop((px1, py1, px2, py2)),
            }
            for idx, (px1, py1, px2, py2, box_conf) in enumerate(boxes_to_crop, start=1)
        ]
        return leaves, False

    normalized = _normalize_white_background(rgb_image)
    return [
        {
            "leaf_id": 1,
            "bbox": [0, 0, width, height],
            "det_confidence": 100.0,
            "crop_image": normalized,
        }
    ], True


def _build_agronomy_advisory(crop: str, condition: str, is_healthy: bool) -> dict[str, str]:
    """Generate tailored treatment, prevention, and nutrient guidance by pathogen category."""
    cond_lower = condition.lower()

    if is_healthy:
        return {
            "organic_remedy": (
                f"{crop} foliage appears healthy. Apply preventive neem oil spray (3 ml/L) "
                "monthly and maintain compost-enriched soil biology."
            ),
            "chemical_treatment": "No curative pesticide or fungicide required at this time.",
            "preventive_measures": (
                "Maintain proper plant spacing, morning drip irrigation, and periodic scouting "
                "of lower leaf undersides."
            ),
            "nutrient_warning": (
                "Foliage looks healthy; maintain balanced NPK with foliar micronutrients "
                "(Zinc, Boron, Magnesium) during active vegetative and flowering stages."
            ),
        }

    if any(k in cond_lower for k in ("blight", "rust", "mildew", "scab", "rot", "spot", "mold", "scorch")):
        category = "bacterial" if "bacterial" in cond_lower else "fungal"
    elif any(k in cond_lower for k in ("bacterial", "greening", "huanglongbing")):
        category = "bacterial"
    elif any(k in cond_lower for k in ("virus", "mosaic", "curl")):
        category = "viral"
    elif any(k in cond_lower for k in ("mite", "aphid", "thrips", "borer", "pest")):
        category = "pest"
    else:
        category = "fungal"

    if category == "bacterial":
        return {
            "organic_remedy": (
                "Prune and destroy infected leaves away from the field; spray Pseudomonas "
                "fluorescens (5 g/L) or diluted copper soap."
            ),
            "chemical_treatment": (
                "Apply Copper Oxychloride (50% WP @ 2.5 g/L) or Streptocycline as per local "
                "agronomic label guidance."
            ),
            "preventive_measures": (
                "Avoid overhead sprinkler irrigation and field work while foliage is wet; "
                "sanitize pruning tools between plants."
            ),
            "nutrient_warning": (
                "Reduce excess Nitrogen/Urea immediately—succulent tissue from high N accelerates "
                "bacterial spot and blight spread; supplement with Potassium to strengthen cell walls."
            ),
        }

    if category == "viral":
        return {
            "organic_remedy": (
                "Rogue out severely infected plants early and spray Neem oil (3-5 ml/L) plus "
                "yellow sticky traps to suppress whitefly/aphid vectors."
            ),
            "chemical_treatment": (
                "Viral infections have no direct chemical cure; control insect vectors with "
                "recommended systemic insecticides (e.g., Imidacloprid) if thresholds are exceeded."
            ),
            "preventive_measures": (
                "Use certified virus-free seedlings, control weeds around field borders, and "
                "install insect-proof nursery nets."
            ),
            "nutrient_warning": (
                "Avoid heavy Urea top-dressing that attracts sap-sucking vectors; support crop "
                "resilience with Potassium and Silicon/Boron micronutrients."
            ),
        }

    if category == "pest":
        return {
            "organic_remedy": (
                "Spray Azadirachtin-based Neem oil (5 ml/L) or horticultural soap targeting "
                "leaf undersides during early morning or evening."
            ),
            "chemical_treatment": (
                "If infestation exceeds economic threshold, apply a crop-approved miticide or "
                "selective insecticide (e.g., Abamectin or Spiromesifen)."
            ),
            "preventive_measures": (
                "Avoid water stress, conserve natural predatory mites, and remove heavily "
                "webbed leaves."
            ),
            "nutrient_warning": (
                "Reduce excess Nitrogen/Urea applications, as overly lush foliage attracts mites "
                "and sap-sucking pests; keep Potassium balanced."
            ),
        }

    return {
        "organic_remedy": (
            "Remove infected lower leaves, spray Trichoderma viride (5 g/L) or Neem oil "
            "(3-5 ml/L) at 7-10 day intervals."
        ),
        "chemical_treatment": (
            "Apply Mancozeb (75% WP @ 2.5 g/L) or Azoxystrobin / Copper-based fungicide "
            "alternating modes of action."
        ),
        "preventive_measures": (
            "Improve canopy airflow, avoid evening overhead watering, and rotate non-host crops "
            "next season."
        ),
        "nutrient_warning": (
            "Reduce excess Nitrogen/Urea applications—over-fertilization promotes soft, "
            "moisture-retentive foliage susceptible to fungal blight, rust, and leaf spot."
        ),
    }


def _classify_leaf_tta(
    crop_image: Image.Image,
    crop_filter: str | None = None,
) -> dict[str, Any]:
    """Run 2-view Test-Time Augmentation (original + horizontal flip) on a single leaf image."""
    ctx = _get_detector()
    processor = ctx["processor"]
    model = ctx["model"]

    views = [crop_image, crop_image.transpose(Image.FLIP_LEFT_RIGHT)]
    inputs = processor(images=views, return_tensors="pt")
    inputs = {k: v.to(torch.device("cpu")) for k, v in inputs.items()}

    with torch.no_grad():
        logits = model(**inputs).logits.mean(dim=0)

    id2label = model.config.id2label
    if crop_filter and crop_filter.strip() and crop_filter.strip().lower() != "auto-detect":
        matching_indices = [
            int(idx)
            for idx, raw_lbl in id2label.items()
            if _crop_matches_filter(_parse_label(str(raw_lbl))[0], crop_filter)
        ]
        if matching_indices:
            mask = torch.full_like(logits, -1e9)
            mask[matching_indices] = logits[matching_indices]
            logits = mask

    probs = torch.softmax(logits, dim=-1)
    top_probs, top_indices = torch.topk(probs, k=min(3, probs.shape[0]))

    top_predictions = []
    raw_top1 = ""
    for rank, (prob, idx) in enumerate(zip(top_probs.tolist(), top_indices.tolist())):
        raw_label = str(id2label.get(idx, id2label.get(str(idx), f"Class_{idx}")))
        if rank == 0:
            raw_top1 = raw_label
        top_predictions.append(
            {
                "label": _format_display_label(raw_label),
                "raw_label": raw_label,
                "confidence": round(float(prob) * 100.0, 2),
            }
        )

    crop, condition, is_healthy = _parse_label(raw_top1)
    return {
        "crop": crop,
        "condition": condition,
        "is_healthy": is_healthy,
        "confidence": top_predictions[0]["confidence"],
        "top_predictions": top_predictions,
        "top1_class_idx": int(top_indices[0].item()),
    }


def _compute_crop_gradcam(crop_image: Image.Image, target_class_idx: int) -> Image.Image:
    """Compute a MobileNetV2 Grad-CAM attention heatmap overlay for a leaf crop."""
    ctx = _get_detector()
    processor = ctx["processor"]
    model = ctx["model"]

    rgb_crop = crop_image.convert("RGB")
    target_layer = (
        model.mobilenet_v2.conv_1x1
        if hasattr(model.mobilenet_v2, "conv_1x1")
        else model.mobilenet_v2.layer[-1]
    )
    captured: dict[str, torch.Tensor] = {}

    def _forward_hook(_module: Any, _inp: Any, output: torch.Tensor) -> None:
        output.retain_grad()
        captured["activations"] = output

    handle = target_layer.register_forward_hook(_forward_hook)
    try:
        inputs = processor(images=rgb_crop, return_tensors="pt")
        inputs = {k: v.to(torch.device("cpu")) for k, v in inputs.items()}
        inputs["pixel_values"].requires_grad_(True)

        with torch.enable_grad():
            model.zero_grad(set_to_none=True)
            logits = model(**inputs).logits
            score = logits[0, int(target_class_idx)]
            score.backward()

        acts = captured["activations"]
        grads = acts.grad
        if grads is None:
            return rgb_crop

        weights = grads.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((weights * acts).sum(dim=1)).squeeze(0).detach().cpu().numpy()
        cam_min, cam_max = float(cam.min()), float(cam.max())
        if cam_max > cam_min:
            cam = (cam - cam_min) / (cam_max - cam_min)
        else:
            cam = np.zeros_like(cam)

        w, h = rgb_crop.size
        cam_resized = cv2.resize(cam.astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
        heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
        heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)
        orig_rgb = np.asarray(rgb_crop, dtype=np.float32)
        blended = np.clip(0.55 * orig_rgb + 0.45 * heatmap_rgb.astype(np.float32), 0, 255).astype(np.uint8)
        return Image.fromarray(blended)
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)


def _render_gradcam_composite(
    rgb_image: Image.Image,
    detected_leaves: list[dict[str, Any]],
    leaf_results: list[dict[str, Any]],
    used_fallback: bool,
) -> Image.Image:
    """Composite per-leaf Grad-CAM overlays back onto the full image with crisp leaf labels."""
    if used_fallback:
        return _compute_crop_gradcam(detected_leaves[0]["crop_image"], leaf_results[0]["top1_class_idx"])

    canvas = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 220)))
    font_scale = max(0.48, min(0.85, min(h, w) / 650.0))

    for entry, leaf in zip(detected_leaves, leaf_results):
        x1, y1, x2, y2 = entry["bbox"]
        cam_crop = _compute_crop_gradcam(entry["crop_image"], leaf["top1_class_idx"])
        cam_resized = np.asarray(cam_crop.resize((x2 - x1, y2 - y1)), dtype=np.uint8)
        canvas[y1:y2, x1:x2] = cam_resized

        color = (16, 185, 129) if leaf["is_healthy"] else (239, 68, 68)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
        tag = f"Grad-CAM #{leaf['leaf_id']}: {leaf['condition']}"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ly1 = max(0, y1 - th - 10)
        ly2 = ly1 + th + 10
        cv2.rectangle(canvas, (x1, ly1), (min(w, x1 + tw + 10), ly2), color, -1)
        cv2.putText(
            canvas, tag, (x1 + 5, ly2 - 5), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 1, cv2.LINE_AA
        )

    return Image.fromarray(canvas)


def _annotate_image(
    rgb_image: Image.Image,
    leaf_results: list[dict[str, Any]],
    used_fallback: bool,
) -> Image.Image:
    """Draw YOLOv8 bounding boxes and per-leaf diagnostic labels on the preview image."""
    canvas = np.asarray(rgb_image.convert("RGB"), dtype=np.uint8).copy()
    h, w = canvas.shape[:2]
    thickness = max(2, int(round(min(h, w) / 220)))
    font_scale = max(0.48, min(0.85, min(h, w) / 650.0))

    if used_fallback:
        label = "Full Image Analysis (No distinct leaf bbox)"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        cv2.rectangle(canvas, (8, 8), (18 + tw, 18 + th + 6), (45, 55, 72), -1)
        cv2.putText(
            canvas,
            label,
            (13, 13 + th),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )
        return Image.fromarray(canvas)

    for leaf in leaf_results:
        x1, y1, x2, y2 = leaf["bbox"]
        color = (46, 125, 50) if leaf["is_healthy"] else (198, 40, 40)
        cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)

        tag = f"Leaf #{leaf['leaf_id']}: {leaf['crop']} ({leaf['confidence']:.0f}%)"
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 1)
        ly1 = max(0, y1 - th - 10)
        ly2 = ly1 + th + 10
        lx2 = min(w, x1 + tw + 10)
        cv2.rectangle(canvas, (x1, ly1), (lx2, ly2), color, -1)
        cv2.putText(
            canvas,
            tag,
            (x1 + 5, ly2 - 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (255, 255, 255),
            1,
            cv2.LINE_AA,
        )

    return Image.fromarray(canvas)


def predict_leaf_disease(
    image: Image.Image,
    crop_filter: str | None = None,
) -> dict[str, Any]:
    """Run Stage-1 YOLOv8 leaf detection and Stage-2 TTA classification across all leaves."""
    if not isinstance(image, Image.Image):
        raise TypeError("Expected a PIL.Image.Image instance.")

    ctx = _get_detector()
    rgb_image = image.convert("RGB")
    detected_leaves, used_fallback = detect_and_crop_leaves(rgb_image)

    leaf_results: list[dict[str, Any]] = []
    for entry in detected_leaves:
        cls_out = _classify_leaf_tta(entry["crop_image"], crop_filter=crop_filter)
        leaf_results.append(
            {
                "leaf_id": entry["leaf_id"],
                "bbox": entry["bbox"],
                "det_confidence": entry["det_confidence"],
                **cls_out,
            }
        )

    diseased = [leaf for leaf in leaf_results if not leaf["is_healthy"]]
    if diseased:
        primary = max(diseased, key=lambda item: item["confidence"])
    else:
        primary = max(leaf_results, key=lambda item: item["confidence"])

    annotated_image = _annotate_image(rgb_image, leaf_results, used_fallback=used_fallback)
    gradcam_image = _render_gradcam_composite(
        rgb_image, detected_leaves, leaf_results, used_fallback=used_fallback
    )
    advisory = _build_agronomy_advisory(primary["crop"], primary["condition"], primary["is_healthy"])

    return {
        "annotated_image": annotated_image,
        "gradcam_image": gradcam_image,
        "leaf_count": 0 if used_fallback else len(leaf_results),
        "used_fallback": used_fallback,
        "model_source": ctx["model_source"],
        "leaf_results": leaf_results,
        "crop": primary["crop"],
        "condition": primary["condition"],
        "is_healthy": primary["is_healthy"],
        "confidence": primary["confidence"],
        "top_predictions": primary["top_predictions"],
        **advisory,
    }
