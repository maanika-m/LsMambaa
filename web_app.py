"""
LsMamba Interactive Research Demo Studio
FastAPI service – LoveDA only, BoundaryVMambaUNet (Proposed).
"""
import os
import io
import time
import base64
import sys
from typing import Optional, Dict, Any

import cv2
import numpy as np
import torch
from PIL import Image
from fastapi import FastAPI, File, UploadFile, Query
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from tools.cfg import py2cfg
from train_supervision import Supervision_Train

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"[LSMamba Web App] Running on device: {device}")

MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

# =====================================================================
# LoveDA dataset spec - TARGET PALETTE (original demo colors)
# =====================================================================
# Display categories (merging Background + Agricultural as lime "fields")
# Raw GT: 0=nodata, 1=background, 2=building, 3=road, 4=water, 5=barren, 6=forest, 7=agricultural
# Model outputs: channels 0-6, but checkpoint may have different internal order

# TARGET DISPLAY CATEGORIES (6 semantic classes + no-data)
_DISPLAY_CATEGORIES = [
    # (name, RGB tuple) - original demo palette
    ('Agricultural / Field', (132, 204,  22)),  # lime - includes background+agricultural
    ('Building',             (239,  68,  68)),  # red
    ('Road',                 (250, 204,  21)),  # yellow
    ('Water',                (  6, 182, 212)),  # cyan
    ('Barren',               (168,  85, 247)),  # purple
    ('Forest',               ( 21, 128,  61)),  # dark green
]

_NODATA_COLOR = (255, 255, 255)  # white for raw value 0

def _rgb_to_hex(rgb):
    """Convert RGB tuple to hex string."""
    return f"#{rgb[0]:02x}{rgb[1]:02x}{rgb[2]:02x}"

# Lookup table (a): Raw GT value → Display color index
# Raw: 0=nodata, 1=background→lime, 2=building→red, 3=road→yellow, 4=water→cyan,
#      5=barren→purple, 6=forest→dark green, 7=agricultural→lime
_RAW_GT_TO_DISPLAY = {
    0: None,  # no-data (white, special handling)
    1: 0,     # background → lime (Agricultural/Field)
    2: 1,     # building → red (Building)
    3: 2,     # road → yellow (Road)
    4: 3,     # water → cyan (Water)
    5: 4,     # barren → purple (Barren)
    6: 5,     # forest → dark green (Forest)
    7: 0,     # agricultural → lime (Agricultural/Field)
}

# Lookup table (b): Model output ID → Display color index
# Based on confusion matrix: model channel 1 handles BOTH background and agricultural
# Model channel 0 appears unused (not dominant for any GT class)
# Model channel 1 = background + agricultural → lime (Agricultural/Field)
# Model channel 2 = building → red (Building)
# Model channel 3 = road → yellow (Road)
# Model channel 4 = water → cyan (Water)
# Model channel 5 = barren → purple (Barren)
# Model channel 6 = forest → dark green (Forest)
_MODEL_ID_TO_DISPLAY = {
    0: None,  # model[0] = unused/ignore (gray)
    1: 0,     # model[1] = background+agricultural → lime (Agricultural/Field)
    2: 1,     # model[2] = building → red (Building)
    3: 2,     # model[3] = road → yellow (Road)
    4: 3,     # model[4] = water → cyan (Water)
    5: 4,     # model[5] = barren → purple (Barren)
    6: 5,     # model[6] = forest → dark green (Forest)
}

# Extract display palette and hex colors
_DISPLAY_NAMES = [name for name, _ in _DISPLAY_CATEGORIES]
_DISPLAY_PALETTE = np.array([rgb for _, rgb in _DISPLAY_CATEGORIES], dtype=np.uint8)
_DISPLAY_HEX = {name: _rgb_to_hex(rgb) for name, rgb in _DISPLAY_CATEGORIES}

DATASET = {
    "id": "loveda",
    "name": "LoveDA Aerial (6 Classes)",
    "badge": "LoveDA 0.3m",
    "benchmark_label": "LoveDA Ground Truth",
    "ckpt_path": "model_weights/loveda/boundary_vmamba_unet-multiplicative-aux0.4-bnd0.3-epoch16/last.ckpt",
    "config_path": "config/loveda/boundary_vmamba_unet.py",
    "target_size": (1024, 1024),   # native training resolution
    "classes": _DISPLAY_NAMES,
    "class_hex": _DISPLAY_HEX,
    "palette": _DISPLAY_PALETTE,
    "nodata_color": _NODATA_COLOR,
    "metrics": {
        "model_name": "BoundaryVMambaUNet (Proposed)",
        "backbone": "VMamba-Tiny (SS2D)",
        "decoder": "Progressive Boundary-Gated Decoder",
        "best_epoch": 15,
        "completed_epochs": 16,
        "val_mIoU": "62.19%",
        "val_F1": "75.20%",
        "val_OA": "76.93%",
        "boundary_mIoU": "10.25%",
        "boundary_F1": "29.46%",
        "baseline_val_mIoU": "59.71%",
        "improvement": "+2.48% mIoU vs Plain VMamba",
        "resolution": "1024×1024 px (0.3m/px)",
    },
    "default_bnd_thresh": 0.08,
    "slider_min": 2,
    "slider_max": 25,
}

# =====================================================================
# Model loader
# =====================================================================
_MODEL = None

def get_model():
    global _MODEL
    if _MODEL is None:
        print(f"[LSMamba] Loading LoveDA checkpoint: {DATASET['ckpt_path']} ...")
        old_argv = sys.argv
        sys.argv = [sys.argv[0]]
        try:
            cfg = py2cfg(DATASET["config_path"])
        finally:
            sys.argv = old_argv
        _MODEL = Supervision_Train.load_from_checkpoint(DATASET["ckpt_path"], config=cfg)
        _MODEL = _MODEL.to(device)
        _MODEL.eval()
        print("[LSMamba] Model loaded.")
    return _MODEL

# =====================================================================
# Sample tile discovery
# =====================================================================
SAMPLES = []

# Add 8 Urban tiles (3514-3521)
urban_tiles = ["3514", "3515", "3516", "3517", "3518", "3519", "3520", "3521"]
for tile_id in urban_tiles:
    img_path = f"data/LoveDA/Val/Val/Urban/images_png/{tile_id}.png"
    mask_path = f"data/LoveDA/Val/Val/Urban/masks_png/{tile_id}.png"
    if os.path.exists(img_path):
        SAMPLES.append({
            "id":        tile_id,
            "label":     f"Urban #{tile_id}",
            "area":      "Urban",
            "img_path":  img_path,
            "mask_path": mask_path if os.path.exists(mask_path) else None,
        })

# Add 7 Rural tiles (2522-2528)
rural_tiles = ["2522", "2523", "2524", "2525", "2526", "2527", "2528"]
for tile_id in rural_tiles:
    img_path = f"data/LoveDA/Val/Val/Rural/images_png/{tile_id}.png"
    mask_path = f"data/LoveDA/Val/Val/Rural/masks_png/{tile_id}.png"
    if os.path.exists(img_path):
        SAMPLES.append({
            "id":        tile_id,
            "label":     f"Rural #{tile_id}",
            "area":      "Rural",
            "img_path":  img_path,
            "mask_path": mask_path if os.path.exists(mask_path) else None,
        })

print(f"[LSMamba] Loaded {len(SAMPLES)} sample tiles (Urban: {len([s for s in SAMPLES if s['area']=='Urban'])}, Rural: {len([s for s in SAMPLES if s['area']=='Rural'])})")

# =====================================================================
# Preload model at startup
# =====================================================================
print("[LSMamba] Preloading LoveDA model ...")
get_model()

# =====================================================================
# FastAPI app
# =====================================================================
app = FastAPI(title="LSMamba Research Demo Studio – LoveDA")
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# =====================================================================
# Helpers
# =====================================================================

def pil_to_base64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def colorize_mask_gt(mask_raw: np.ndarray) -> Image.Image:
    """
    Colorize raw GT mask using lookup table (a): raw value → display color.
    Raw: 0=nodata(white), 1=bg(lime), 2=building(red), 3=road(yellow),
         4=water(cyan), 5=barren(purple), 6=forest(dark green), 7=agricultural(lime)
    """
    h, w = mask_raw.shape
    colored = np.full((h, w, 3), 255, dtype=np.uint8)  # default white for no-data
    
    for raw_val, display_idx in _RAW_GT_TO_DISPLAY.items():
        if display_idx is not None:
            mask_pixels = (mask_raw == raw_val)
            colored[mask_pixels] = _DISPLAY_PALETTE[display_idx]
    
    return Image.fromarray(colored)


def colorize_mask_pred(mask_pred: np.ndarray) -> Image.Image:
    """
    Colorize model prediction using lookup table (b): model ID → display color.
    Model outputs 0-6, mapped to display categories via _MODEL_ID_TO_DISPLAY.
    """
    h, w = mask_pred.shape
    colored = np.full((h, w, 3), 128, dtype=np.uint8)  # gray for invalid/unused
    
    for model_id, display_idx in _MODEL_ID_TO_DISPLAY.items():
        if display_idx is not None:
            mask_pixels = (mask_pred == model_id)
            colored[mask_pixels] = _DISPLAY_PALETTE[display_idx]
    
    return Image.fromarray(colored)


def make_boundary_image(prob_map: np.ndarray, seg_pred: np.ndarray,
                        thresh: float = 0.08, style: str = "white") -> Image.Image:
    h, w   = prob_map.shape
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    color  = ([251, 191, 36] if style == "amber"
              else [56, 189, 248] if style == "cyan"
              else [255, 255, 255])

    # 1. Boundary head → Canny (guaranteed 1-px thin)
    prob_u8     = (prob_map * 255).clip(0, 255).astype(np.uint8)
    prob_smooth = cv2.GaussianBlur(prob_u8, (3, 3), 0)
    otsu_val, _ = cv2.threshold(prob_smooth, 0, 255,
                                cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    if otsu_val < 5:
        otsu_val = int(thresh * 255)
    canny_lo = max(3,  int(otsu_val * 0.3))
    canny_hi = max(10, int(otsu_val * 1.0))
    head_edges = cv2.Canny(prob_smooth, canny_lo, canny_hi)

    # 2. Semantic parcel edges (1-px, right + bottom only — no doubling)
    rd = np.zeros((h, w), dtype=bool)
    bd = np.zeros((h, w), dtype=bool)
    rd[:, :-1]  = seg_pred[:, :-1] != seg_pred[:, 1:]
    bd[:-1, :]  = seg_pred[:-1, :] != seg_pred[1:, :]
    parcel = (rd | bd).astype(np.uint8) * 255

    edges          = cv2.bitwise_or(parcel, head_edges).astype(bool)
    canvas[edges]  = color
    return Image.fromarray(canvas)


def run_inference(image: Image.Image, bnd_thresh: float = 0.08,
                  bnd_style: str = "white", gt_mask_path: Optional[str] = None):
    model       = get_model()
    target_size = DATASET["target_size"]   # 1024×1024

    img_resized = image.resize(target_size, Image.BILINEAR)
    img_np      = (np.array(img_resized, dtype=np.float32) / 255.0 - MEAN) / STD
    tensor      = torch.from_numpy(img_np).permute(2, 0, 1).unsqueeze(0).float().to(device)

    t0 = time.time()
    with torch.no_grad():
        res1, res2, res3, res4 = model.net.backbone(tensor)
        out        = model.net.decoder(res1, res2, res3, res4,
                                       h=target_size[1], w=target_size[0])
        seg_pred   = torch.argmax(out['seg_logits'], dim=1).squeeze(0).cpu().numpy()
        bnd_prob   = torch.sigmoid(out['final_boundary']).squeeze().cpu().numpy()
    latency_ms = round((time.time() - t0) * 1000, 1)

    # Colorize predicted mask using model ID → display lookup
    pred_mask_img = colorize_mask_pred(seg_pred)

    # Load and colorize GT mask if available
    gt_b64 = None
    gt_stats = None
    if gt_mask_path and os.path.exists(gt_mask_path):
        gt_raw = np.array(Image.open(gt_mask_path).resize(target_size, Image.NEAREST))
        gt_color_img = colorize_mask_gt(gt_raw)
        gt_b64 = pil_to_base64(gt_color_img)
        
        # Compute GT stats using raw → display mapping
        total_px = gt_raw.size
        gt_display_counts = np.zeros(len(_DISPLAY_NAMES), dtype=np.int64)
        gt_nodata_count = 0
        
        for raw_val, display_idx in _RAW_GT_TO_DISPLAY.items():
            count = np.sum(gt_raw == raw_val)
            if display_idx is not None:
                gt_display_counts[display_idx] += count
            else:
                gt_nodata_count = count
        
        gt_stats = {
            "display_pcts": [round(count / total_px * 100, 2) for count in gt_display_counts],
            "nodata_pct": round(gt_nodata_count / total_px * 100, 2) if gt_nodata_count > 0 else 0.0,
        }

    # Compute predicted mask stats using model ID → display mapping
    total_px = seg_pred.size
    pred_display_counts = np.zeros(len(_DISPLAY_NAMES), dtype=np.int64)
    
    for model_id, display_idx in _MODEL_ID_TO_DISPLAY.items():
        if display_idx is not None:
            count = np.sum(seg_pred == model_id)
            pred_display_counts[display_idx] += count
    
    # Build class stats with both pred and GT percentages
    class_stats = []
    for i, name in enumerate(_DISPLAY_NAMES):
        pred_pct = round(pred_display_counts[i] / total_px * 100, 2)
        gt_pct = gt_stats["display_pcts"][i] if gt_stats else None
        
        class_stats.append({
            "name": name,
            "pred_pct": pred_pct,
            "gt_pct": gt_pct,
            "hex": DATASET["class_hex"][name],
        })
    
    # Add no-data if present in GT
    if gt_stats and gt_stats["nodata_pct"] > 0.1:
        class_stats.append({
            "name": "No-data",
            "pred_pct": 0.0,
            "gt_pct": gt_stats["nodata_pct"],
            "hex": _rgb_to_hex(_NODATA_COLOR),
        })

    bnd_img   = make_boundary_image(bnd_prob, seg_pred, thresh=bnd_thresh, style=bnd_style)
    orig_np   = np.array(img_resized)
    mask_np   = np.array(pred_mask_img)
    overlay   = Image.fromarray(cv2.addWeighted(orig_np, 0.45, mask_np, 0.55, 0))

    return {
        "dataset":          "loveda",
        "dataset_name":     DATASET["name"],
        "benchmark_label":  DATASET["benchmark_label"],
        "resolution":       f"{target_size[0]}×{target_size[1]} px",
        "latency_ms":       latency_ms,
        "orig_b64":         pil_to_base64(img_resized),
        "gt_b64":           gt_b64,
        "mask_b64":         pil_to_base64(pred_mask_img),
        "bnd_b64":          pil_to_base64(bnd_img),
        "overlay_b64":      pil_to_base64(overlay),
        "class_stats":      class_stats,
    }


# =====================================================================
# API endpoints
# =====================================================================

@app.get("/api/datasets")
def get_datasets():
    return [{
        "id":     "loveda",
        "name":   DATASET["name"],
        "badge":  DATASET["badge"],
        "active": True,
    }]


@app.get("/api/samples")
def get_samples():
    return [
        {"id": s["id"], "label": s["label"], "area": s["area"],
         "has_gt": s["mask_path"] is not None}
        for s in SAMPLES
    ]


@app.get("/api/predict_sample")
def predict_sample(
    tile_id:   str   = Query(...),
    bnd_thresh: float = Query(0.08),
    bnd_style: str   = Query("white"),
):
    match = next((s for s in SAMPLES if s["id"] == tile_id), None)
    if not match:
        return JSONResponse(status_code=404,
                            content={"error": f"Tile {tile_id} not found"})
    img  = Image.open(match["img_path"]).convert("RGB")
    data = run_inference(img, bnd_thresh=bnd_thresh, bnd_style=bnd_style,
                         gt_mask_path=match["mask_path"])
    data["tile_id"] = tile_id
    data["area"]    = match["area"]
    return data


@app.post("/api/predict_upload")
async def predict_upload(
    file:       UploadFile = File(...),
    mask_file:  UploadFile = File(None),
    bnd_thresh: float      = Query(0.08),
    bnd_style:  str        = Query("white"),
):
    """
    Upload image (required) and optional ground truth mask for inference.
    
    Args:
        file: RGB aerial image (required)
        mask_file: Ground truth mask (optional, raw LoveDA format: 0=nodata, 1-7=classes)
        bnd_thresh: Boundary detection threshold
        bnd_style: Boundary edge style (white/amber/cyan)
    
    Returns:
        Inference results with prediction, optional GT, boundaries, and stats
    """
    # Read and process image
    contents = await file.read()
    img = Image.open(io.BytesIO(contents)).convert("RGB")
    
    # Read and process optional mask
    gt_mask_path = None
    if mask_file is not None:
        # Save mask temporarily
        import tempfile
        with tempfile.NamedTemporaryFile(delete=False, suffix=".png") as tmp:
            mask_contents = await mask_file.read()
            tmp.write(mask_contents)
            gt_mask_path = tmp.name
    
    # Run inference
    data = run_inference(img, bnd_thresh=bnd_thresh, bnd_style=bnd_style,
                        gt_mask_path=gt_mask_path)
    
    # Clean up temp file
    if gt_mask_path and os.path.exists(gt_mask_path):
        os.unlink(gt_mask_path)
    
    data["filename"] = file.filename
    if mask_file:
        data["mask_filename"] = mask_file.filename
    
    return data


@app.get("/api/metrics")
def get_metrics():
    return {
        "dataset":          "loveda",
        "metrics":          DATASET["metrics"],
        "classes":          DATASET["classes"],
        "class_hex":        DATASET["class_hex"],
        "benchmark_label":  DATASET["benchmark_label"],
    }


@app.get("/", response_class=HTMLResponse)
def serve_index():
    html_file = "stitch_lsmamba_research_demo_studio/lsmamba_inference_demo/index_live.html"
    if os.path.exists(html_file):
        with open(html_file, "r") as f:
            return f.read()
    return "<h1>LSMamba – LoveDA Demo</h1><p>Frontend not found.</p>"


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("web_app:app", host="0.0.0.0", port=8000, reload=False)
