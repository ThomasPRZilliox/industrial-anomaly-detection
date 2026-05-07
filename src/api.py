"""
api.py — FastAPI inference server for PatchCore anomaly detection.

Endpoints:
    GET  /health          — Service status and loaded categories
    GET  /categories      — List available categories
    POST /predict         — Run anomaly detection on an uploaded image

Usage:
    python src/api.py
    uvicorn src.api:app --host 0.0.0.0 --port 8000
"""

import base64
import io
import logging
import tempfile
from pathlib import Path

import numpy as np
import uvicorn
from anomalib.data import PredictDataset
from anomalib.engine import Engine
from anomalib.models import Patchcore
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
from pydantic import BaseModel

# ── Config ────────────────────────────────────────────────────────────────────

RESULTS_ROOT = Path("results")
LOG_LEVEL    = logging.INFO

logging.basicConfig(level=LOG_LEVEL, format="%(levelname)s | %(name)s | %(message)s")
log = logging.getLogger("api")

# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Industrial Anomaly Detection",
    description="PatchCore-based surface defect detection on MVTec categories.",
    version="0.1.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Checkpoint registry ───────────────────────────────────────────────────────
# { "leather": Path("results/leather/.../model.ckpt"), ... }
checkpoints: dict[str, Path] = {}


def find_latest_checkpoint(category: str) -> Path | None:
    """Return the latest model.ckpt for a category (highest version number)."""
    pattern = RESULTS_ROOT / category / "Patchcore" / "**" / "model.ckpt"
    ckpts = sorted(Path(".").glob(str(pattern)))
    return ckpts[-1] if ckpts else None


@app.on_event("startup")
async def discover_checkpoints() -> None:
    """Scan results/ and register the latest checkpoint per category."""
    if not RESULTS_ROOT.exists():
        log.warning("results/ directory not found — train a model first.")
        return

    for category_dir in sorted(RESULTS_ROOT.iterdir()):
        if not category_dir.is_dir():
            continue
        category = category_dir.name
        ckpt = find_latest_checkpoint(category)
        if ckpt is None:
            log.warning(f"No checkpoint found for '{category}', skipping.")
            continue
        checkpoints[category] = ckpt
        log.info(f"Registered '{category}' → {ckpt}")

    if checkpoints:
        log.info(f"Ready — {len(checkpoints)} categories: {list(checkpoints)}")
    else:
        log.warning("No checkpoints found. Run: python src/train.py --category leather")


# ── Schemas ───────────────────────────────────────────────────────────────────

class PredictResponse(BaseModel):
    category:      str
    anomaly_score: float
    is_anomaly:    bool
    heatmap_b64:   str   # base64-encoded PNG overlay


class HealthResponse(BaseModel):
    status:     str
    categories: list[str]


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_heatmap(original: Image.Image, anomaly_map: np.ndarray) -> str:
    """Blend a jet-colormap heatmap onto the original image. Returns base64 PNG."""
    import matplotlib.cm as cm

    amap = anomaly_map.squeeze().astype(np.float32)
    if amap.max() > amap.min():
        amap = (amap - amap.min()) / (amap.max() - amap.min())

    colormap   = cm.get_cmap("jet")
    heatmap_np = (colormap(amap)[:, :, :3] * 255).astype(np.uint8)
    heatmap    = Image.fromarray(heatmap_np).resize(original.size, Image.BILINEAR)

    blended = Image.blend(original.convert("RGB"), heatmap, alpha=0.5)
    buf     = io.BytesIO()
    blended.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("utf-8")


def run_inference(category: str, image_path: Path) -> dict:
    """
    Load the PatchCore checkpoint for the given category and run prediction
    on a single image using Engine.predict + PredictDataset.
    Returns a dict with anomaly_score, is_anomaly, and heatmap_b64.
    """
    ckpt = checkpoints[category]

    model   = Patchcore()
    engine  = Engine()
    dataset = PredictDataset(path=image_path)

    results = engine.predict(
        model=model,
        dataset=dataset,
        ckpt_path=ckpt,
        return_predictions=True,
    )

    if not results:
        raise ValueError("Engine.predict returned no results.")

    # results is a list of ImageBatch — take the first item
    batch = results[0]

    score      = float(batch.pred_score.squeeze().item())
    is_anomaly = bool(batch.pred_label.squeeze().item())

    heatmap_b64 = ""
    if batch.anomaly_map is not None:
        amap = batch.anomaly_map.squeeze().cpu().numpy()
        original = Image.open(image_path).convert("RGB")
        heatmap_b64 = build_heatmap(original, amap)

    return {
        "anomaly_score": round(score, 6),
        "is_anomaly":    is_anomaly,
        "heatmap_b64":   heatmap_b64,
    }


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health", response_model=HealthResponse, tags=["system"])
async def health() -> HealthResponse:
    return HealthResponse(
        status="ok" if checkpoints else "no models found",
        categories=list(checkpoints.keys()),
    )


@app.get("/categories", response_model=list[str], tags=["system"])
async def categories() -> list[str]:
    return list(checkpoints.keys())


@app.post("/predict", response_model=PredictResponse, tags=["inference"])
async def predict(
    category: str,
    file: UploadFile = File(..., description="Image file to inspect (JPEG or PNG)."),
) -> PredictResponse:

    # ── Validate category ──
    if category not in checkpoints:
        raise HTTPException(
            status_code=404,
            detail=f"Category '{category}' not available. Loaded: {list(checkpoints)}",
        )

    # ── Read & validate image ──
    contents = await file.read()
    try:
        Image.open(io.BytesIO(contents)).convert("RGB")  # validate
    except Exception:
        raise HTTPException(status_code=422, detail="Could not decode image file.")

    # ── Write to temp file (PredictDataset needs a path) ──
    suffix = Path(file.filename).suffix if file.filename else ".jpg"
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
        tmp.write(contents)
        tmp_path = Path(tmp.name)

    # ── Run inference ──
    try:
        result = run_inference(category, tmp_path)
    except Exception as e:
        log.error(f"Inference failed: {e}")
        raise HTTPException(status_code=500, detail=f"Inference error: {e}")
    finally:
        tmp_path.unlink(missing_ok=True)

    log.info(
        f"[{category}] score={result['anomaly_score']:.4f} "
        f"anomaly={result['is_anomaly']} file={file.filename}"
    )

    return PredictResponse(category=category, **result)


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    uvicorn.run("api:app", host="0.0.0.0", port=8000, reload=False)