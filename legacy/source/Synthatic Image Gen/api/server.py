"""Synthetic Image Generator API.

Two generator modes:
  - CIFAR-10 class-conditioned VAE  (POST /api/generate)
  - Chest X-ray class-conditioned VAE + optional U-Net denoising
    (POST /api/xray/generate)

Health check at GET /api/health returns which modes are available based on
which checkpoints exist on disk.
"""

import base64
import io
import sys
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel

ROOT_DIR = Path(__file__).resolve().parents[1]
FRONTEND_DIST_DIR = ROOT_DIR / "frontend" / "dist"
sys.path.append(str(ROOT_DIR))

from config import (
    CIFAR_CLASS_NAMES,
    CVAE_CHECKPOINT_PATH,
    CVAE_EMBED_DIM,
    CVAE_LATENT_DIM,
    CVAE_NUM_CLASSES,
    XRAY_CLASS_NAMES,
    XRAY_CVAE_CHECKPOINT_PATH,
    XRAY_CVAE_EMBED_DIM,
    XRAY_CVAE_LATENT_DIM,
    XRAY_DENOISER_BASE_CHANNELS,
    XRAY_DENOISER_CHECKPOINT_PATH,
    XRAY_IMAGE_SIZE,
    XRAY_NUM_CLASSES,
)
from models import CVAE, CVAEXRay, UNetDenoiser


class GenerateRequest(BaseModel):
    class_name: str


class GenerateResponse(BaseModel):
    class_name: str
    image_data_url: str


class XRayRequest(BaseModel):
    class_name: str
    denoise: bool = False


class XRayResponse(BaseModel):
    class_name: str
    denoised: bool
    image_data_url: str


app = FastAPI(title="Synthetic Image Generator API")
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5173",
        "http://localhost:5173",
        "http://127.0.0.1:4173",
        "http://localhost:4173",
    ],
    allow_credentials=False,
    allow_methods=["GET", "POST"],
    allow_headers=["*"],
)

if FRONTEND_DIST_DIR.exists():
    app.mount("/assets", StaticFiles(directory=FRONTEND_DIST_DIR / "assets"), name="assets")

_cifar_model: CVAE | None = None
_xray_cvae: CVAEXRay | None = None
_xray_denoiser: UNetDenoiser | None = None
_device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def get_cifar_model() -> CVAE:
    global _cifar_model
    if _cifar_model is not None:
        return _cifar_model
    if not CVAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"CVAE checkpoint not found: {CVAE_CHECKPOINT_PATH}")

    checkpoint = torch.load(CVAE_CHECKPOINT_PATH, map_location=_device)
    _cifar_model = CVAE(
        latent_dim=checkpoint.get("latent_dim", CVAE_LATENT_DIM),
        num_classes=checkpoint.get("num_classes", CVAE_NUM_CLASSES),
        embed_dim=checkpoint.get("embed_dim", CVAE_EMBED_DIM),
    ).to(_device)
    _cifar_model.load_state_dict(checkpoint["model_state"])
    _cifar_model.eval()
    return _cifar_model


def get_xray_cvae() -> CVAEXRay:
    global _xray_cvae
    if _xray_cvae is not None:
        return _xray_cvae
    if not XRAY_CVAE_CHECKPOINT_PATH.exists():
        raise FileNotFoundError(f"X-ray CVAE checkpoint not found: {XRAY_CVAE_CHECKPOINT_PATH}")

    checkpoint = torch.load(XRAY_CVAE_CHECKPOINT_PATH, map_location=_device)
    _xray_cvae = CVAEXRay(
        image_size=checkpoint.get("image_size", XRAY_IMAGE_SIZE),
        latent_dim=checkpoint.get("latent_dim", XRAY_CVAE_LATENT_DIM),
        num_classes=checkpoint.get("num_classes", XRAY_NUM_CLASSES),
        embed_dim=checkpoint.get("embed_dim", XRAY_CVAE_EMBED_DIM),
    ).to(_device)
    _xray_cvae.load_state_dict(checkpoint["model_state"])
    _xray_cvae.eval()
    return _xray_cvae


def get_xray_denoiser() -> UNetDenoiser | None:
    global _xray_denoiser
    if _xray_denoiser is not None:
        return _xray_denoiser
    if not XRAY_DENOISER_CHECKPOINT_PATH.exists():
        return None
    checkpoint = torch.load(XRAY_DENOISER_CHECKPOINT_PATH, map_location=_device)
    _xray_denoiser = UNetDenoiser(
        in_channels=1,
        base_channels=checkpoint.get("base_channels", XRAY_DENOISER_BASE_CHANNELS),
    ).to(_device)
    _xray_denoiser.load_state_dict(checkpoint["model_state"])
    _xray_denoiser.eval()
    return _xray_denoiser


def tensor_to_data_url_rgb(image: torch.Tensor) -> str:
    pixels = (image.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="RGB").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def tensor_to_data_url_gray(image: torch.Tensor) -> str:
    # image shape: [1, H, W]
    pixels = (image[0].clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
    buffer = io.BytesIO()
    Image.fromarray(pixels, mode="L").save(buffer, format="PNG")
    encoded = base64.b64encode(buffer.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


@app.get("/api/health")
def health_check():
    return {
        "status": "ready",
        "device": str(_device),
        "cifar": {
            "available": CVAE_CHECKPOINT_PATH.exists(),
            "classes": CIFAR_CLASS_NAMES,
        },
        "xray": {
            "cvae_available": XRAY_CVAE_CHECKPOINT_PATH.exists(),
            "denoiser_available": XRAY_DENOISER_CHECKPOINT_PATH.exists(),
            "classes": XRAY_CLASS_NAMES,
        },
    }


@app.post("/api/generate", response_model=GenerateResponse)
def generate_cifar(request: GenerateRequest):
    class_name = request.class_name.strip().lower()
    if class_name not in CIFAR_CLASS_NAMES:
        raise HTTPException(status_code=400, detail="Choose a valid CIFAR-10 class.")

    try:
        model = get_cifar_model()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    class_index = CIFAR_CLASS_NAMES.index(class_name)
    with torch.no_grad():
        latent = torch.randn(1, model.latent_dim, device=_device)
        labels = torch.tensor([class_index], dtype=torch.long, device=_device)
        image = model.decode(latent, labels)[0]

    return GenerateResponse(class_name=class_name, image_data_url=tensor_to_data_url_rgb(image))


@app.post("/api/xray/generate", response_model=XRayResponse)
def generate_xray(request: XRayRequest):
    class_name = request.class_name.strip().upper()
    if class_name not in XRAY_CLASS_NAMES:
        raise HTTPException(
            status_code=400,
            detail=f"Choose one of: {', '.join(XRAY_CLASS_NAMES)}.",
        )

    try:
        cvae = get_xray_cvae()
    except FileNotFoundError as error:
        raise HTTPException(status_code=503, detail=str(error)) from error

    denoiser = get_xray_denoiser() if request.denoise else None
    if request.denoise and denoiser is None:
        raise HTTPException(
            status_code=503,
            detail="Denoiser checkpoint missing. Run scripts/train_denoiser.py first.",
        )

    class_index = XRAY_CLASS_NAMES.index(class_name)
    with torch.no_grad():
        latent = torch.randn(1, cvae.latent_dim, device=_device)
        labels = torch.tensor([class_index], dtype=torch.long, device=_device)
        image = cvae.decode(latent, labels)
        if denoiser is not None:
            image = denoiser(image)
        image = image[0]  # [1, H, W]

    return XRayResponse(
        class_name=class_name,
        denoised=request.denoise and denoiser is not None,
        image_data_url=tensor_to_data_url_gray(image),
    )


@app.get("/")
def serve_demo():
    if not FRONTEND_DIST_DIR.exists():
        raise HTTPException(status_code=503, detail="Build the frontend with npm run frontend:build first.")
    return FileResponse(FRONTEND_DIST_DIR / "index.html")
