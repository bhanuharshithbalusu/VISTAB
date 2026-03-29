"""
MedStrip AI - AI Super-Resolution Enhancement Module
Uses EDSR (Enhanced Deep Super-Resolution) via the `super-image` library
to upscale and sharpen blister strip images before OCR processing.

The model runs on CPU (MPS/CUDA auto-detected if available) and scales
the image by 2x, making faded or blurry medicine text significantly clearer.
"""

import cv2
import numpy as np
from PIL import Image

_model = None          # cached model — loaded once on first call
_SCALE = 2             # 2x upscale (good balance of speed vs quality)


def _get_model():
    """Lazy-load and cache the EDSR super-resolution model."""
    global _model
    if _model is None:
        print("🤖 Loading EDSR super-resolution model (first run, please wait)...")
        from super_image import EdsrModel
        _model = EdsrModel.from_pretrained('eugenesiow/edsr-base', scale=_SCALE)
        _model.eval()
        print("✅ AI enhancement model loaded!")
    return _model


def enhance_image(img_bgr: np.ndarray, max_dimension: int = 800) -> np.ndarray:
    """
    Enhance a BGR OpenCV image using EDSR AI super-resolution.

    Steps:
      1. Resize DOWN if input is very large (keeps inference fast on CPU).
      2. Run EDSR 2x upscale.
      3. Resize back to a sensible max dimension so downstream pipeline
         doesn't get an enormous image.

    Parameters
    ----------
    img_bgr : np.ndarray  (H, W, 3) BGR image from OpenCV
    max_dimension : int   Max width/height of the returned image (default 800)

    Returns
    -------
    np.ndarray  Enhanced BGR image
    """
    from super_image import ImageLoader
    import torch

    model = _get_model()

    # --- Convert BGR → RGB PIL image ---
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    pil_img = Image.fromarray(img_rgb)

    # --- Optional: scale down very large images first for speed ---
    w, h = pil_img.size
    max_input = 600   # don't feed huge images through the SR network on CPU
    if max(w, h) > max_input:
        scale_down = max_input / max(w, h)
        pil_img = pil_img.resize(
            (int(w * scale_down), int(h * scale_down)), Image.LANCZOS
        )

    # --- Run EDSR super resolution ---
    inputs = ImageLoader.load_image(pil_img)                # [1, 3, H, W] tensor

    with torch.no_grad():
        preds = model(inputs)                               # [1, 3, H*2, W*2]

    # --- Convert output tensor → numpy BGR ---
    pred_np = preds.squeeze(0).clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    pred_np = (pred_np * 255).astype(np.uint8)
    pred_bgr = cv2.cvtColor(pred_np, cv2.COLOR_RGB2BGR)

    # --- Resize final output to a manageable size ---
    oh, ow = pred_bgr.shape[:2]
    if max(oh, ow) > max_dimension:
        scale_final = max_dimension / max(oh, ow)
        pred_bgr = cv2.resize(
            pred_bgr,
            (int(ow * scale_final), int(oh * scale_final)),
            interpolation=cv2.INTER_AREA,
        )

    return pred_bgr
