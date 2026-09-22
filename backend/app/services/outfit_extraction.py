"""Split a full-outfit photo into per-garment crops.

Self-hosted port of the cloud-only "add outfit from photo" feature: a
SegFormer-B2 human-parsing model (ATR fine-tune) segments the photo into
clothing regions, then each garment region becomes an isolated crop on a
white background — one wardrobe item per garment.

Validated in spikes/001-outfit-photo-extraction (2026-09-22):
- works well for lit, standing photos (mirror selfies included)
- weak for dark/low-light shots and seated poses (crop bleed) — documented
"""

from __future__ import annotations

import io
import logging
import threading

import numpy as np
from PIL import Image, ImageFilter, ImageOps
from scipy import ndimage

logger = logging.getLogger(__name__)

DEFAULT_MODEL_ID = "mattmdjaga/segformer_b2_clothes"

# ATR label ids
LABELS = {
    0: "Background", 1: "Hat", 2: "Hair", 3: "Sunglasses", 4: "Upper-clothes",
    5: "Skirt", 6: "Pants", 7: "Dress", 8: "Belt", 9: "Left-shoe",
    10: "Right-shoe", 11: "Face", 12: "Left-leg", 13: "Right-leg",
    14: "Left-arm", 15: "Right-arm", 16: "Bag", 17: "Scarf",
}

# label id -> garment group
SINGLE = {1: "hat", 4: "top", 5: "skirt", 6: "pants", 7: "dress", 8: "belt", 16: "bag", 17: "scarf"}
SHOES = (9, 10)

MIN_PIXEL_SHARE = 0.004  # ignore regions smaller than 0.4% of the image
CROP_PAD = 0.03  # pad the tight bbox by 3%
MAX_GARMENTS = 8
MAX_INPUT_DIM = 1280  # segmentation input cap (CPU-friendly)

_model = None
_processor = None
_model_lock = threading.Lock()


def _load_model(model_id: str):
    global _model, _processor
    with _model_lock:
        if _model is None:
            from transformers import AutoImageProcessor, AutoModelForSemanticSegmentation

            logger.info("Loading outfit extraction model %s", model_id)
            _processor = AutoImageProcessor.from_pretrained(model_id)
            _model = AutoModelForSemanticSegmentation.from_pretrained(model_id)
            _model.eval()
    return _model, _processor


def extract_garment_crops(image_bytes: bytes, model_id: str | None = None) -> list[dict]:
    """Segment a person photo into per-garment crops.

    Returns a list of {"name": str, "jpeg_bytes": bytes, "pixel_share": float}
    ordered largest region first, capped at MAX_GARMENTS.
    """
    import torch

    model, processor = _load_model(model_id or DEFAULT_MODEL_ID)

    # iPhone JPEGs store orientation in EXIF, not in the pixels. Without
    # transposing first, segmentation runs on a sideways buffer: crops come
    # out transposed and garments on the far side get dropped. The crops we
    # re-encode carry no EXIF, so nothing downstream can correct it later.
    img = Image.open(io.BytesIO(image_bytes))
    img = ImageOps.exif_transpose(img)
    img = img.convert("RGB")
    if max(img.size) > MAX_INPUT_DIM:
        img.thumbnail((MAX_INPUT_DIM, MAX_INPUT_DIM), Image.Resampling.LANCZOS)
    width, height = img.size

    inputs = processor(images=img, return_tensors="pt")
    with torch.no_grad():
        logits = model(**inputs).logits
    upsampled = torch.nn.functional.interpolate(
        logits, size=(height, width), mode="bilinear", align_corners=False
    )
    seg = upsampled.argmax(dim=1)[0].numpy()

    def merged_mask(ids: tuple[int, ...]) -> np.ndarray:
        mask = np.zeros(seg.shape, dtype=bool)
        for i in ids:
            mask |= seg == i
        return mask

    def cleaned_mask(mask: np.ndarray) -> np.ndarray:
        # Raw segmentation is noisy: stray specks, ragged edges, small gaps.
        # Close small gaps first, drop fragments that are tiny relative to the
        # garment's main body, then pad the edge so the cutout doesn't look
        # torn. (Real-world test: without this, jacket/top crops came out as
        # fragmented collages with pieces of background and headless chunks.)
        closed = ndimage.binary_closing(mask, structure=np.ones((9, 9)))
        labeled, count = ndimage.label(closed)
        if count > 1:
            sizes = np.bincount(labeled.ravel())
            keep_ids = np.nonzero(sizes[1:] >= sizes[1:].max() * 0.2)[0] + 1
            closed = np.isin(labeled, keep_ids)
        return ndimage.binary_dilation(closed, structure=np.ones((3, 3)), iterations=2)

    regions: dict[str, np.ndarray] = {}
    for label_id, name in SINGLE.items():
        m = cleaned_mask(merged_mask((label_id,)))
        if m.sum() / (width * height) >= MIN_PIXEL_SHARE:
            regions[name] = m
    shoes = cleaned_mask(merged_mask(SHOES))
    if shoes.sum() / (width * height) >= MIN_PIXEL_SHARE:
        regions["shoes"] = shoes

    ordered = sorted(regions.items(), key=lambda kv: -int(kv[1].sum()))[:MAX_GARMENTS]

    crops: list[dict] = []
    for name, mask in ordered:
        rows = np.any(mask, axis=1)
        cols = np.any(mask, axis=0)
        y1, y2 = (int(v) for v in np.where(rows)[0][[0, -1]])
        x1, x2 = (int(v) for v in np.where(cols)[0][[0, -1]])
        pad_x = int((x2 - x1) * CROP_PAD)
        pad_y = int((y2 - y1) * CROP_PAD)
        x1, y1 = max(0, x1 - pad_x), max(0, y1 - pad_y)
        x2, y2 = min(width - 1, x2 + pad_x), min(height - 1, y2 + pad_y)

        crop = img.crop((x1, y1, x2 + 1, y2 + 1))
        mask_crop = mask[y1 : y2 + 1, x1 : x2 + 1]
        alpha = Image.fromarray((mask_crop * 255).astype(np.uint8))
        # feather by a pixel so cutout edges don't look chipped
        alpha = alpha.filter(ImageFilter.GaussianBlur(0.8))
        flat = Image.new("RGB", crop.size, (255, 255, 255))
        flat.paste(crop, (0, 0), alpha)
        buffer = io.BytesIO()
        flat.save(buffer, format="JPEG", quality=92)

        crops.append(
            {
                "name": name,
                "jpeg_bytes": buffer.getvalue(),
                "pixel_share": round(float(mask.sum()) / (width * height), 4),
            }
        )

    return crops
