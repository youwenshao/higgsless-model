"""Colour-match rendered frames to the source shot (per-channel mean and spread)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from higgsless.worker_tasks._harness import ffmpeg_bin, run_task, sh


def _stats(frame: np.ndarray, keep: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    flat = frame[keep].astype(np.float32)
    if flat.size == 0:
        flat = frame.reshape(-1, frame.shape[-1]).astype(np.float32)
    return flat.mean(0), flat.std(0) + 1e-6


def _ellipse_alpha(width: int, height: int, box: tuple[int, int, int, int]) -> np.ndarray:
    """0 inside the face ellipse, 1 outside a short feather. Shape (h, w, 1)."""
    x0, y0, x1, y1 = box
    cx = (x0 + x1) / 2
    cy = (y0 + y1) / 2
    rx = max((x1 - x0) / 2, 1) * 1.2
    ry = max((y1 - y0) / 2, 1) * 1.2
    yy, xx = np.mgrid[0:height, 0:width]
    radius = ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2
    alpha = np.clip((radius - 1.0) / 0.35, 0, 1).astype(np.float32)
    return alpha[..., None]


def match_colors(image: np.ndarray, reference: np.ndarray, box: tuple[int, int, int, int] | None = None) -> np.ndarray:
    """Match mean and spread to `reference`. Pixels inside `box` stay put."""
    image_f = image.astype(np.float32)
    ref_f = reference.astype(np.float32)
    protect = np.zeros(image.shape[:2], dtype=bool)
    if box is not None:
        x0, y0, x1, y1 = box
        x0, y0 = max(0, x0), max(0, y0)
        x1, y1 = min(image.shape[1], x1), min(image.shape[0], y1)
        if x1 > x0 and y1 > y0:
            protect[y0:y1, x0:x1] = True
    outside = ~protect
    if not outside.any():
        outside = np.ones(image.shape[:2], dtype=bool)
    mean, std = _stats(image_f, outside)
    ref_keep = outside if ref_f.shape[:2] == image.shape[:2] else np.ones(ref_f.shape[:2], dtype=bool)
    ref_mean, ref_std = _stats(ref_f, ref_keep)
    matched = np.clip((image_f - mean) / std * ref_std + ref_mean, 0, 255)
    if box is None or not protect.any():
        return matched.astype(np.uint8)
    alpha = _ellipse_alpha(image.shape[1], image.shape[0], box)
    blended = image_f * (1 - alpha) + matched * alpha
    return np.clip(blended, 0, 255).astype(np.uint8)


def detect_face_box(frame: np.ndarray) -> tuple[int, int, int, int] | None:
    """Largest frontal face, or None. Haar is bundled with OpenCV; MediaPipe solutions is not."""
    try:
        import cv2

        cascade_path = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
        cascade = cv2.CascadeClassifier(cascade_path)
    except (ImportError, AttributeError):
        return None
    if cascade.empty():
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_RGB2GRAY)
    found = cascade.detectMultiScale(gray, 1.1, 5, minSize=(24, 24))
    if len(found) == 0:
        return None
    x, y, w, h = max(found, key=lambda item: int(item[2]) * int(item[3]))
    return int(x), int(y), int(x + w), int(y + h)


def deliver_frame(image: np.ndarray, reference: np.ndarray | None, size: tuple[int, int], *, match: bool) -> np.ndarray:
    """Resize to delivery. Colour-match unless this shot asked to keep the render's brightness."""
    resized = np.asarray(Image.fromarray(image).resize(size))
    if not match:
        return resized
    if reference is None:
        raise RuntimeError("colour match needs a reference frame")
    ref = np.asarray(Image.fromarray(reference).resize(size))
    return match_colors(resized, ref, detect_face_box(resized))


def task(params: dict[str, Any], out: Path) -> dict[str, Any]:
    frames = params["frames"]
    size = (int(params["width"]), int(params["height"]))
    match = bool(params.get("match", True))
    dst_dir = out / "frames"
    dst_dir.mkdir(parents=True, exist_ok=True)
    written = []
    with tempfile.TemporaryDirectory() as tmp:
        refs: list[Path] = []
        if match:
            pattern = str(Path(tmp) / "%06d.png")
            sh([ffmpeg_bin(), "-y", "-v", "error", "-i", params["reference"], pattern])
            refs = sorted(Path(tmp).glob("*.png"))
            if not refs:
                raise RuntimeError(f"no frames decoded from {params['reference']}")
        offset = int(params.get("reference_offset") or 0)
        for i, path in enumerate(frames):
            image = np.asarray(Image.open(path).convert("RGB"))
            ref_index = min(offset + i, len(refs) - 1) if refs else 0
            ref = np.asarray(Image.open(refs[ref_index]).convert("RGB")) if match else None
            delivered = deliver_frame(image, ref, size, match=match)
            dst = dst_dir / f"frame_{i:06d}.png"
            Image.fromarray(delivered).save(dst)
            written.append(str(dst))
    listing = out / "frames.json"
    listing.write_text(json.dumps(written), encoding="utf-8")
    return {"count": len(written), "outputs": {"list": [str(listing)]}}


if __name__ == "__main__":
    run_task(task)
