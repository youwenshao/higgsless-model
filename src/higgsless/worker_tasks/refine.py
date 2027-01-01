"""Per-frame face lock: inswapper_128 on one cast member's mask crop, then paste back.

ReActorFaceSwap deletes frames its NSFW filter flags and that filter cannot be turned off.
The weights are the same InsightFace files; this task never drops a frame.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from higgsless.worker_tasks._harness import log, run_task
from higgsless.worker_tasks.composite import binary_mask

PAD = 24


def crop_box(frame: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    x0, y0, x1, y1 = box
    return frame[y0:y1, x0:x1].copy()


def paste_crop(frame: np.ndarray, crop: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Put `crop` back into `frame` at `box`. A crop taken from the frame round-trips."""
    x0, y0, x1, y1 = box
    out = frame.copy()
    height, width = y1 - y0, x1 - x0
    if height <= 0 or width <= 0:
        return out
    patch = crop
    if patch.shape[0] != height or patch.shape[1] != width:
        patch = np.asarray(Image.fromarray(patch).resize((width, height), Image.Resampling.BILINEAR))
    out[y0:y1, x0:x1] = patch
    return out


def mask_box(
    mask_path: str, color: list[int] | None, size: tuple[int, int], pad: int = PAD
) -> tuple[int, int, int, int] | None:
    """Bounding box of one SAM track, in the frame's pixel size, or None when the person is absent."""
    mask = np.asarray(binary_mask(Path(mask_path), [color] if color else None, size, 0))
    ys, xs = np.where(mask > 0)
    if xs.size == 0:
        return None
    width, height = size
    x0 = max(0, int(xs.min()) - pad)
    y0 = max(0, int(ys.min()) - pad)
    x1 = min(width, int(xs.max()) + 1 + pad)
    y1 = min(height, int(ys.max()) + 1 + pad)
    if x1 <= x0 or y1 <= y0:
        return None
    return x0, y0, x1, y1


def _aligned_mask(masks: list[Path], index: int, total: int) -> Path | None:
    if not masks:
        return None
    if len(masks) == total:
        return masks[index]
    mapped = round(index * (len(masks) - 1) / max(1, total - 1))
    return masks[mapped]


def _load_swapper(models_root: str):
    import cv2
    from insightface.app import FaceAnalysis
    from insightface.model_zoo import get_model

    root = Path(models_root) / "insightface"
    buffalo = root / "models" / "buffalo_l"
    swap_path = root / "inswapper_128.onnx"
    if not swap_path.is_file():
        raise RuntimeError(f"missing {swap_path} (higgsless models sync)")
    if not buffalo.is_dir():
        raise RuntimeError(f"missing {buffalo} (sync unpacks buffalo_l.zip)")
    app = FaceAnalysis(name="buffalo_l", root=str(root), providers=["CPUExecutionProvider"])
    app.prepare(ctx_id=-1, det_size=(640, 640), det_thresh=0.3)
    try:
        swapper = get_model(str(swap_path), providers=["CPUExecutionProvider"])
    except TypeError:
        swapper = get_model(str(swap_path))
    return cv2, app, swapper


def _largest(faces):
    return max(faces, key=lambda face: (face.bbox[2] - face.bbox[0]) * (face.bbox[3] - face.bbox[1]))


def faces_on_mask(faces, mask: np.ndarray, origin: tuple[int, int] = (0, 0)) -> list:
    """Keep detections whose center sits on the target person, not a nearer bystander."""
    height, width = mask.shape[:2]
    ox, oy = origin
    kept = []
    for face in faces:
        x0, y0, x1, y1 = (float(v) for v in face.bbox)
        cx = int((x0 + x1) / 2) + ox
        cy = int((y0 + y1) / 2) + oy
        if 0 <= cx < width and 0 <= cy < height and mask[cy, cx] > 0:
            kept.append(face)
    return kept


def _swap_rgb(cv2, app, swapper, source_face, rgb: np.ndarray) -> np.ndarray:
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    found = app.get(bgr)
    if not found:
        return rgb
    swapped = swapper.get(bgr, _largest(found), source_face, paste_back=True)
    return cv2.cvtColor(swapped, cv2.COLOR_BGR2RGB)


def task(params: dict[str, Any], out: Path) -> dict[str, Any]:
    frames = list(params["frames"])
    if not frames:
        raise RuntimeError("no frames to refine")
    masks = sorted(Path(params["mask_dir"]).glob("*.png")) if params.get("mask_dir") else []
    color = params.get("mask_color")
    full_frame = bool(params.get("full_frame"))
    cv2, app, swapper = _load_swapper(params["models_root"])
    source = cv2.cvtColor(np.asarray(Image.open(params["face"]).convert("RGB")), cv2.COLOR_RGB2BGR)
    source_faces = app.get(source)
    if not source_faces:
        raise RuntimeError(f"no face found in {params['face']}")
    source_face = _largest(source_faces)

    dest = out / "frames"
    dest.mkdir(parents=True, exist_ok=True)
    written = []
    total = len(frames)
    for index, path in enumerate(frames):
        image = np.asarray(Image.open(path).convert("RGB"))
        height, width = image.shape[:2]
        box = None
        if not full_frame:
            mask = _aligned_mask(masks, index, total)
            if mask is not None:
                box = mask_box(str(mask), color, (width, height))
        if box is None and not full_frame:
            Image.fromarray(image).save(dest / f"frame_{index:06d}.png")
            written.append(str(dest / f"frame_{index:06d}.png"))
            continue
        if box is None:
            swapped = _swap_rgb(cv2, app, swapper, source_face, image)
        else:
            mask_img = np.asarray(binary_mask(Path(mask), [color] if color else None, (width, height), 0))
            crop = crop_box(image, box)
            bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            kept = faces_on_mask(app.get(bgr), mask_img, (box[0], box[1]))
            if not kept:
                swapped = image
            else:
                swapped_bgr = swapper.get(bgr, _largest(kept), source_face, paste_back=True)
                swapped = paste_crop(image, cv2.cvtColor(swapped_bgr, cv2.COLOR_BGR2RGB), box)
        dst = dest / f"frame_{index:06d}.png"
        Image.fromarray(swapped).save(dst)
        written.append(str(dst))
    log(f"refined {len(written)} frames")
    listing = out / "frames.json"
    listing.write_text(json.dumps(written), encoding="utf-8")
    return {"count": len(written), "outputs": {"frames": written, "list": [str(listing)]}}


if __name__ == "__main__":
    run_task(task)
