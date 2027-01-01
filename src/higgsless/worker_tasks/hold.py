"""Paste the anchor person back into frames where they leave the shot.

The result is a pose-driving clip. The render still replaces that figure.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image, ImageFilter

from higgsless.video.hold import hold_flags, pick_anchor
from higgsless.worker_tasks._harness import ffmpeg_bin, log, run_task

_STITCHED = re.compile(r"masks_\d{5}\.png$")


def mask_paths(mask_dir: Path) -> list[Path]:
    stitched = [path for path in sorted(mask_dir.glob("masks_*.png")) if _STITCHED.match(path.name)]
    return stitched or sorted(mask_dir.glob("masks_*.png"))


def box_of(mask: np.ndarray) -> tuple[float, float, float, float] | None:
    ys, xs = np.nonzero(mask)
    if xs.size == 0:
        return None
    height, width = mask.shape[:2]
    return (
        float(xs.min()) / width,
        float(ys.min()) / height,
        float(xs.max() + 1) / width,
        float(ys.max() + 1) / height,
    )


def person_hit(path: Path, color: list[int]) -> np.ndarray:
    frame = np.asarray(Image.open(path).convert("RGB"))
    quant = (frame // 16) * 16
    return np.all(quant == np.array(color, dtype=np.uint8), axis=-1)


def boxes_for(paths: list[Path], color: list[int]) -> list[tuple[float, float, float, float] | None]:
    return [box_of(person_hit(path, color)) for path in paths]


def feather_alpha(hit: np.ndarray, size: tuple[int, int], radius: int = 4) -> np.ndarray:
    image = Image.fromarray(hit.astype(np.uint8) * 255)
    if image.size != size:
        image = image.resize(size, Image.Resampling.NEAREST)
    if radius:
        image = image.filter(ImageFilter.GaussianBlur(radius))
    return np.asarray(image).astype(np.float32) / 255.0


def paste_person(frame: np.ndarray, anchor: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    weight = alpha[..., None]
    mixed = anchor.astype(np.float32) * weight + frame.astype(np.float32) * (1.0 - weight)
    return np.clip(mixed, 0, 255).astype(np.uint8)


def _open_video(path: str):
    import cv2

    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise RuntimeError(f"could not open {path}")
    return cap


def _read_frame(cap, cv2) -> np.ndarray | None:
    ok, frame = cap.read()
    if not ok:
        return None
    return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)


def _encode(width: int, height: int, rate: str, dst: Path) -> subprocess.Popen[bytes]:
    cmd = [
        ffmpeg_bin(),
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{width}x{height}",
        "-r",
        rate,
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "14",
        "-preset",
        "veryfast",
        "-pix_fmt",
        "yuv420p",
        str(dst),
    ]
    return subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)


def task(params: dict[str, Any], out: Path) -> dict[str, Any]:
    paths = mask_paths(Path(params["mask_dir"]))
    if not paths:
        raise RuntimeError(f"no masks in {params['mask_dir']}")
    color = [int(c) for c in params["color"]]
    boxes = boxes_for(paths, color)
    anchor = pick_anchor(boxes)
    if anchor is None:
        raise RuntimeError("cast person has no pixels to hold")
    flags = hold_flags(boxes, anchor)
    decimate = max(1, int(params.get("decimate", 1)))
    anchor_at = anchor * decimate
    import cv2

    cap = _open_video(params["mezz"])
    anchor_rgb = None
    seen = 0
    while True:
        frame = _read_frame(cap, cv2)
        if frame is None:
            break
        if seen == anchor_at:
            anchor_rgb = frame
        seen += 1
    cap.release()
    expected = len(boxes) * decimate
    if seen != expected:
        raise RuntimeError(f"{params['mezz']}: {seen} frames, masks cover {expected}")
    if anchor_rgb is None:
        raise RuntimeError(f"anchor frame {anchor_at} is past the end of {params['mezz']}")
    alpha = feather_alpha(person_hit(paths[anchor], color), (anchor_rgb.shape[1], anchor_rgb.shape[0]))
    if float(alpha.max()) <= 0:
        raise RuntimeError("anchor mask is empty")
    anchor_path = out / "anchor.png"
    Image.fromarray(anchor_rgb).save(anchor_path)
    partial = out / "driving.part.mp4"
    proc = _encode(anchor_rgb.shape[1], anchor_rgb.shape[0], str(params.get("rate", "30")), partial)
    assert proc.stdin is not None and proc.stderr is not None
    held = 0
    cap = _open_video(params["mezz"])
    try:
        for index in range(seen):
            frame = _read_frame(cap, cv2)
            if frame is None:
                raise RuntimeError(f"{params['mezz']}: ended at frame {index}")
            mask_index = min(index // decimate, len(flags) - 1)
            if flags[mask_index]:
                frame = paste_person(frame, anchor_rgb, alpha)
                held += 1
            proc.stdin.write(np.ascontiguousarray(frame).tobytes())
    finally:
        cap.release()
        proc.stdin.close()
    error = proc.stderr.read().decode("utf-8", errors="replace")
    if proc.wait() != 0:
        raise RuntimeError(f"ffmpeg failed to write {partial}\n{error[-2000:]}")
    driving = out / "driving.mp4"
    partial.replace(driving)
    log(f"hold: anchor frame {anchor_at}, pasted the seated pose onto {held} of {seen} frames")
    return {
        "anchor_frame": anchor_at,
        "held": held,
        "frames": seen,
        "outputs": {"driving": [str(driving)], "anchor": [str(anchor_path)]},
    }


if __name__ == "__main__":
    run_task(task)
