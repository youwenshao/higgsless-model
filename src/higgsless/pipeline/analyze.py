"""Shot analysis (SAM3 person tracks, faces, motion, captions) and cast clustering."""

from __future__ import annotations

from typing import Any

import numpy as np

from higgsless.analysis.cluster import cluster
from higgsless.core.manifest import Shot
from higgsless.engines.registry import registry
from higgsless.engines.runner import JobRunner, JobSpec
from higgsless.errors import ConfigError, JobFailed
from higgsless.pipeline.stage import Stage
from higgsless.video.ff import LOSSLESS_ARGS

# SAM3 keeps every mask resident until the job ends. A 25 s clip peaked near 53 GB and was
# OOM-killed on the 60 GB workstation. Chunks stay under that spike; masks are stitched after.
TRACK_CHUNK = 80

_STITCH_MASKS = """\
import sys
from pathlib import Path

import numpy as np
from PIL import Image

dest = Path(sys.argv[1])
chunks = [Path(p) for p in sys.argv[2:]]
CANON = np.array([255, 0, 0], dtype=np.uint8)


def quant(arr):
    return (arr // 16) * 16


def dominant(files):
    counts = {}
    for path in files:
        flat = np.asarray(Image.open(path).convert("RGB")).reshape(-1, 3)
        keep = flat[flat.max(axis=1) > 24]
        if keep.size == 0:
            continue
        colors, cts = np.unique(quant(keep), axis=0, return_counts=True)
        for color, count in zip(colors, cts, strict=True):
            key = tuple(int(c) for c in color)
            counts[key] = counts.get(key, 0) + int(count)
    if not counts:
        return None
    return max(counts, key=counts.get)


index = 1
for chunk in chunks:
    files = sorted(chunk.glob("masks*.png"))
    if not files:
        raise SystemExit(f"no masks in {chunk}")
    main = dominant(files)
    for path in files:
        arr = np.asarray(Image.open(path).convert("RGB")).copy()
        if main is not None:
            hit = np.all(quant(arr) == np.array(main, dtype=np.uint8), axis=-1)
            arr[hit] = CANON
        Image.fromarray(arr).save(dest / f"masks_{index:05d}.png")
        index += 1
print(index - 1)
"""

SHOT_CAPTION_PROMPT = (
    "Describe this music video frame for a video editor in one compact paragraph: shot size (extreme close-up, "
    "close-up, medium, wide), how many people and what they wear, the setting, lighting, and any visible camera "
    "movement cues. No speculation about story or emotions."
)


def _runner(stage: Stage) -> JobRunner:
    return JobRunner(stage.cfg, stage.ex, stage.app.comfy, stage.handle.state, progress=stage.progress)


def analysis_clip(stage: Stage, shot: Shot) -> str:
    """480p generator-rate clip of the shot for tracking and captions."""
    path = stage.join(stage.shot_dir(shot.id), "analysis.mkv")
    if not stage.ex.exists(path):
        policy = stage.frame_policy()
        src = stage.require_source()
        width = int(round(src.width * 480 / min(src.width, src.height) / 16)) * 16
        height = int(round(src.height * 480 / min(src.width, src.height) / 16)) * 16
        stage.task(
            "extract",
            {
                "action": "gen_clip",
                "source": stage.join(stage.shot_dir(shot.id), "mezz.mp4"),
                "name": "analysis.mkv",
                "width": width,
                "height": height,
                "decimate": policy.decimate,
            },
            stage.shot_dir(shot.id),
        )
    return path


def track_clip(stage: Stage, clip: str, out_dir: str, label: str, *, max_people: int = 8, force: bool = False) -> str:
    """SAM 3.1 person tracking of any clip, rendered as colored identity masks (one PNG per frame)."""
    engine, _ = registry().resolve("track", stage.project)
    params = engine.params_for(
        stage.project.profile.value, {"video": stage.input_rel(clip), "text": "person", "max_objects": max_people}
    )
    _runner(stage).run(JobSpec(engine, params, out_dir, label), force=force)
    return out_dir  # SaveImage writes masks_00001_.png ... directly into the job folder


def _video_frames(stage: Stage, path: str) -> int:
    probe = stage.ex.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_frames",
            "-of",
            "csv=p=0",
            path,
        ]
    )
    text = probe.stdout.strip()
    if text.isdigit() and int(text) > 0:
        return int(text)
    counted = stage.ex.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-count_frames",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=nb_read_frames",
            "-of",
            "csv=p=0",
            path,
        ]
    )
    return int(counted.stdout.strip())


def _cut_chunk(stage: Stage, src: str, dst: str, start: int, count: int) -> None:
    stage.ex.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            src,
            "-vf",
            f"trim=start_frame={start}:end_frame={start + count},setpts=PTS-STARTPTS",
            "-fps_mode",
            "passthrough",
            "-an",
            *LOSSLESS_ARGS,
            dst,
        ]
    )


def _stitch_masks(stage: Stage, chunk_dirs: list[str], dest: str) -> int:
    script = stage.join(dest, "_stitch.py")
    stage.ex.write_text(script, _STITCH_MASKS)
    result = stage.ex.run([stage.cfg.native_python, script, dest, *chunk_dirs])
    return int(result.stdout.strip())


def track(stage: Stage, shot: Shot, *, max_people: int = 8, force: bool = False) -> str:
    clip = analysis_clip(stage, shot)
    dest = stage.join(stage.shot_dir(shot.id), "track")
    total = _video_frames(stage, clip)
    if total <= TRACK_CHUNK:
        return track_clip(stage, clip, dest, f"track {shot.id}", max_people=max_people, force=force)
    stage.progress(f"track {shot.id}: {total} frames in chunks of {TRACK_CHUNK}")
    chunk_dirs = []
    for start in range(0, total, TRACK_CHUNK):
        count = min(TRACK_CHUNK, total - start)
        part_dir = stage.join(dest, f"chunk_{start:05d}")
        stage.ex.makedirs(part_dir)
        part = stage.join(part_dir, "clip.mkv")
        if force or not stage.ex.exists(part):
            _cut_chunk(stage, clip, part, start, count)
        track_clip(
            stage, part, part_dir, f"track {shot.id} {start}-{start + count}", max_people=max_people, force=force
        )
        chunk_dirs.append(part_dir)
    written = _stitch_masks(stage, chunk_dirs, dest)
    if written != total:
        raise JobFailed(f"track {shot.id}: stitched {written} masks, expected {total}")
    return dest


def caption(stage: Stage, shot: Shot, image_path: str, prompt: str, *, label: str, force: bool = False) -> str:
    engine, _ = registry().resolve("caption", stage.project)
    out_dir = stage.join(stage.shot_dir(shot.id), "captions", label)
    params = engine.params_for(stage.project.profile.value, {"image": stage.input_rel(image_path), "prompt": prompt})
    record = _runner(stage).run(JobSpec(engine, params, out_dir, f"caption {shot.id} {label}"), force=force)
    texts = record.get("outputs", {}).get("text") or []
    if not texts:
        raise JobFailed(f"caption {shot.id}: no text produced")
    return stage.ex.read_text(texts[0]).strip()


def analyze_shot(stage: Stage, shot: Shot, *, captions: bool = True, force: bool = False) -> dict[str, Any]:
    mask_dir = track(stage, shot, force=force)
    clip = analysis_clip(stage, shot)
    out_dir = stage.join(stage.shot_dir(shot.id), "analysis")
    result = stage.task(
        "analyze",
        {"video": clip, "mask_dir": mask_dir, "mezz": stage.join(stage.shot_dir(shot.id), "mezz.mp4")},
        out_dir,
    )
    data = {k: result[k] for k in ("people", "motion", "faces")}
    data["mask_dir"] = mask_dir
    if captions:
        first = stage.join(stage.shot_dir(shot.id), "first.png")
        data["caption"] = caption(stage, shot, first, SHOT_CAPTION_PROMPT, label="shot", force=force)
    stage.handle.state.write(f"analysis/{shot.id}", data)
    return data


def analyze(stage: Stage, shot_ids: list[str] | None, *, captions: bool = True, force: bool = False) -> dict:
    project = stage.project
    if not project.shots:
        raise ConfigError("no shots yet", hint="higgsless shots detect")
    shots = [project.shot(i) for i in shot_ids] if shot_ids else project.shots
    done = {}
    for shot in shots:
        if not force and stage.handle.state.exists(f"analysis/{shot.id}"):
            done[shot.id] = stage.handle.state.read(f"analysis/{shot.id}")
            continue
        stage.progress(f"analysing {shot.id}")
        done[shot.id] = analyze_shot(stage, shot, captions=captions, force=force)
    return {
        sid: {"people": len(d["people"]), "faces": d["faces"].get("max_frac"), "motion": d["motion"]}
        for sid, d in done.items()
    }


def detect_cast(stage: Stage, *, threshold: float = 0.72) -> dict[str, Any]:
    """Cluster person crops across shots into performers P1, P2, ..."""
    members: list[dict[str, Any]] = []
    for shot in stage.project.shots:
        data = stage.handle.state.read(f"analysis/{shot.id}")
        if not data:
            raise ConfigError(f"{shot.id} is not analysed yet", hint="higgsless analyze")
        for person in data["people"]:
            if person.get("crop"):
                members.append(
                    {"shot": shot.id, "track": person["track"], "crop": person["crop"], "presence": person["presence"]}
                )
    if not members:
        stage.handle.state.write("cast", {"performers": {}, "method": None})
        return {"performers": {}}
    res = stage.task("embed", {"paths": [m["crop"] for m in members]}, stage.rpath("analysis", "cast"), gpu=True)
    by_path = dict(zip(res["paths"], res["embeddings"], strict=True))
    members = [m for m in members if m["crop"] in by_path]
    vectors = np.array([by_path[m["crop"]] for m in members], dtype=np.float32)
    labels = cluster(vectors, threshold if res["method"] != "histogram" else 0.9)
    performers: dict[str, dict[str, Any]] = {}
    for member, label in zip(members, labels, strict=True):
        pid = f"P{label + 1}"
        performers.setdefault(pid, {"members": []})["members"].append(
            {"shot": member["shot"], "track": member["track"], "crop": member["crop"]}
        )
    for perf in performers.values():
        perf["shots"] = sorted({m["shot"] for m in perf["members"]})

    items = []
    for pid, perf in performers.items():
        for m in perf["members"][:6]:
            items.append({"path": m["crop"], "label": f"{pid} {m['shot']}#{m['track']}"})
    sheet = stage.task(
        "contact",
        {"items": items, "name": "cast.jpg", "title": "performers", "cell_width": 200},
        stage.rpath("previews"),
    )
    local = stage.pull(sheet["outputs"]["sheet"][0], "cast.jpg")
    state = {"performers": performers, "method": res["method"], "threshold": threshold, "contact_sheet": str(local)}
    stage.handle.state.write("cast", state)
    return state


def performer_of(stage: Stage, shot_id: str, track: str) -> str | None:
    cast = stage.handle.state.read("cast") or {}
    for pid, perf in (cast.get("performers") or {}).items():
        if any(m["shot"] == shot_id and m["track"] == track for m in perf["members"]):
            return pid
    return None
