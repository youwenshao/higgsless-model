"""Face-lock, upscale, interpolate back to the source rate, and colour-match a shot."""

from __future__ import annotations

import json

from higgsless.core.manifest import Project, Usage
from higgsless.core.timecode import format_rate
from higgsless.engines.registry import registry
from higgsless.engines.runner import JobRunner, JobSpec
from higgsless.errors import ConfigError, JobFailed
from higgsless.pipeline.conform import delivery_size
from higgsless.pipeline.images import shot_decision
from higgsless.pipeline.stage import Stage
from higgsless.video.hold import has_note

REFINE_ID = "refine.inswapper"
REFINE_CHUNK = 81


def refine_allowed(project: Project) -> bool:
    """Opt-in only. Commercial projects cannot accept the InsightFace weights."""
    if project.usage is Usage.COMMERCIAL:
        return False
    return REFINE_ID in project.allow_noncommercial


def _frames_of(stage: Stage, shot_id: str) -> tuple[dict, str, str]:
    render = stage.handle.state.read(f"renders/{shot_id}") or {}
    picked = render.get("picked")
    take = (render.get("takes") or {}).get(picked or "")
    if not take and render.get("mode") != "passthrough":
        raise ConfigError(f"{shot_id} is not rendered", hint=f"higgsless render {shot_id}")
    lipsync = stage.handle.state.read(f"lipsync/{shot_id}") or {}
    frames_list = lipsync.get("frames_list") or (take or {}).get("frames_list")
    return render, frames_list, picked


def _write_list(stage: Stage, paths: list[str], work: str, name: str) -> str:
    return stage.task("frames", {"action": "write_list", "paths": paths, "name": name}, work)["outputs"]["list"][0]


def apply_refine(stage: Stage, shot_id: str, frames_list: str, *, force: bool) -> str:
    """Swap each cast face onto the lip-synced frames. Skip, never raise, when it is not opted in."""
    project = stage.project
    if not refine_allowed(project):
        stage.progress(f"finish {shot_id}: face refine skipped")
        return frames_list
    decision = shot_decision(stage, shot_id)
    analysis = stage.handle.state.read(f"analysis/{shot_id}") or {}
    people = {p["track"]: p for p in analysis.get("people", [])}
    targets = []
    for track, name in decision.cast.items():
        character = project.characters.get(name)
        if character is None or not character.face:
            continue
        targets.append((name, character.face, (people.get(track) or {}).get("color")))
    if not targets:
        stage.progress(f"finish {shot_id}: face refine skipped, no face portrait")
        return frames_list
    mask_dir = analysis.get("mask_dir")
    if not mask_dir and len(targets) > 1:
        stage.progress(f"finish {shot_id}: face refine skipped, multi-person shot has no tracks")
        return frames_list
    engine, warnings = registry().resolve("refine", project)
    for warning in warnings:
        stage.progress(warning)
    # Directory is part of the job cache key. Bump it when face selection changes.
    work = stage.rpath("finish", shot_id, "refine-mask")
    current = json.loads(stage.ex.read_text(frames_list))
    runner = JobRunner(stage.cfg, stage.ex, stage.app.comfy, stage.handle.state, stage.progress)
    full_frame = not mask_dir
    for name, face, color in targets:
        swapped: list[str] = []
        for start in range(0, len(current), REFINE_CHUNK):
            chunk = current[start : start + REFINE_CHUNK]
            record = runner.run(
                JobSpec(
                    engine,
                    {
                        "frames": chunk,
                        "face": stage.rpath(face),
                        "mask_dir": mask_dir,
                        "mask_color": color,
                        "full_frame": full_frame,
                        "models_root": stage.cfg.models_root,
                    },
                    stage.join(work, name, f"c{start:05d}"),
                    f"refine {shot_id} {name}",
                ),
                force=force,
            )
            produced = record["outputs"].get("frames") or []
            if len(produced) != len(chunk):
                raise JobFailed(f"{shot_id}: face refine returned {len(produced)} frames, expected {len(chunk)}")
            swapped.extend(produced)
        current = swapped
    return _write_list(stage, current, work, "frames.json")


def finish_shot(stage: Stage, shot_id: str, *, force: bool = False) -> dict:
    render, frames_list, picked = _frames_of(stage, shot_id)
    if frames_list is None:
        state = {"shot": shot_id, "passthrough": True, "take": None}
        stage.handle.state.write(f"finish/{shot_id}", state)
        return state
    policy = stage.frame_policy()
    rate = render.get("rate") or format_rate(policy.gen_rate)
    work = stage.rpath("finish", shot_id)
    notes = stage.project.shot(shot_id).notes
    # Wan reconstructs the driving face and, on a close-up, repaints the hands. The face lock
    # belongs on the original frames so the body, clothes and crowd stay as filmed.
    if has_note(notes, "refine-source"):
        mezz = stage.join(stage.shot_dir(shot_id), "mezz.mp4")
        decoded = stage.task(
            "frames",
            {"action": "decode", "video": mezz, "name": "source.json"},
            stage.join(work, "source"),
        )
        frames_list = decoded["outputs"]["list"][0]
        stage.progress(f"finish {shot_id}: face refine on the original frames")
    current = apply_refine(stage, shot_id, frames_list, force=force)
    hold = policy.decimate
    if policy.decimate > 1:
        engine = registry().default_for("interp", stage.project)
        clip = stage.task("frames", {"action": "encode", "list": current, "name": "in.mkv", "rate": rate}, work)
        record = JobRunner(stage.cfg, stage.ex, stage.app.comfy, stage.handle.state, stage.progress).run(
            JobSpec(
                engine,
                {"video": stage.input_rel(clip["outputs"]["clip"][0]), "multiplier": policy.decimate},
                stage.join(work, "interp"),
                f"interp {shot_id}",
            ),
            force=force,
        )
        current = stage.task(
            "frames", {"action": "write_list", "paths": record["outputs"]["frames"], "name": "interp.json"}, work
        )["outputs"]["list"][0]
        hold = 1
    width, height = delivery_size(stage)
    render_w = int(render.get("width") or 0)
    render_h = int(render.get("height") or 0)
    # SeedVR2 holds the whole clip. A near-delivery render only needs the resize inside colour-match.
    # skip-upscale does the same when the upscaler cannot fit beside other GPU work.
    near = render_w and render_h and abs(width - render_w) <= 64 and abs(height - render_h) <= 64
    if near or has_note(notes, "skip-upscale"):
        if near:
            stage.progress(
                f"finish {shot_id}: {render_w}x{render_h} is already near {width}x{height}, skipping upscale"
            )
        else:
            stage.progress(f"finish {shot_id}: upscale skipped, resizing to {width}x{height}")
        frame_paths = json.loads(stage.ex.read_text(current))
    else:
        up_engine = registry().default_for("upscale", stage.project)
        clip = stage.task(
            "frames",
            {
                "action": "encode",
                "list": current,
                "name": "up_in.mkv",
                "rate": format_rate(policy.source_rate if hold == 1 else policy.gen_rate),
            },
            work,
        )
        record = JobRunner(stage.cfg, stage.ex, stage.app.comfy, stage.handle.state, stage.progress).run(
            JobSpec(
                up_engine,
                {"video": stage.input_rel(clip["outputs"]["clip"][0]), "width": width, "height": height},
                stage.join(work, "upscale"),
                f"upscale {shot_id}",
            ),
            force=force,
        )
        frame_paths = record["outputs"]["frames"]
    match = not has_note(notes, "skip-color-match") and not has_note(notes, "refine-source")
    if has_note(notes, "refine-source"):
        stage.progress(f"finish {shot_id}: colour match skipped, the frames are already the original")
    elif not match:
        stage.progress(f"finish {shot_id}: colour match skipped, keeping the render's brightness")
    reference = stage.join(stage.shot_dir(shot_id), "mezz.mp4")
    delivered: list[str] = []
    # One colour pass of a long shot outlives the SSH session. Batches resume after a drop.
    for start in range(0, len(frame_paths), 120):
        chunk = frame_paths[start : start + 120]
        dest = stage.join(work, "color-mask", f"c{start:05d}")
        listing = stage.join(dest, "frames.json")
        if not force and stage.ex.exists(listing):
            got = json.loads(stage.ex.read_text(listing))
            if len(got) == len(chunk):
                delivered.extend(got)
                continue
        payload: dict = {
            "action": "color",
            "frames": chunk,
            "width": width,
            "height": height,
            "match": match,
        }
        if match:
            payload["reference"] = reference
            payload["reference_offset"] = start
        matched = stage.task("finish", payload, dest)
        delivered.extend(json.loads(stage.ex.read_text(matched["outputs"]["list"][0])))
    frames_out = _write_list(stage, delivered, work, "frames.json")
    state = {
        "shot": shot_id,
        "frames_list": frames_out,
        "hold": hold,
        "take": picked,
        "width": width,
        "height": height,
    }
    stage.handle.state.write(f"finish/{shot_id}", state)
    return state
