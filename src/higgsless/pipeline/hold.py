"""Build the pose-hold driving clip when a shot's notes ask for it."""

from __future__ import annotations

from typing import Any

from higgsless.core.timecode import format_rate
from higgsless.errors import ConfigError

HOLD_NOTE = "hold-pose"


def prepare_hold(stage: Any, shot_id: str, *, force: bool = False) -> dict[str, Any]:
    """Write ``driving.mp4`` and ``anchor.png`` into the shot directory.

    Cached when both files are already there. ``force`` rebuilds them.
    """
    shot_dir = stage.shot_dir(shot_id)
    driving = stage.join(shot_dir, "driving.mp4")
    anchor = stage.join(shot_dir, "anchor.png")
    if not force and stage.ex.exists(driving) and stage.ex.exists(anchor):
        return {"driving": driving, "anchor": anchor, "cached": True}
    analysis = stage.handle.state.read(f"analysis/{shot_id}") or {}
    mask_dir = analysis.get("mask_dir")
    if not mask_dir:
        raise ConfigError(f"{shot_id} has no person tracks", hint=f"higgsless analyze {shot_id}")
    from higgsless.engines.router import resolve_cast
    from higgsless.pipeline.analyze import performer_of

    shot = stage.project.shot(shot_id)
    tracks = {}
    for person in analysis.get("people", []):
        performer = performer_of(stage, shot_id, person["track"])
        if performer:
            tracks[person["track"]] = performer
    cast = resolve_cast(stage.project, shot, analysis, tracks)
    if not cast:
        raise ConfigError(
            f"{shot_id}: hold-pose needs a cast member",
            hint="higgsless cast assign <performer> <character>",
        )
    track = next(iter(cast))
    person = next((item for item in analysis.get("people", []) if item["track"] == track), None)
    if person is None or not person.get("color"):
        raise ConfigError(f"{shot_id}: track {track} has no mask colour")
    stage.progress(f"hold {shot_id}: keeping track {track} seated when they leave the frame")
    result = stage.task(
        "hold",
        {
            "mezz": stage.join(shot_dir, "mezz.mp4"),
            "mask_dir": mask_dir,
            "color": person["color"],
            "rate": format_rate(stage.frame_policy().source_rate),
            "decimate": stage.frame_policy().decimate,
        },
        shot_dir,
    )
    stage.progress(f"hold {shot_id}: anchor frame {result['anchor_frame']}, {result['held']} frames pasted")
    return {
        "driving": result["outputs"]["driving"][0],
        "anchor": result["outputs"]["anchor"][0],
        "anchor_frame": result["anchor_frame"],
        "held": result["held"],
        "cached": False,
    }
