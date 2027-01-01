"""Prompt lines for Wan-Animate and SCAIL, without a workstation."""

from higgsless.core.manifest import Shot
from higgsless.pipeline.render import STATIONARY_MOTION, appearance_prompt, pose_line, scail_prompt


def _shot(**extra) -> Shot:
    data = {"id": "s001", "frames": [0, 24]}
    data.update(extra)
    return Shot.model_validate(data)


def test_pose_line_freezes_background_only_when_the_camera_is_locked():
    shot = _shot()
    locked = pose_line({"caption": "medium shot, one dancer", "motion": STATIONARY_MOTION - 0.1}, shot)
    assert locked == "medium shot, one dancer Background stationary."
    moving = pose_line({"caption": "medium shot, one dancer", "motion": STATIONARY_MOTION}, shot)
    assert moving == "medium shot, one dancer"
    unknown = pose_line({"caption": "wide shot"}, shot)
    assert "Background stationary" not in unknown


def test_pose_line_appends_the_shot_prompt():
    shot = _shot(prompt="slow push in")
    assert pose_line({"caption": "a singer", "motion": 1.2}, shot) == "a singer slow push in"


def test_scail_prompt_prefers_the_shot_then_the_analysis_caption():
    assert scail_prompt(_shot(prompt="walks left"), {"caption": "camera pans"}) == "walks left"
    assert scail_prompt(_shot(), {"caption": "camera pans"}) == "camera pans"
    assert scail_prompt(_shot(), {}) == "a person performing"


def test_appearance_prompt_uses_the_keyframe_caption():
    assert appearance_prompt({"caption": "Character Description: red coat"}, _shot(prompt="ignored")) == (
        "Character Description: red coat"
    )
    assert appearance_prompt(None, _shot()) == "a person performing"
