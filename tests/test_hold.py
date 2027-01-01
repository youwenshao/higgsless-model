"""Pose-hold anchor selection and the brightness-preserving finish path."""

import numpy as np

from higgsless.pipeline.render import apply_reference_notes, gen_clip_name, sam_index
from higgsless.video.hold import has_note, hold_flags, in_frame, pick_anchor
from higgsless.worker_tasks.finish import deliver_frame

SEATED = (0.30, 0.20, 0.70, 0.80)
CLOSE = (0.15, 0.08, 0.85, 1.00)  # feet leave the bottom; head and torso stay
DUCKED = (0.20, 0.75, 0.70, 1.00)
GLITCH = (0.00, 0.00, 1.00, 1.00)
SPECK = (0.40, 0.40, 0.48, 0.55)


def test_in_frame_keeps_a_visible_head_and_torso():
    assert in_frame(SEATED)
    assert in_frame(CLOSE)
    assert not in_frame(DUCKED)
    assert not in_frame(GLITCH)
    assert not in_frame(SPECK)
    assert not in_frame(None)


def test_pick_anchor_prefers_the_largest_visible_body():
    boxes = [None, SEATED, GLITCH, CLOSE, DUCKED]
    assert pick_anchor(boxes) == 3


def test_pick_anchor_falls_back_when_every_head_is_cut_off():
    small = (0.10, 0.00, 0.40, 0.30)
    large = (0.00, 0.00, 0.90, 0.80)
    assert not in_frame(small) and not in_frame(large)
    assert pick_anchor([small, large, None]) == 1


def test_hold_flags_paste_only_the_frames_that_leave_the_shot():
    boxes = [None, SEATED, DUCKED, CLOSE]
    anchor = pick_anchor(boxes)
    flags = hold_flags(boxes, anchor)
    assert anchor == 3
    assert flags == [True, False, True, False]


def test_note_tokens_do_not_match_prefixes():
    assert has_note("hold-pose skip-color-match", "hold-pose")
    assert has_note("hold-pose skip-color-match", "skip-color-match")
    assert not has_note("hold-pose", "hold")
    assert not has_note(None, "hold-pose")


def test_follow_reference_drops_the_distilled_loras():
    params = apply_reference_notes(
        {"steps": 6, "cfg": 1.0, "speed_lora": "fast.safetensors", "relight_lora": "relight.safetensors"},
        "hold-pose follow-reference",
    )
    assert params["steps"] == 16
    assert params["cfg"] == 3.0
    assert params["speed_lora"] is None
    assert params["relight_lora"] is None
    assert params["pass_face"] is None
    untouched = apply_reference_notes({"steps": 6, "speed_lora": "fast.safetensors", "pass_face": 1.0}, "hold-pose")
    assert untouched["steps"] == 6
    assert untouched["speed_lora"] == "fast.safetensors"
    assert untouched["pass_face"] == 1.0


def test_sam_index_note_overrides_track_order():
    assert sam_index("skip-upscale follow-reference sam:0", ["1", "2", "3"], "3") == "0"
    assert sam_index("skip-upscale", ["1", "2", "4"], "4") == "2"
    assert sam_index(None, ["1"], "9") == "0"


def test_hold_clip_uses_its_own_cache_name():
    assert gen_clip_name(720, 1280, 1, held=False) == "gen_720x1280_k1.mkv"
    assert gen_clip_name(720, 1280, 1, held=True) == "gen_hold_720x1280_k1.mkv"


def test_skip_color_match_keeps_a_bright_shirt():
    image = np.full((8, 8, 3), 220, dtype=np.uint8)
    reference = np.zeros_like(image)
    kept = deliver_frame(image, None, (4, 4), match=False)
    assert kept.shape == (4, 4, 3)
    assert int(kept[0, 0, 0]) == 220
    matched = deliver_frame(image, reference, (8, 8), match=True)
    assert int(matched[0, 0, 0]) < 220
