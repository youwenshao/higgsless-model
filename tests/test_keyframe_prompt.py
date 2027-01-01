"""Keyframe edit text: image 2 is the face when a portrait exists."""

from higgsless.pipeline.images import FACE_LOCK_PROMPT, keyframe_edit_prompt, quality_image_params


def test_keyframe_prompt_assigns_image_2_to_the_face():
    text = keyframe_edit_prompt(["on the left"], face_primary=True, shot_prompt="rain")
    assert text.startswith("Replace the person on the left with the character from image 2.")
    assert "The face must match image 2 exactly." in text
    assert "from image 3" in text
    assert text.endswith("rain")


def test_keyframe_prompt_without_a_face_still_counts_sheets():
    text = keyframe_edit_prompt(["on the left", "on the right"], face_primary=False)
    assert "image 2" in text and "image 3" in text
    assert "face must match" not in text


def test_face_lock_prompt_keeps_the_body():
    assert "image 2" in FACE_LOCK_PROMPT
    assert "Keep the pose" in FACE_LOCK_PROMPT


def test_quality_image_params_keep_the_loaded_checkpoint():
    from higgsless.engines.registry import Registry

    portrait = Registry.load().get("portrait.qwen_image21")
    params = quality_image_params(portrait, "standard", {"prompt": "a face", "seed": 1})
    assert params["steps"] == 40
    assert params["unet"] == portrait.params_for("standard")["unet"]
    assert params["unet"] != portrait.params_for("max")["unet"]
