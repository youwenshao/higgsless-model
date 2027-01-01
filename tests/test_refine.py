"""Face-crop paste, colour match, and the refine licence gate. No workstation."""

import numpy as np
import pytest

from higgsless.core.licence import check_licence
from higgsless.core.manifest import Project
from higgsless.engines.registry import Registry
from higgsless.errors import ValidationError
from higgsless.pipeline.finish import refine_allowed
from higgsless.worker_tasks.finish import match_colors
from higgsless.worker_tasks.refine import crop_box, faces_on_mask, paste_crop


def _project(**kw) -> Project:
    base = {"project": "x", "characters": {"ava": {"prompt": "a"}}}
    base.update(kw)
    return Project.model_validate(base)


def test_paste_crop_round_trip():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    frame[2:8, 4:10] = 255
    box = (4, 2, 10, 8)
    assert np.array_equal(paste_crop(frame, crop_box(frame, box), box), frame)


def test_faces_on_mask_ignore_a_nearer_bystander():
    class Face:
        def __init__(self, bbox):
            self.bbox = bbox

    mask = np.zeros((20, 30), dtype=np.uint8)
    mask[2:8, 16:24] = 255
    bystander = Face((1, 1, 5, 9))
    target = Face((16, 2, 24, 8))
    assert faces_on_mask([bystander, target], mask) == [target]
    assert faces_on_mask([bystander], mask, origin=(0, 0)) == []


def test_paste_crop_changes_only_the_box():
    frame = np.zeros((20, 30, 3), dtype=np.uint8)
    box = (4, 2, 10, 8)
    crop = np.full((6, 6, 3), 7, dtype=np.uint8)
    pasted = paste_crop(frame, crop, box)
    assert np.array_equal(pasted[2:8, 4:10], crop)
    assert pasted[0, 0, 0] == 0
    assert pasted[19, 29, 0] == 0


def test_colour_match_leaves_the_face_box_unchanged():
    image = np.full((40, 40, 3), 10, dtype=np.uint8)
    image[10:30, 10:30] = 200
    reference = np.full_like(image, 80)
    matched = match_colors(image, reference, (10, 10, 30, 30))
    assert matched[20, 20, 0] == 200
    assert matched[0, 0, 0] != 10


def test_refine_is_on_by_default_for_noncommercial_projects():
    engine = Registry.load().get("refine.inswapper")
    assert engine.licence.commercial is False
    default = _project()
    assert default.profile.value == "max"
    check_licence(engine.id, engine.licence, default)
    assert refine_allowed(default) is True
    opted_out = _project(allow_noncommercial=[])
    with pytest.raises(ValidationError):
        check_licence(engine.id, engine.licence, opted_out)
    assert refine_allowed(opted_out) is False
    commercial = _project(usage="commercial", allow_noncommercial=["refine.inswapper"])
    with pytest.raises(ValidationError):
        check_licence(engine.id, engine.licence, commercial)
    assert refine_allowed(commercial) is False
