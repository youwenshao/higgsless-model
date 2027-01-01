"""Choose a seated anchor frame and which frames should keep that pose.

Boxes are normalized ``(x0, y0, x1, y1)`` in 0-1 frame space, or None when the
cast person has no pixels. A person stays in frame when the head and torso are
visible. Feet may leave the bottom edge. A mask that covers the whole picture
is an exposure glitch, not a body.
"""

from __future__ import annotations

EDGE = 0.02
MIN_HEIGHT = 0.25  # head plus torso, not a hand or a speck
MIN_WIDTH = 0.08
MAX_HEAD = 0.62  # a box that starts this far down has already lost the head
GLITCH = 0.92  # both axes this large means the mask flooded the frame


def has_note(notes: str | None, token: str) -> bool:
    return token in (notes or "").split()


def in_frame(box: tuple[float, float, float, float] | None) -> bool:
    if box is None:
        return False
    x0, y0, x1, y1 = box
    width, height = x1 - x0, y1 - y0
    if width >= GLITCH and height >= GLITCH:
        return False
    if y0 < EDGE or y0 > MAX_HEAD:
        return False
    return height >= MIN_HEIGHT and width >= MIN_WIDTH


def _area(box: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = box
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _visible_area(box: tuple[float, float, float, float]) -> float:
    x0, y0, x1, y1 = box
    x0, y0 = max(x0, EDGE), max(y0, EDGE)
    x1, y1 = min(x1, 1 - EDGE), min(y1, 1 - EDGE)
    return max(0.0, x1 - x0) * max(0.0, y1 - y0)


def _best(boxes: list[tuple[float, float, float, float] | None], score) -> int | None:
    chosen: int | None = None
    best = -1.0
    for index, box in enumerate(boxes):
        if box is None:
            continue
        value = score(box)
        if value is None or value <= best:
            continue
        chosen, best = index, value
    return chosen


def pick_anchor(boxes: list[tuple[float, float, float, float] | None]) -> int | None:
    """Largest head-and-torso box, else the largest box whose head is still inside."""
    seated = _best(boxes, lambda box: _area(box) if in_frame(box) else None)
    if seated is not None:
        return seated
    head_in = _best(boxes, lambda box: _visible_area(box) if box[1] >= EDGE else None)
    if head_in is not None:
        return head_in
    return _best(boxes, _area)


def hold_flags(boxes: list[tuple[float, float, float, float] | None], anchor: int) -> list[bool]:
    """True where the anchor person should be pasted back into the chair."""
    return [index != anchor and not in_frame(box) for index, box in enumerate(boxes)]
