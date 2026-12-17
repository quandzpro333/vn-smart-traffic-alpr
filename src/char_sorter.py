"""Spatial sorting & NMS for 1-line and 2-line Vietnamese license plate character detections."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class CharDetection:
    """Single detected character bounding box on a plate patch."""

    label: str
    confidence: float
    bbox: tuple[float, float, float, float]

    @property
    def xc(self) -> float:
        return 0.5 * (self.bbox[0] + self.bbox[2])

    @property
    def yc(self) -> float:
        return 0.5 * (self.bbox[1] + self.bbox[3])

    @property
    def width(self) -> float:
        return max(0.0, self.bbox[2] - self.bbox[0])

    @property
    def height(self) -> float:
        return max(0.0, self.bbox[3] - self.bbox[1])


def _bbox_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def suppress_overlapping_chars(
    detections: list[CharDetection],
    iou_threshold: float = 0.55,
) -> list[CharDetection]:
    """Class-agnostic NMS keeping the highest-confidence character per spatial slot."""
    ranked = sorted(detections, key=lambda d: d.confidence, reverse=True)
    kept: list[CharDetection] = []
    for det in ranked:
        if any(_bbox_iou(det.bbox, prev.bbox) >= iou_threshold for prev in kept):
            continue
        kept.append(det)
    return kept


def sort_characters_vn(
    detections: list[CharDetection],
    plate_type: str | None = None,
    iou_threshold: float = 0.55,
) -> tuple[str, str, str, float]:
    """Sort character detections into (full_text, top_line, bottom_line, mean_conf).

    Uses 1D 2-means clustering on y-centers to separate 2-line Vietnamese plates cleanly,
    then sorts each row left-to-right by x-center.
    """
    filtered = suppress_overlapping_chars(detections, iou_threshold=iou_threshold)
    if not filtered:
        return "", "", "", 0.0

    mean_conf = float(np.mean([d.confidence for d in filtered]))

    if len(filtered) <= 3:
        ordered = sorted(filtered, key=lambda d: d.xc)
        text = "".join(d.label for d in ordered)
        return text, text, "", mean_conf

    ycs = np.array([d.yc for d in filtered], dtype=np.float64)
    med_h = float(np.median([max(d.height, 1.0) for d in filtered]))

    # Deterministic 1D 2-means initialized at min and max y-centers
    c_top = float(ycs.min())
    c_bot = float(ycs.max())
    for _ in range(8):
        dist_top = np.abs(ycs - c_top)
        dist_bot = np.abs(ycs - c_bot)
        top_mask = dist_top <= dist_bot
        if np.any(top_mask):
            c_top = float(ycs[top_mask].mean())
        if np.any(~top_mask):
            c_bot = float(ycs[~top_mask].mean())

    if plate_type == "2line":
        sep_ratio = 0.30
    elif plate_type == "1line":
        sep_ratio = 0.85
    else:
        sep_ratio = 0.45
    has_two_lines = abs(c_bot - c_top) > sep_ratio * med_h and np.any(top_mask) and np.any(~top_mask)

    if not has_two_lines:
        ordered = sorted(filtered, key=lambda d: d.xc)
        text = "".join(d.label for d in ordered)
        return text, text, "", mean_conf

    top_chars = [d for d, is_top in zip(filtered, top_mask) if is_top]
    bot_chars = [d for d, is_top in zip(filtered, top_mask) if not is_top]
    if c_top > c_bot:
        top_chars, bot_chars = bot_chars, top_chars

    top_chars.sort(key=lambda d: d.xc)
    bot_chars.sort(key=lambda d: d.xc)

    top_text = "".join(d.label for d in top_chars)
    bot_text = "".join(d.label for d in bot_chars)
    return top_text + bot_text, top_text, bot_text, mean_conf
