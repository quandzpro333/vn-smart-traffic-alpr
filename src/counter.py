"""Virtual line-crossing traffic counter (Pack 3A)."""

from __future__ import annotations

from collections import defaultdict


class LineCrossingCounter:
    """Count vehicles crossing a virtual directed line segment (IN vs OUT) without double counting."""

    def __init__(
        self,
        p1: tuple[float, float],
        p2: tuple[float, float],
        span_margin: float = 20.0,
    ) -> None:
        self.p1 = (float(p1[0]), float(p1[1]))
        self.p2 = (float(p2[0]), float(p2[1]))
        self.span_margin = float(span_margin)

        self._last_points: dict[int, tuple[float, float]] = {}
        self.counted_ids: set[int] = set()
        self.counted_in_ids: set[int] = set()
        self.counted_out_ids: set[int] = set()
        self.counts_by_class: dict[str, dict[str, int]] = defaultdict(
            lambda: {"in": 0, "out": 0, "total": 0}
        )
        self.events: list[dict] = []

    def _signed_side(self, pt: tuple[float, float]) -> float:
        x1, y1 = self.p1
        x2, y2 = self.p2
        return (x2 - x1) * (pt[1] - y1) - (y2 - y1) * (pt[0] - x1)

    def _within_segment_span(self, pt_a: tuple[float, float], pt_b: tuple[float, float]) -> bool:
        min_x = min(self.p1[0], self.p2[0]) - self.span_margin
        max_x = max(self.p1[0], self.p2[0]) + self.span_margin
        min_y = min(self.p1[1], self.p2[1]) - self.span_margin
        max_y = max(self.p1[1], self.p2[1]) + self.span_margin

        mid_x = 0.5 * (pt_a[0] + pt_b[0])
        mid_y = 0.5 * (pt_a[1] + pt_b[1])
        return (min_x <= mid_x <= max_x) and (min_y <= mid_y <= max_y)

    def update(
        self,
        track_id: int,
        class_name: str,
        point: tuple[float, float],
        frame_idx: int,
        timestamp_sec: float = 0.0,
    ) -> str | None:
        """Update position of a tracked vehicle; return 'IN' or 'OUT' on first crossing."""
        curr = (float(point[0]), float(point[1]))
        prev = self._last_points.get(track_id)
        self._last_points[track_id] = curr

        if prev is None or track_id in self.counted_ids:
            return None

        s_prev = self._signed_side(prev)
        s_curr = self._signed_side(curr)

        if s_prev == 0.0 or s_curr == 0.0:
            return None

        if (s_prev < 0.0 < s_curr) and self._within_segment_span(prev, curr):
            direction = "IN"
        elif (s_prev > 0.0 > s_curr) and self._within_segment_span(prev, curr):
            direction = "OUT"
        else:
            return None

        self.counted_ids.add(track_id)
        if direction == "IN":
            self.counted_in_ids.add(track_id)
            self.counts_by_class[class_name]["in"] += 1
        else:
            self.counted_out_ids.add(track_id)
            self.counts_by_class[class_name]["out"] += 1
        self.counts_by_class[class_name]["total"] += 1

        self.events.append(
            {
                "track_id": track_id,
                "class_name": class_name,
                "direction": direction,
                "frame_idx": frame_idx,
                "timestamp_sec": round(float(timestamp_sec), 2),
            }
        )
        return direction

    def get_totals(self) -> dict[str, int]:
        """Return aggregate vehicle counts overall and per vehicle class."""
        totals: dict[str, int] = {
            "total": len(self.counted_ids),
            "in": len(self.counted_in_ids),
            "out": len(self.counted_out_ids),
            "motorcycle": 0,
            "car": 0,
            "bus": 0,
            "truck": 0,
        }
        for cls_name, stats in self.counts_by_class.items():
            totals[cls_name] = int(stats["total"])
        return totals
