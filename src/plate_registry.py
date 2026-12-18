"""Pure Vietnamese license plate normalization, translation, and unified ID consolidation."""

from __future__ import annotations

import math
import re

VEHICLE_TYPE_VI: dict[str, str] = {
    "motorcycle": "Xe máy",
    "car": "Ô tô",
    "bus": "Xe buýt",
    "truck": "Xe tải",
}

PLATE_TYPE_VI: dict[str, str] = {
    "1line": "Biển 1 dòng",
    "2line": "Biển 2 dòng",
}


def normalize_plate_key(text: str) -> str:
    """Strip non-alphanumeric characters and uppercase for consistent plate matching."""
    return re.sub(r"[^A-Z0-9]", "", str(text or "").upper())


def translate_vehicle_type(vehicle_type: str | None) -> str:
    """Convert internal vehicle class name to concise Vietnamese label."""
    if not vehicle_type:
        return "Phương tiện"
    return VEHICLE_TYPE_VI.get(vehicle_type.lower(), str(vehicle_type))


def translate_plate_type(plate_type: str | None) -> str:
    """Convert internal plate layout label ('1line'/'2line') to Vietnamese."""
    if not plate_type:
        return "Biển số"
    return PLATE_TYPE_VI.get(plate_type.lower(), str(plate_type))


class PlateIdentityRegistry:
    """Assigns a deterministic unified ID (XE-01, XE-02, ...) per unique valid plate."""

    def __init__(self) -> None:
        self._plate_to_id: dict[str, str] = {}
        self._next_idx = 1

    def assign(self, clean_plate: str) -> str:
        """Return existing unified ID for clean_plate or create the next XE-XX ID."""
        key = normalize_plate_key(clean_plate)
        if not key:
            return ""
        existing = self._plate_to_id.get(key)
        if existing is not None:
            return existing
        vid = f"XE-{self._next_idx:02d}"
        self._plate_to_id[key] = vid
        self._next_idx += 1
        return vid

    def get(self, clean_plate: str) -> str | None:
        """Look up existing unified ID without mutating the registry."""
        key = normalize_plate_key(clean_plate)
        if not key:
            return None
        return self._plate_to_id.get(key)

    def __len__(self) -> int:
        return len(self._plate_to_id)


def _event_time(rec: dict) -> float:
    for key in ("first_seen_sec", "event_time_sec", "crossed_at_sec"):
        val_raw = rec.get(key)
        if val_raw is not None and val_raw != "":
            try:
                val = float(val_raw)
                if not math.isnan(val):
                    return val
            except (TypeError, ValueError):
                pass
    return 0.0


def _quality_score(rec: dict) -> tuple[bool, float]:
    has_crop = bool(rec.get("crop_path"))
    sharp = float(rec.get("sharpness") or 0.0)
    conf = max(float(rec.get("confidence") or 0.0), 0.1)
    return (has_crop, sharp * conf)


def consolidate_plate_records(
    raw_records: list[dict],
    registry: PlateIdentityRegistry,
    min_votes: int = 2,
) -> tuple[list[dict], list[dict]]:
    """Merge tracked detections sharing the same valid VN plate under one unified vehicle_id."""
    valid_by_plate: dict[str, list[dict]] = {}
    unrecognized_records: list[dict] = []

    for rec in raw_records:
        clean_plate = normalize_plate_key(rec.get("clean_plate") or rec.get("plate_text", ""))
        votes = int(rec.get("votes") or 0)
        conf = float(rec.get("confidence") or 0.0)
        is_valid = bool(rec.get("is_valid_vn"))

        is_accepted = is_valid and bool(clean_plate) and (
            votes >= min_votes or (votes >= 1 and conf >= 0.72)
        )
        if not is_accepted:
            unrecognized_records.append(
                {
                    **rec,
                    "clean_plate": clean_plate,
                    "vehicle_id": f"UNK-{rec.get('track_id', 0)}",
                    "vehicle_type_vi": translate_vehicle_type(rec.get("vehicle_type")),
                    "event_time_sec": round(_event_time(rec), 2),
                }
            )
            continue

        enriched = {**rec, "clean_plate": clean_plate, "_event_time": _event_time(rec)}
        valid_by_plate.setdefault(clean_plate, []).append(enriched)

    recognized_records: list[dict] = []
    for clean_plate, items in valid_by_plate.items():
        vehicle_id = registry.assign(clean_plate)
        items_sorted = sorted(items, key=lambda r: (r["_event_time"], int(r.get("track_id", 0))))

        best_rep = max(items_sorted, key=_quality_score)
        earliest_time = min(item["_event_time"] for item in items_sorted)
        total_votes = sum(int(item.get("votes") or 0) for item in items_sorted)
        max_conf = max(float(item.get("confidence") or 0.0) for item in items_sorted)

        track_ids: list[int] = []
        for item in items_sorted:
            tid = int(item.get("track_id", 0))
            if tid not in track_ids:
                track_ids.append(tid)

        veh_type = str(best_rep.get("vehicle_type") or "motorcycle")
        recognized_records.append(
            {
                "vehicle_id": vehicle_id,
                "plate_text": str(best_rep.get("plate_text") or clean_plate),
                "clean_plate": clean_plate,
                "vehicle_type": veh_type,
                "vehicle_type_vi": translate_vehicle_type(veh_type),
                "event_time_sec": round(earliest_time, 2),
                "votes": total_votes,
                "confidence": round(max_conf, 3),
                "sharpness": round(float(best_rep.get("sharpness") or 0.0), 1),
                "track_id": track_ids[0],
                "track_ids": ", ".join(str(x) for x in track_ids),
                "crop_path": str(best_rep.get("crop_path") or ""),
                "is_valid_vn": True,
            }
        )

    recognized_records.sort(key=lambda r: (float(r["event_time_sec"]), r["vehicle_id"]))
    return recognized_records, unrecognized_records
