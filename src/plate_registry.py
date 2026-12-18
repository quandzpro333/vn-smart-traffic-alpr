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
    min_track_hits: int = 1,
    min_vehicle_area: float = 0.0,
) -> tuple[list[dict], list[dict]]:
    """Merge tracked detections sharing the same valid VN plate under one unified vehicle_id."""
    valid_by_plate: dict[str, list[dict]] = {}
    raw_unrecognized: list[dict] = []

    for rec in raw_records:
        clean_plate = normalize_plate_key(rec.get("clean_plate") or rec.get("plate_text", ""))
        votes = int(rec.get("votes") or 0)
        conf = float(rec.get("confidence") or 0.0)
        is_valid = bool(rec.get("is_valid_vn"))

        is_accepted = is_valid and bool(clean_plate) and (
            votes >= min_votes or (votes >= 1 and conf >= 0.72)
        )
        if not is_accepted:
            if "hits" in rec and min_track_hits > 1 and int(rec.get("hits") or 0) < min_track_hits:
                continue
            if "max_area" in rec and min_vehicle_area > 0.0 and float(rec.get("max_area") or 0.0) < min_vehicle_area:
                continue
            raw_unrecognized.append(
                {
                    **rec,
                    "clean_plate": clean_plate,
                    "vehicle_type_vi": translate_vehicle_type(rec.get("vehicle_type")),
                    "event_time_sec": round(_event_time(rec), 2),
                    "_event_time": _event_time(rec),
                }
            )
            continue

        enriched = {**rec, "clean_plate": clean_plate, "_event_time": _event_time(rec)}
        valid_by_plate.setdefault(clean_plate, []).append(enriched)

    raw_unrecognized.sort(key=lambda r: (r["_event_time"], int(r.get("track_id", 0))))
    unrecognized_records: list[dict] = []
    for idx, rec in enumerate(raw_unrecognized, start=1):
        cleaned = {k: v for k, v in rec.items() if k != "_event_time"}
        cleaned["vehicle_id"] = f"UNK-{idx:02d}"
        unrecognized_records.append(cleaned)

    sorted_plate_groups = sorted(
        valid_by_plate.items(),
        key=lambda kv: (
            min(item["_event_time"] for item in kv[1]),
            min(int(item.get("track_id", 0)) for item in kv[1]),
        ),
    )

    recognized_records: list[dict] = []
    for clean_plate, items in sorted_plate_groups:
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


def compute_tracked_counts(
    recognized_records: list[dict],
    unrecognized_records: list[dict],
) -> dict[str, int]:
    """Compute unique vehicle counts from consolidated recognized and surviving unrecognized records."""
    all_unique = list(recognized_records) + list(unrecognized_records)
    return {
        "total": len(all_unique),
        "motorcycle": sum(1 for r in all_unique if r.get("vehicle_type") == "motorcycle"),
        "car": sum(1 for r in all_unique if r.get("vehicle_type") == "car"),
        "bus": sum(1 for r in all_unique if r.get("vehicle_type") == "bus"),
        "truck": sum(1 for r in all_unique if r.get("vehicle_type") == "truck"),
    }
