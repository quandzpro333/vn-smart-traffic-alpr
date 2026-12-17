"""Smart parking lot business logic, unified plate IDs, fee calculation, and barrier status."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field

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


def parse_plate_list(raw_text: str) -> set[str]:
    """Parse newline- or comma-separated plate strings into normalized lookup keys."""
    tokens = re.split(r"[\n,;]+", str(raw_text or ""))
    return {key for tok in tokens if (key := normalize_plate_key(tok))}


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


@dataclass
class ParkingConfig:
    """Configuration for smart parking capacity, fees, and plate lists."""

    capacity_motorcycle: int = 50
    capacity_car: int = 20
    fee_motorcycle_vnd: int = 5000
    fee_car_vnd: int = 30000
    monthly_pass_plates: set[str] = field(default_factory=set)
    blacklist_plates: set[str] = field(default_factory=set)
    merge_window_sec: float = 15.0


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


def evaluate_plate_gate(
    plate_text: str,
    is_valid_vn: bool,
    vehicle_type: str,
    direction: str,
    config: ParkingConfig,
    duration_sec: float | None = None,
    sharpness: float | None = None,
    min_sharpness: float = 0.0,
) -> dict:
    """Decide ticket category, fee in VND, and barrier status from plate recognition alone."""
    if sharpness is not None and min_sharpness > 0.0 and float(sharpness) < float(min_sharpness):
        return {
            "ticket_type": "Mờ biển",
            "fee_vnd": 0,
            "barrier_open": False,
            "barrier_status": "🔴 KHÓA BARIE (Biển quá mờ)",
        }

    key = normalize_plate_key(plate_text)
    if not is_valid_vn or not key:
        return {
            "ticket_type": "Chưa rõ",
            "fee_vnd": 0,
            "barrier_open": False,
            "barrier_status": "🔴 KHÓA BARIE (Chưa đọc rõ biển)",
        }

    if key in config.blacklist_plates:
        return {
            "ticket_type": "Cảnh báo",
            "fee_vnd": 0,
            "barrier_open": False,
            "barrier_status": "🔴 KHÓA BARIE (Cảnh báo)",
        }

    if key in config.monthly_pass_plates:
        if direction == "IN":
            status = "🟢 MỞ BARIE (Vé tháng - Vào)"
        elif direction == "OUT":
            status = "🟢 MỞ BARIE (Vé tháng - Ra)"
        else:
            status = "🟢 MỞ BARIE (Vé tháng)"
        return {
            "ticket_type": "Vé tháng",
            "fee_vnd": 0,
            "barrier_open": True,
            "barrier_status": status,
        }

    unit_fee = config.fee_motorcycle_vnd if vehicle_type == "motorcycle" else config.fee_car_vnd
    blocks = max(1, math.ceil(duration_sec / 3600.0)) if (duration_sec is not None and duration_sec > 0.0) else 1
    calc_fee = int(unit_fee) * blocks

    if direction == "IN":
        return {
            "ticket_type": "Vé lượt",
            "fee_vnd": 0,
            "barrier_open": True,
            "barrier_status": "🟢 MỞ BARIE (Vào bãi)",
        }
    if direction == "OUT":
        return {
            "ticket_type": "Vé lượt",
            "fee_vnd": calc_fee,
            "barrier_open": True,
            "barrier_status": f"🟢 MỞ BARIE (Thu {calc_fee:,} đ)",
        }
    return {
        "ticket_type": "Vé lượt",
        "fee_vnd": 0,
        "barrier_open": False,
        "barrier_status": "🟡 Chờ qua vạch cổng",
    }


def _event_time(rec: dict) -> float:
    crossed = rec.get("crossed_at_sec")
    if crossed is not None and crossed != "":
        try:
            val = float(crossed)
            if not math.isnan(val):
                return val
        except (TypeError, ValueError):
            pass
    try:
        return float(rec.get("first_seen_sec") or 0.0)
    except (TypeError, ValueError):
        return 0.0


def _quality_score(rec: dict) -> tuple[bool, float]:
    has_crop = bool(rec.get("crop_path"))
    sharp = float(rec.get("sharpness") or 0.0)
    conf = max(float(rec.get("confidence") or 0.0), 0.1)
    return (has_crop, sharp * conf)


class ParkingManager:
    """Consolidates fragmented track records into unified plate events and parking metrics."""

    def __init__(self, config: ParkingConfig | None = None) -> None:
        self.config = config or ParkingConfig()

    def consolidate_records(
        self,
        raw_records: list[dict],
        registry: PlateIdentityRegistry,
        class_directions: dict[str, dict[str, int]],
        totals: dict[str, int],
        min_votes: int = 2,
    ) -> tuple[list[dict], list[dict], dict]:
        """Group valid plates under unified IDs, merge fragmented tracks, and compute gate/occupancy stats."""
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

        parking_records: list[dict] = []

        for clean_plate, items in valid_by_plate.items():
            vehicle_id = registry.assign(clean_plate)
            items_sorted = sorted(items, key=lambda r: (r["_event_time"], int(r.get("track_id", 0))))

            clusters: list[dict] = []
            for curr in items_sorted:
                if not clusters:
                    clusters.append(
                        {
                            "rep": curr,
                            "direction": curr.get("direction", "-"),
                            "crossed_at_sec": curr.get("crossed_at_sec"),
                            "first_seen_sec": float(curr.get("first_seen_sec") or 0.0),
                            "event_time_sec": curr["_event_time"],
                            "votes": int(curr.get("votes") or 0),
                            "max_conf": float(curr.get("confidence") or 0.0),
                            "track_ids": [int(curr.get("track_id", 0))],
                        }
                    )
                    continue

                prev = clusters[-1]
                prev_dir = prev["direction"]
                curr_dir = curr.get("direction", "-")
                same_window = abs(curr["_event_time"] - prev["event_time_sec"]) <= self.config.merge_window_sec
                should_merge = (
                    prev_dir == "-"
                    or curr_dir == "-"
                    or (prev_dir == curr_dir and same_window)
                )

                if should_merge:
                    if prev_dir == "-" and curr_dir != "-":
                        prev["direction"] = curr_dir
                        prev["crossed_at_sec"] = curr.get("crossed_at_sec")
                        prev["event_time_sec"] = curr["_event_time"]
                    elif prev_dir == curr_dir and curr_dir != "-" and prev["crossed_at_sec"] is None:
                        prev["crossed_at_sec"] = curr.get("crossed_at_sec")

                    prev["first_seen_sec"] = min(prev["first_seen_sec"], float(curr.get("first_seen_sec") or 0.0))
                    prev["votes"] += int(curr.get("votes") or 0)
                    prev["max_conf"] = max(prev["max_conf"], float(curr.get("confidence") or 0.0))
                    tid = int(curr.get("track_id", 0))
                    if tid not in prev["track_ids"]:
                        prev["track_ids"].append(tid)
                    if _quality_score(curr) > _quality_score(prev["rep"]):
                        prev["rep"] = curr
                else:
                    clusters.append(
                        {
                            "rep": curr,
                            "direction": curr_dir,
                            "crossed_at_sec": curr.get("crossed_at_sec"),
                            "first_seen_sec": float(curr.get("first_seen_sec") or 0.0),
                            "event_time_sec": curr["_event_time"],
                            "votes": int(curr.get("votes") or 0),
                            "max_conf": float(curr.get("confidence") or 0.0),
                            "track_ids": [int(curr.get("track_id", 0))],
                        }
                    )

            last_in_time: float | None = None
            for cl in clusters:
                direction = cl["direction"]
                ev_time = cl["event_time_sec"]
                duration_sec: float | None = None
                if direction == "IN":
                    last_in_time = ev_time
                elif direction == "OUT" and last_in_time is not None and ev_time > last_in_time:
                    duration_sec = round(ev_time - last_in_time, 2)

                rep = cl["rep"]
                plate_text = str(rep.get("plate_text") or clean_plate)
                veh_type = str(rep.get("vehicle_type") or "motorcycle")
                gate = evaluate_plate_gate(
                    plate_text=plate_text,
                    is_valid_vn=True,
                    vehicle_type=veh_type,
                    direction=direction,
                    config=self.config,
                    duration_sec=duration_sec,
                    sharpness=float(rep.get("sharpness") or 0.0),
                )

                parking_records.append(
                    {
                        "vehicle_id": vehicle_id,
                        "plate_text": plate_text,
                        "clean_plate": clean_plate,
                        "vehicle_type": veh_type,
                        "vehicle_type_vi": translate_vehicle_type(veh_type),
                        "direction": direction,
                        "event_time_sec": round(ev_time, 2),
                        "crossed_at_sec": cl["crossed_at_sec"],
                        "duration_sec": duration_sec,
                        "ticket_type": gate["ticket_type"],
                        "fee_vnd": gate["fee_vnd"],
                        "barrier_open": gate["barrier_open"],
                        "barrier_status": gate["barrier_status"],
                        "track_id": cl["track_ids"][0],
                        "track_ids": ", ".join(str(x) for x in cl["track_ids"]),
                        "votes": cl["votes"],
                        "confidence": round(cl["max_conf"], 3),
                        "sharpness": round(float(rep.get("sharpness") or 0.0), 1),
                        "crop_path": str(rep.get("crop_path") or ""),
                        "is_valid_vn": True,
                    }
                )

        parking_records.sort(key=lambda r: (float(r["event_time_sec"]), r["vehicle_id"]))

        moto_in = int(class_directions.get("motorcycle", {}).get("in", 0))
        moto_out = int(class_directions.get("motorcycle", {}).get("out", 0))
        parked_moto = max(0, moto_in - moto_out)
        free_moto = max(0, self.config.capacity_motorcycle - parked_moto)

        car_in = sum(int(class_directions.get(c, {}).get("in", 0)) for c in ("car", "bus", "truck"))
        car_out = sum(int(class_directions.get(c, {}).get("out", 0)) for c in ("car", "bus", "truck"))
        parked_car = max(0, car_in - car_out)
        free_car = max(0, self.config.capacity_car - parked_car)

        parking_stats = {
            "total_crossings": int(totals.get("total", 0)),
            "in_count": int(totals.get("in", 0)),
            "out_count": int(totals.get("out", 0)),
            "moto_in": moto_in,
            "moto_out": moto_out,
            "parked_moto": parked_moto,
            "free_moto": free_moto,
            "capacity_motorcycle": int(self.config.capacity_motorcycle),
            "car_in": car_in,
            "car_out": car_out,
            "parked_car": parked_car,
            "free_car": free_car,
            "capacity_car": int(self.config.capacity_car),
            "recognized_unique_plates": len({r["clean_plate"] for r in parking_records}),
            "recognized_events": len(parking_records),
            "total_revenue_vnd": sum(int(r["fee_vnd"]) for r in parking_records),
            "monthly_count": sum(1 for r in parking_records if r["ticket_type"] == "Vé tháng"),
            "blacklist_count": sum(1 for r in parking_records if r["ticket_type"] == "Cảnh báo"),
            "unrecognized_count": len(unrecognized_records),
        }

        return parking_records, unrecognized_records, parking_stats
