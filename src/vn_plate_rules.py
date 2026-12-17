"""Vietnamese license plate format validation, confusion repair, and canonical formatting."""

from __future__ import annotations

import re
from dataclasses import dataclass

# Character confusion mappings for Vietnamese stamped license plate fonts
TO_DIGIT: dict[str, str] = {
    "O": "0",
    "D": "0",
    "Q": "0",
    "I": "1",
    "L": "1",
    "J": "1",
    "Z": "2",
    "A": "4",
    "S": "5",
    "G": "6",
    "T": "7",
    "B": "8",
}

TO_LETTER: dict[str, str] = {
    "0": "D",
    "1": "I",
    "2": "Z",
    "4": "A",
    "5": "S",
    "6": "G",
    "8": "B",
}

# Unused 2-digit province codes in Vietnam (11..99 excluding unused entries)
UNUSED_PROVINCE_CODES: set[int] = {13, 42, 44, 45, 46, 87, 91, 96}

_RE_CAR_5 = re.compile(r"^([1-9]\d)([A-Z])(\d{5})$")
_RE_CAR_4 = re.compile(r"^([1-9]\d)([A-Z])(\d{4})$")
_RE_MOTO_5 = re.compile(r"^([1-9]\d)([A-Z][A-Z0-9])(\d{5})$")
_RE_MOTO_4 = re.compile(r"^([1-9]\d)([A-Z][A-Z0-9])(\d{4})$")


@dataclass
class NormalizedPlate:
    """Structured result of Vietnamese license plate post-processing."""

    raw_text: str
    clean_text: str
    formatted_text: str
    is_valid: bool
    category: str


def _alnum_upper(text: str) -> str:
    return re.sub(r"[^A-Z0-9]", "", text.upper())


def is_valid_vn_province(code: str) -> bool:
    """Check whether a 2-character province prefix is valid in Vietnam."""
    if len(code) != 2 or not code.isdigit():
        return False
    val = int(code)
    return 11 <= val <= 99 and val not in UNUSED_PROVINCE_CODES


def _fix_digits(chars: list[str], indices: list[int]) -> None:
    for idx in indices:
        ch = chars[idx]
        if not ch.isdigit() and ch in TO_DIGIT:
            chars[idx] = TO_DIGIT[ch]


def _fix_letters(chars: list[str], indices: list[int]) -> None:
    for idx in indices:
        ch = chars[idx]
        if not ch.isalpha() and ch in TO_LETTER:
            chars[idx] = TO_LETTER[ch]


def _is_motorbike_8char(
    chars: list[str],
    top_clean: str,
    bottom_clean: str,
    vehicle_class: str | None,
) -> bool:
    """Disambiguate 8-char plates between Car 5-digit (30A12345) and Motorbike 4-digit (29B11234)."""
    if top_clean and bottom_clean:
        if len(top_clean) == 4 and len(bottom_clean) == 4:
            return True
        if len(top_clean) == 3 and len(bottom_clean) == 5:
            return False

    if vehicle_class == "motorcycle":
        return True
    if vehicle_class in {"car", "bus", "truck"}:
        return False

    # No explicit context: if 4th character is clearly a letter not commonly used as digit confusion,
    # e.g. '29AA1234' -> treat as motorbike 2-letter series; otherwise default to car 5-digit.
    if len(chars) == 8 and chars[3].isalpha() and chars[3] not in {"O", "I", "Z", "S", "B"}:
        return True
    return False


def normalize_vn_plate(
    raw_text: str,
    plate_type: str | None = None,
    top_line: str | None = None,
    bottom_line: str | None = None,
    vehicle_class: str | None = None,
) -> NormalizedPlate:
    """Repair common OCR confusions and validate against Vietnamese license plate rules."""
    cleaned = _alnum_upper(raw_text)
    top_clean = _alnum_upper(top_line) if top_line else ""
    bottom_clean = _alnum_upper(bottom_line) if bottom_line else ""

    if len(cleaned) == 9:
        chars = list(cleaned)
        _fix_digits(chars, [0, 1, 4, 5, 6, 7, 8])
        _fix_letters(chars, [2])
        candidate = "".join(chars)
        m = _RE_MOTO_5.match(candidate)
        if m and is_valid_vn_province(m.group(1)):
            prov, series, num = m.groups()
            return NormalizedPlate(
                raw_text=raw_text,
                clean_text=candidate,
                formatted_text=f"{prov}{series}-{num[:3]}.{num[3:]}",
                is_valid=True,
                category="motorbike_5digit",
            )
        return NormalizedPlate(raw_text, candidate, candidate, False, "unknown")

    if len(cleaned) == 8:
        chars = list(cleaned)
        if _is_motorbike_8char(chars, top_clean, bottom_clean, vehicle_class):
            _fix_digits(chars, [0, 1, 4, 5, 6, 7])
            _fix_letters(chars, [2])
            candidate = "".join(chars)
            m = _RE_MOTO_4.match(candidate)
            if m and is_valid_vn_province(m.group(1)):
                prov, series, num = m.groups()
                return NormalizedPlate(
                    raw_text=raw_text,
                    clean_text=candidate,
                    formatted_text=f"{prov}{series}-{num}",
                    is_valid=True,
                    category="motorbike_4digit",
                )
        else:
            _fix_digits(chars, [0, 1, 3, 4, 5, 6, 7])
            _fix_letters(chars, [2])
            candidate = "".join(chars)
            m = _RE_CAR_5.match(candidate)
            if m and is_valid_vn_province(m.group(1)):
                prov, series, num = m.groups()
                return NormalizedPlate(
                    raw_text=raw_text,
                    clean_text=candidate,
                    formatted_text=f"{prov}{series}-{num[:3]}.{num[3:]}",
                    is_valid=True,
                    category="car_5digit",
                )
        return NormalizedPlate(raw_text, "".join(chars), "".join(chars), False, "unknown")

    if len(cleaned) == 7:
        chars = list(cleaned)
        _fix_digits(chars, [0, 1, 3, 4, 5, 6])
        _fix_letters(chars, [2])
        candidate = "".join(chars)
        m = _RE_CAR_4.match(candidate)
        if m and is_valid_vn_province(m.group(1)):
            prov, series, num = m.groups()
            return NormalizedPlate(
                raw_text=raw_text,
                clean_text=candidate,
                formatted_text=f"{prov}{series}-{num}",
                is_valid=True,
                category="car_4digit",
            )
        return NormalizedPlate(raw_text, candidate, candidate, False, "unknown")

    return NormalizedPlate(raw_text, cleaned, cleaned, False, "unknown")
