"""Multi-frame temporal voting and sharpest-crop selection per tracked vehicle."""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from src.vn_plate_rules import normalize_vn_plate


@dataclass
class PlateObservation:
    """Single-frame OCR observation associated with a tracked vehicle."""

    clean_text: str
    formatted_text: str
    confidence: float
    sharpness: float
    is_valid: bool
    frame_idx: int
    plate_type: str = "2line"
    vehicle_class: str | None = None


@dataclass
class TrackPlateSummary:
    """Aggregated license plate consensus for a single vehicle track_id."""

    track_id: int
    locked_plate: str
    clean_plate: str
    confidence: float
    votes: int
    total_observations: int
    is_valid: bool
    is_locked: bool
    best_sharpness: float
    best_crop: np.ndarray | None
    first_frame: int
    last_frame: int


class TrackPlateVoter:
    """Aggregates per-frame plate OCR predictions into a stable consensus per track_id."""

    def __init__(
        self,
        min_votes: int = 2,
        valid_bonus: float = 1.5,
        invalid_weight: float = 0.5,
    ) -> None:
        self.min_votes = max(1, int(min_votes))
        self.valid_bonus = float(valid_bonus)
        self.invalid_weight = float(invalid_weight)

        self._observations: dict[int, list[PlateObservation]] = defaultdict(list)
        self._best_crops: dict[int, tuple[float, bool, np.ndarray]] = {}

    def update(
        self,
        track_id: int,
        observation: PlateObservation,
        warped_crop: np.ndarray | None = None,
    ) -> None:
        """Record a new observation and retain the sharpest crop for this track_id."""
        if not observation.clean_text:
            return

        self._observations[track_id].append(observation)

        if warped_crop is not None:
            quality = float(observation.sharpness) * max(float(observation.confidence), 0.1)
            prev = self._best_crops.get(track_id)
            if prev is None:
                self._best_crops[track_id] = (quality, observation.is_valid, warped_crop.copy())
            else:
                prev_quality, prev_valid, _ = prev
                should_replace = (
                    (observation.is_valid and not prev_valid)
                    or (observation.is_valid == prev_valid and quality > prev_quality)
                )
                if should_replace:
                    self._best_crops[track_id] = (quality, observation.is_valid, warped_crop.copy())

    def resolve(self, track_id: int) -> TrackPlateSummary | None:
        """Compute current best / locked plate consensus for a given track_id."""
        obs_list = self._observations.get(track_id)
        if not obs_list:
            return None

        scores: dict[str, float] = defaultdict(float)
        counts: dict[str, int] = defaultdict(int)
        confs: dict[str, list[float]] = defaultdict(list)
        formatted_by_clean: dict[str, str] = {}
        valid_by_clean: dict[str, bool] = {}

        for obs in obs_list:
            weight = self.valid_bonus if obs.is_valid else self.invalid_weight
            sharp_factor = 1.0 + min(max(obs.sharpness, 0.0) / 500.0, 1.0)
            scores[obs.clean_text] += float(obs.confidence) * weight * sharp_factor
            counts[obs.clean_text] += 1
            confs[obs.clean_text].append(float(obs.confidence))
            if obs.clean_text not in formatted_by_clean or obs.is_valid:
                formatted_by_clean[obs.clean_text] = obs.formatted_text
                valid_by_clean[obs.clean_text] = obs.is_valid

        winner = max(scores.keys(), key=lambda k: (scores[k], counts[k]))
        win_votes = counts[winner]
        mean_conf = float(np.mean(confs[winner]))

        best_crop_info = self._best_crops.get(track_id)
        best_crop = best_crop_info[2] if best_crop_info is not None else None
        best_sharp = max(o.sharpness for o in obs_list)

        if (not valid_by_clean[winner] or (win_votes < self.min_votes and len(obs_list) >= 3)):
            pos_summary = self._resolve_position_wise(track_id, obs_list, best_crop, best_sharp)
            if pos_summary is not None:
                return pos_summary

        return TrackPlateSummary(
            track_id=track_id,
            locked_plate=formatted_by_clean[winner],
            clean_plate=winner,
            confidence=mean_conf,
            votes=win_votes,
            total_observations=len(obs_list),
            is_valid=valid_by_clean[winner],
            is_locked=win_votes >= self.min_votes,
            best_sharpness=best_sharp,
            best_crop=best_crop,
            first_frame=obs_list[0].frame_idx,
            last_frame=obs_list[-1].frame_idx,
        )

    def _resolve_position_wise(
        self,
        track_id: int,
        obs_list: list[PlateObservation],
        best_crop: np.ndarray | None,
        best_sharp: float,
    ) -> TrackPlateSummary | None:
        groups: dict[int, list[PlateObservation]] = defaultdict(list)
        for obs in obs_list:
            if len(obs.clean_text) in {7, 8, 9, 10}:
                groups[len(obs.clean_text)].append(obs)

        eligible = [grp for grp in groups.values() if len(grp) >= 3]
        if not eligible:
            return None

        def _group_rank(grp: list[PlateObservation]) -> tuple[int, float]:
            weight_sum = sum(
                float(o.confidence) * (1.0 + min(max(o.sharpness, 0.0) / 500.0, 1.0))
                for o in grp
            )
            return (len(grp), weight_sum)

        best_group = max(eligible, key=_group_rank)
        target_len = len(best_group[0].clean_text)

        reconstructed: list[str] = []
        for pos in range(target_len):
            char_scores: dict[str, float] = defaultdict(float)
            for obs in best_group:
                sharp_factor = 1.0 + min(max(obs.sharpness, 0.0) / 500.0, 1.0)
                char_scores[obs.clean_text[pos]] += float(obs.confidence) * sharp_factor
            best_ch = max(char_scores.keys(), key=lambda c: char_scores[c])
            reconstructed.append(best_ch)

        raw_consensus = "".join(reconstructed)
        maj_plate_type = Counter(o.plate_type for o in best_group).most_common(1)[0][0]
        veh_classes = [o.vehicle_class for o in best_group if o.vehicle_class]
        maj_veh_class = Counter(veh_classes).most_common(1)[0][0] if veh_classes else None

        norm = normalize_vn_plate(
            raw_consensus,
            plate_type=maj_plate_type,
            vehicle_class=maj_veh_class,
        )
        if not norm.is_valid:
            return None

        return TrackPlateSummary(
            track_id=track_id,
            locked_plate=norm.formatted_text,
            clean_plate=norm.clean_text,
            confidence=float(np.mean([o.confidence for o in best_group])),
            votes=len(best_group),
            total_observations=len(obs_list),
            is_valid=True,
            is_locked=len(best_group) >= self.min_votes,
            best_sharpness=best_sharp,
            best_crop=best_crop,
            first_frame=obs_list[0].frame_idx,
            last_frame=obs_list[-1].frame_idx,
        )

    def should_skip_ocr(self, track_id: int, lock_votes: int = 8, min_conf: float = 0.85) -> bool:
        """Return True if track_id already reached high-confidence valid consensus and has a saved crop."""
        if lock_votes <= 0 or track_id not in self._best_crops:
            return False
        summary = self.resolve(track_id)
        if summary is None:
            return False
        return summary.is_valid and summary.votes >= lock_votes and summary.confidence >= min_conf

    def get_all_summaries(self) -> dict[int, TrackPlateSummary]:
        """Return resolved summaries for all seen vehicle track_ids."""
        result: dict[int, TrackPlateSummary] = {}
        for tid in sorted(self._observations.keys()):
            summary = self.resolve(tid)
            if summary is not None:
                result[tid] = summary
        return result
