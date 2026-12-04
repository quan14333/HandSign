"""High-level semantic, quality, form, and feedback evaluation."""

from __future__ import annotations

import json
import io
import hashlib
import importlib.metadata
import os
import marshal
import unicodedata
import zipfile
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
from threading import Lock
from typing import Any

import numpy as np

from .landmarks import (
    DEFAULT_REQUIRED_REGIONS,
    REGIONS,
    LandmarkSequence,
    calculate_dtw,
    infer_required_regions,
    largest_error_segment,
    load_landmark_sequence,
    region_distances_on_path,
    tracking_report,
    validate_landmarks,
)
from .paths import CALIBRATION_PATH, PROJECT_ROOT, REFERENCE_ARCHIVE, resolve_project_path
from .face_metadata import face_requirement
from . import landmarks as landmark_ops


DEFAULT_CALIBRATION_PATH = CALIBRATION_PATH
DEFAULT_VALIDATION_PATH = PROJECT_ROOT / "artifacts/user_validation_calibration.json"
REGION_PASS_SCORE = 80.0
_distribution_lock = Lock()
_distribution_cache: OrderedDict[tuple[Any, ...], np.ndarray] = OrderedDict()
_DISTRIBUTION_CACHE_LIMIT = 64
_distribution_hits = 0
_distribution_misses = 0


def _dtw_protocol_fingerprint() -> bytes:
    """Invalidate process cache when preprocessing or DTW semantics change."""

    digest = hashlib.sha256()
    digest.update(b"handsign-reference-dtw-v2")
    digest.update(importlib.metadata.version("fastdtw").encode("ascii"))
    digest.update(np.__version__.encode("ascii"))
    for function in (landmark_ops.validate_landmarks,
                     landmark_ops.zscore_normalize_sequence,
                     landmark_ops.load_landmark_sequence,
                     landmark_ops.region_indices,
                     landmark_ops.flatten,
                     landmark_ops.frame_distance,
                     landmark_ops.calculate_dtw):
        digest.update(marshal.dumps(function.__code__))
        digest.update(repr(function.__defaults__).encode("utf-8"))
    digest.update(repr(landmark_ops.LANDMARK_SHAPE).encode("ascii"))
    for region, indices in landmark_ops.REGIONS.items():
        digest.update(region.encode("utf-8"))
        digest.update(np.asarray(indices).tobytes())
    # fastdtw is normally a compiled function. Version guards deployments;
    # identity also guards replacement within this process during a hot reload.
    digest.update(str(id(landmark_ops.fastdtw)).encode("ascii"))
    # Profilers wrap this evaluator binding on every request. Fingerprint code
    # only for a real implementation; a new MagicMock must not bust the cache.
    if hasattr(calculate_dtw, "__code__"):
        digest.update(marshal.dumps(calculate_dtw.__code__))
    return digest.digest()


def reference_cache_stats() -> dict[str, int]:
    """Process-local cache counters for profiling and acceptance only."""

    with _distribution_lock:
        return {"hits": _distribution_hits, "misses": _distribution_misses,
                "entries": len(_distribution_cache)}
REGION_NAMES = {"left_hand": "Tay trái", "right_hand": "Tay phải", "face": "Khuôn mặt"}


def region_assessment(score: float) -> str:
    if score >= REGION_PASS_SCORE:
        return "Đạt"
    return "Cần cải thiện" if score >= 70 else "Cần luyện thêm"


def _probability(value: Any) -> float | None:
    """Reject missing/malformed model output without leaking NaN into JSON."""

    if value is None or isinstance(value, (bool, str, bytes)):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return number if np.isfinite(number) and 0 <= number <= 1 else None


def canonical_label(value: str) -> str:
    return " ".join(unicodedata.normalize("NFC", value).casefold().split())


@dataclass(frozen=True)
class EvaluationResult:
    """Serializable result returned by :class:`SignEvaluator`."""

    payload: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return self.payload

    @property
    def score(self) -> float | None:
        return self.payload.get("form", {}).get("score")


class SignEvaluator:
    """Evaluate a learner recording against one requested sign label."""

    def __init__(
        self,
        calibration_path: str | Path = DEFAULT_CALIBRATION_PATH,
        reference_root: str | Path | None = None,
        validation_path: str | Path = DEFAULT_VALIDATION_PATH,
    ) -> None:
        calibration_path = Path(calibration_path)
        if not calibration_path.is_file():
            raise FileNotFoundError(
                f"Calibration file not found: {calibration_path}. "
                "Run build_calibration.py first."
            )
        with calibration_path.open("r", encoding="utf-8") as calibration_file:
            self.calibration = json.load(calibration_file)
        self._calibration_digest = hashlib.sha256(calibration_path.read_bytes()).hexdigest().encode("ascii")
        if self.calibration.get("format_version") != 3:
            raise ValueError(
                "Calibration format 3 with precomputed regional thresholds is required. "
                "Run python build_calibration.py to rebuild calibration data."
            )
        configured_root = resolve_project_path(self.calibration["reference_root"])
        self.reference_root = Path(reference_root) if reference_root else configured_root
        self.reference_archive = (
            REFERENCE_ARCHIVE if reference_root is None
            and calibration_path.resolve() == DEFAULT_CALIBRATION_PATH.resolve() else None
        )
        self._label_lookup = {
            canonical_label(label): label for label in self.calibration["labels"]
        }
        validation_path = Path(validation_path)
        if validation_path.is_file():
            with validation_path.open("r", encoding="utf-8") as validation_file:
                validation = json.load(validation_file)
            self.validation_labels = validation.get("labels", {})
        else:
            self.validation_labels = {}
        self._validation_lookup = {
            canonical_label(label): details for label, details in self.validation_labels.items()
        }
        self._active_distribution_cache: dict[
            tuple[str, tuple[str, ...]], np.ndarray
        ] = {}

    def available_labels(self) -> list[str]:
        return sorted(self.calibration["labels"])

    def _resolve_label(self, label: str) -> str:
        resolved = self._label_lookup.get(canonical_label(label))
        if resolved is None:
            raise ValueError(
                f"Unknown label '{label}'. Use one of the calibrated reference labels."
            )
        return resolved

    def _load_references(self, label: str) -> list[tuple[str, LandmarkSequence]]:
        details = self.calibration["labels"][label]
        label_dir = self.reference_root / label
        references: list[tuple[str, LandmarkSequence]] = []
        archive = self.reference_archive
        # A fresh clone has the compact reference pack, without the video dataset.
        if archive is not None and archive.is_file() and not label_dir.is_dir():
            with zipfile.ZipFile(archive) as packed:
                if packed.comment != self._calibration_digest:
                    raise ValueError("Reference pack does not match calibration. Rebuild with scripts/package_references.py.")
                for filename in details["reference_files"]:
                    name = f"{label}/{filename}"
                    try:
                        data = np.load(io.BytesIO(packed.read(name)), allow_pickle=False)
                    except KeyError as error:
                        raise ValueError(f"Reference pack is missing {name}. Rebuild with scripts/package_references.py.") from error
                    references.append((filename, LandmarkSequence(
                        validate_landmarks(data, name), source=f"{archive}!/{name}",
                    )))
            if not references:
                raise ValueError(f"No valid references remain for label '{label}'.")
            return references
        for filename in details["reference_files"]:
            path = label_dir / filename
            if not path.is_file():
                raise FileNotFoundError(
                    f"Reference '{path}' is missing. Rebuild the calibration file."
                )
            references.append((filename, load_landmark_sequence(path)))
        if not references:
            raise ValueError(f"No valid references remain for label '{label}'.")
        return references

    def _region_thresholds(
        self, label: str, required_regions: tuple[str, ...]
    ) -> dict[str, Any]:
        """Read persisted limits; reference-reference DTW belongs in the builder."""

        details = self.calibration["labels"][label]
        rebuild_message = (
            f"Invalid or missing precomputed regional thresholds for '{label}'. "
            "Run python build_calibration.py to rebuild calibration data."
        )
        required_fields = {"required_regions", "region_thresholds", "region_threshold_sample_count"}
        if not required_fields <= details.keys():
            raise ValueError(rebuild_message)
        thresholds = details["region_thresholds"]
        sample_count = details["region_threshold_sample_count"]
        if type(sample_count) is not int or sample_count < 0:
            raise ValueError(rebuild_message)
        if thresholds is None:
            if sample_count >= 3:
                raise ValueError(rebuild_message)
        elif (
            sample_count < 3
            or not isinstance(thresholds, dict)
            or set(thresholds) != set(required_regions)
            or any(
                type(value) not in (int, float) or not np.isfinite(value) or value < 0
                for value in thresholds.values()
            )
        ):
            raise ValueError(rebuild_message)
        return {"thresholds": thresholds, "sample_count": sample_count}

    def _required_regions(
        self, label: str, references: list[tuple[str, LandmarkSequence]]
    ) -> tuple[tuple[str, ...], dict[str, float]]:
        """Use an explicit label config when present, otherwise infer hand use."""

        configured = self.calibration["labels"][label].get("required_regions")
        arrays = [reference.landmarks for _, reference in references]
        inferred, presence = infer_required_regions(arrays)
        if configured is None:
            return inferred, presence
        required = tuple(str(region) for region in configured)
        unknown = [region for region in required if region not in REGIONS]
        if unknown or not required:
            raise ValueError(
                f"Invalid required_regions for '{label}': {configured}"
            )
        return required, presence

    def _reference_distribution(
        self,
        label: str,
        references: list[tuple[str, LandmarkSequence]],
        required_regions: tuple[str, ...],
        top_k: int,
    ) -> np.ndarray:
        """Build a leave-one-out distribution using the same active-region DTW."""

        if required_regions == DEFAULT_REQUIRED_REGIONS:
            return np.asarray(
                self.calibration["labels"][label]["loo_top_k_distances"], dtype=float
            )
        cache_key = (label, required_regions, top_k)
        fingerprint = None
        protocol = None
        if os.environ.get("HANDSIGN_CACHE_REFERENCE_DTW") == "1":
            fingerprint = tuple(
                (name, sequence.landmarks.shape, sequence.landmarks.dtype.str,
                 hashlib.sha256(sequence.landmarks.tobytes()).digest())
                for name, sequence in references
            )
            protocol = _dtw_protocol_fingerprint()
            # An evaluator can also be reused after references or config change.
            cache_key = (label, required_regions, top_k, protocol,
                         self._calibration_digest, fingerprint)
        cached = self._active_distribution_cache.get(cache_key)
        if cached is not None:
            return cached

        # Include every reference's content; directory and archive sources then
        # share safely, and a changed template cannot reuse a stale result.
        shared_key = None
        if fingerprint is not None:
            shared_key = (protocol, self._calibration_digest, label, required_regions,
                          top_k, fingerprint)
            with _distribution_lock:
                global _distribution_hits, _distribution_misses
                shared = _distribution_cache.get(shared_key)
                if shared is not None:
                    _distribution_hits += 1
                    _distribution_cache.move_to_end(shared_key)
                    self._active_distribution_cache[cache_key] = shared.copy()
                    return self._active_distribution_cache[cache_key]
                _distribution_misses += 1

        neighbors: list[list[float]] = [[] for _ in references]
        for index_a, (_, reference_a) in enumerate(references):
            for index_b in range(index_a + 1, len(references)):
                reference_b = references[index_b][1]
                distance, _ = calculate_dtw(
                    reference_a.landmarks,
                    reference_b.landmarks,
                    required_regions,
                )
                neighbors[index_a].append(distance)
                neighbors[index_b].append(distance)
        distribution = np.asarray(
            [
                float(np.mean(sorted(distances)[: min(top_k, len(distances))]))
                for distances in neighbors
                if distances
            ],
            dtype=float,
        )
        self._active_distribution_cache[cache_key] = distribution
        if shared_key is not None:
            with _distribution_lock:
                frozen = distribution.copy()
                frozen.setflags(write=False)
                _distribution_cache[shared_key] = frozen
                _distribution_cache.move_to_end(shared_key)
                if len(_distribution_cache) > _DISTRIBUTION_CACHE_LIMIT:
                    _distribution_cache.popitem(last=False)
        return distribution

    @staticmethod
    def _validation_score(distance: float, validation: dict[str, Any]) -> float:
        """Map DTW distance to a practice score, not a probability of correctness."""

        a = float(validation["correct_median_distance"])
        b = float(validation["threshold_distance"])
        c = float(validation["incorrect_median_distance"])
        if not np.isfinite([a, b, c]).all() or not 0 < a < b < c:
            raise ValueError(
                "Practice scoring requires 0 < correct_median_distance < "
                "threshold_distance < incorrect_median_distance. "
                "Rebuild validation with representative correct/incorrect clips."
            )
        if not np.isfinite(distance) or distance < 0:
            raise ValueError("Comparison distance must be finite and non-negative.")
        if distance <= a:
            score = 100 - 20 * distance / a
        elif distance <= b:
            score = 80 - 20 * (distance - a) / (b - a)
        elif distance <= c:
            score = 60 - 30 * (distance - b) / (c - b)
        else:
            score = 30 * 2 ** (-(distance - c) / (c - b))
        return round(float(score), 2)

    @staticmethod
    def _region_score(distance: float, threshold: float) -> float:
        """Practice score with full credit inside 30% of the regional limit."""

        if not np.isfinite([distance, threshold]).all() or min(distance, threshold) < 0:
            raise ValueError("Region distance and threshold must be finite and non-negative.")
        if threshold == 0:
            return 100.0 if distance == 0 else 0.0
        ratio = distance / threshold
        if ratio <= 0.3:
            score = 100.0
        elif ratio <= 1:
            score = 100 - 30 * (ratio - 0.3) / 0.7
        else:
            score = 70 * 2 ** (1 - ratio)
        return round(float(score), 2)

    @staticmethod
    def _region_weights(required_regions: tuple[str, ...]) -> dict[str, float]:
        hands = [region for region in required_regions if region in {"left_hand", "right_hand"}]
        has_face = "face" in required_regions
        hand_weight = 0.8 if has_face else 1.0
        weights = {region: hand_weight / len(hands) for region in hands}
        if has_face:
            weights["face"] = 0.2 if hands else 1.0
        if not weights or set(weights) != set(required_regions):
            raise ValueError("Scoring requires valid hand or face regions.")
        return weights

    @staticmethod
    def _form_status(score: float | None) -> str:
        if score is None:
            return "not_scored"
        if score >= 85:
            return "excellent"
        if score >= 70:
            return "good"
        if score >= 30:
            return "needs_practice"
        return "far_from_reference"

    def _validation_for_label(self, label: str) -> dict[str, Any] | None:
        return self._validation_lookup.get(canonical_label(label))

    def _recognition_status(
        self, target_label: str, recognition: dict[str, Any] | None
    ) -> dict[str, Any]:
        if recognition is None:
            return {"status": "not_run"}

        predicted_label = recognition.get("predicted_label")
        confidence = _probability(recognition.get("confidence"))
        margin = _probability(recognition.get("margin"))
        result: dict[str, Any] = {
            "status": "uncertain",
            "predicted_label": predicted_label if isinstance(predicted_label, str) else None,
            "confidence": confidence,
            "margin": margin,
        }
        if not isinstance(predicted_label, str) or not predicted_label.strip():
            result["reason"] = "Recognizer returned no predicted label."
            return result
        if canonical_label(predicted_label) != canonical_label(target_label):
            result["status"] = "mismatch"
            return result
        # Label agreement is the scoring gate. Probability values are diagnostic
        # only: callers need not meet a confidence or top-two margin threshold.
        result["status"] = "match"
        return result

    @staticmethod
    def _feedback_message(region: str, start: int, end: int, frame_count: int) -> str:
        start_percent = round(start / max(frame_count - 1, 1) * 100)
        end_percent = round(end / max(frame_count - 1, 1) * 100)
        return (
            f"Đoạn lệch liên tục dài nhất của {REGION_NAMES[region].lower()} ở khoảng "
            f"{start_percent}–{end_percent}% tiến trình động tác được chấm "
            f"(khung hình {start + 1}–{end + 1}/{frame_count}), "
            "khi so với mẫu gần nhất."
        )

    def _build_feedback(
        self,
        label: str,
        user: np.ndarray,
        matches: list[dict[str, Any]],
        low_sample: bool,
        required_regions: tuple[str, ...],
    ) -> tuple[list[dict[str, Any]], dict[str, Any]]:
        threshold_info = self._region_thresholds(label, required_regions)
        thresholds = threshold_info["thresholds"]
        if thresholds is None or any(region not in thresholds for region in required_regions):
            return (
                [
                    {
                        "severity": "unknown",
                        "message": "Chưa đủ mẫu tham chiếu để tạo feedback theo vùng đáng tin cậy.",
                    }
                ],
                threshold_info,
            )

        top_matches = matches[: min(3, len(matches))]
        mean_values: dict[str, list[float]] = {
            region: [] for region in required_regions
        }
        best_traces: dict[str, np.ndarray] | None = None
        for match_index, match in enumerate(top_matches):
            means, traces = region_distances_on_path(
                user, match["reference"], match["path"], required_regions
            )
            for region, value in means.items():
                mean_values[region].append(value)
            if match_index == 0:
                best_traces = traces

        feedback: list[dict[str, Any]] = []
        weights = self._region_weights(required_regions)
        for region in required_regions:
            distance = float(np.median(mean_values[region]))
            threshold = float(thresholds[region])
            score = self._region_score(distance, threshold)
            passed = score >= REGION_PASS_SCORE
            # Invert the linear score branch: 80 points corresponds to 23/30
            # of the calibrated distance limit. Use this stricter limit to
            # localize issues even when the regional score is still above 70.
            attention_threshold = threshold * (0.3 + (100 - REGION_PASS_SCORE) * 0.7 / 30)
            item: dict[str, Any] = {
                "region": region,
                "distance": round(distance, 4),
                "threshold": round(threshold, 4),
                "score": score,
                "pass_score": REGION_PASS_SCORE,
                "weight": weights[region],
                "severity": "ok" if passed else "needs_attention",
            }
            heading = f"Vùng {REGION_NAMES[region].lower()} — {score:.2f}/100: "
            if passed:
                item["message"] = heading + "Đạt, động tác khớp tốt với mẫu."
            else:
                item["message"] = (
                    heading + f"{region_assessment(score)}, chưa đạt ngưỡng {REGION_PASS_SCORE:g} điểm. "
                )
                segment = (
                    largest_error_segment(best_traces[region], attention_threshold)
                    if best_traces is not None else None
                )
                if segment is not None:
                    start, end = segment
                    item["segment"] = {
                        "start_frame": start,
                        "end_frame": end,
                        "start_percent": round(start / max(len(user) - 1, 1) * 100),
                        "end_percent": round(end / max(len(user) - 1, 1) * 100),
                    }
                    item["message"] += self._feedback_message(
                        region, start, end, len(user)
                    )
                else:
                    item["message"] += "Chưa xác định được khoảng lệch cụ thể so với mẫu gần nhất."
                item["message"] += f" Hãy tập luyện lại động tác vùng {REGION_NAMES[region].lower()} ."
            feedback.append(item)

        if low_sample:
            feedback.insert(
                0,
                {
                    "severity": "low_confidence",
                    "message": "Label này có ít hơn 10 mẫu tham chiếu; feedback chỉ nên dùng để tham khảo.",
                },
            )
        return feedback, threshold_info

    def evaluate(
        self,
        sequence_path: str | Path,
        target_label: str,
        recognition: dict[str, Any] | None = None,
    ) -> EvaluationResult:
        label = self._resolve_label(target_label)
        user_sequence = load_landmark_sequence(sequence_path)
        details = self.calibration["labels"][label]
        references = self._load_references(label)
        required_regions, hand_presence = self._required_regions(label, references)
        face_state = face_requirement(label)
        tracking = tracking_report(user_sequence, required_regions)
        recognition_result = self._recognition_status(label, recognition)
        base_payload: dict[str, Any] = {
            "target_label": label,
            "sequence_path": str(sequence_path),
            "tracking": tracking,
            "recognition": recognition_result,
            "face_requirement": face_state,
            "evaluation_limitations": (["Chưa xác nhận ký hiệu này có cần nét mặt hay không; calibration hiện tại vẫn có vùng mặt."]
                                       if face_state == "unconfirmed" and "face" in required_regions else []),
        }
        # A required hand with fewer than two detections has no measured trajectory.
        # Do not turn its zero-filled coordinates into a precise DTW score.
        if isinstance(user_sequence.validity, np.ndarray):
            hand_columns = {"left_hand": 0, "right_hand": 1}
            missing_hands = [
                region for region in required_regions if region in hand_columns
                and np.count_nonzero(user_sequence.validity[:, hand_columns[region]]) < 2
            ]
            if missing_hands:
                base_payload.update({
                    "status": "not_scored",
                    "evaluation_state": "RECORD_AGAIN",
                    "form": {"status": "not_scored", "score": None,
                             "decision_source": "missing_required_hand_tracking"},
                    "feedback": [{"region": "tracking", "severity": "blocking",
                                  "message": "Camera chưa ghi nhận đủ chuyển động bàn tay cần thiết. "
                                             "Hãy điều chỉnh góc quay để thấy rõ bàn tay và quay lại."}],
                })
                return EvaluationResult(base_payload)
        if recognition_result["status"] == "mismatch":
            base_payload.update(
                {
                    "status": "incorrect_label",
                    "form": {
                        "status": "not_scored",
                        "score": None,
                        "decision_source": "recognition_mismatch",
                    },
                    "feedback": [
                        {
                            "region": "recognition",
                            "severity": "needs_attention",
                            "message": "Không khớp yêu cầu. Vui lòng thử lại.",
                        }
                    ],
                }
            )
            return EvaluationResult(base_payload)
        if recognition_result["status"] != "match":
            not_run = recognition_result["status"] == "not_run"
            base_payload.update({
                "status": "needs_label_confirmation",
                **({"evaluation_state": "NEEDS_REVIEW"} if not not_run else {}),
                "form": {
                    "status": "not_scored",
                    "score": None,
                    "decision_source": "recognition_not_run" if not_run else "recognition_uncertain",
                },
                "feedback": [{
                    "region": "recognition",
                    "severity": "blocking",
                    "message": (
                        "Chưa chạy nhận diện nên chưa thể chấm điểm. "
                        "Hãy cung cấp video cùng lần quay bằng --video."
                        if not_run else
                        f"Chưa nhận diện được tên động tác để đối chiếu với {label}. "
                        "Hãy thực hiện lại rõ ràng, giữ tay trong khung hình."
                    ),
                }],
            })
            return EvaluationResult(base_payload)
        if tracking["status"] == "invalid":
            base_payload.update(
                {
                    "status": "not_scored",
                    "form": {"status": "not_scored", "score": None},
                    "feedback": [
                        {
                            "severity": "blocking",
                            "message": "Không thể chấm vì tracker không tạo được landmark hợp lệ.",
                        }
                    ],
                }
            )
            return EvaluationResult(base_payload)
        if face_state == "not_required" and "face" in required_regions:
            base_payload.update({
                "status": "not_scored", "evaluation_state": "NEEDS_REVIEW",
                "form": {"status": "not_scored", "score": None,
                         "decision_source": "hand_only_calibration_missing"},
                "feedback": [{"region": "tracking", "severity": "blocking",
                              "message": "Ký hiệu này không yêu cầu nét mặt, nhưng chưa có calibration chấm tay độc lập. Cần giảng viên xem xét."}],
            })
            return EvaluationResult(base_payload)
        if "face" in required_regions and isinstance(user_sequence.validity, np.ndarray) and not user_sequence.validity[:, 2].any():
            # Existing regional calibration includes face in the DTW alignment.
            # Without expert metadata, a hand-only numeric score would not be calibrated.
            base_payload.update({
                "status": "not_scored",
                "evaluation_state": "RECORD_AGAIN" if face_state == "required" else "NEEDS_REVIEW",
                "form": {"status": "not_scored", "score": None,
                         "decision_source": "missing_face_metadata_or_tracking"},
                "feedback": [{"region": "tracking", "severity": "blocking",
                              "message": ("Ký hiệu này cần ghi nhận nét mặt. Hãy quay lại sao cho thấy rõ khuôn mặt."
                                          if face_state == "required" else
                                          "AI chưa có điểm tay độc lập với nét mặt cho ký hiệu này; không trừ điểm vì thiếu mặt. Cần giảng viên xem xét.")}],
            })
            return EvaluationResult(base_payload)
        matches: list[dict[str, Any]] = []
        for filename, reference in references:
            distance, path = calculate_dtw(
                user_sequence.landmarks, reference.landmarks, required_regions
            )
            matches.append(
                {
                    "file": filename,
                    "distance": distance,
                    "path": path,
                    "reference": reference.landmarks,
                }
            )
        matches.sort(key=lambda item: item["distance"])
        top_k = min(int(details["top_k"]), len(matches))
        comparison_distance = float(
            np.mean([match["distance"] for match in matches[:top_k]])
        )
        reference_distribution = self._reference_distribution(
            label, references, required_regions, top_k
        )
        percentile_score = (
            round(float(100 * np.mean(reference_distribution >= comparison_distance)), 2)
            if len(reference_distribution) else None
        )
        low_sample = details["quality"] == "low_sample"
        feedback, threshold_info = self._build_feedback(
            label, user_sequence.landmarks, matches, low_sample, required_regions
        )
        region_scores = {
            item["region"]: item["score"] for item in feedback if "score" in item
        }
        weights = self._region_weights(required_regions)
        score = (
            round(sum(region_scores[region] * weights[region] for region in required_regions), 2)
            if all(region in region_scores for region in required_regions) else None
        )
        form = {
            "status": self._form_status(score),
            "score": score,
            "region_scores": region_scores,
            "region_weights": weights,
            "reference_percentile": percentile_score,
            "comparison_distance": round(comparison_distance, 6),
            "reference_count": details["reference_count"],
            "calibration_count": len(reference_distribution),
            "calibration_quality": details["quality"],
            "required_regions": list(required_regions),
            "ignored_regions": [
                region for region in REGIONS if region not in required_regions
            ],
            "hand_mode": (
                "two_hands"
                if {"left_hand", "right_hand"}.issubset(required_regions)
                else "single_left"
                if "left_hand" in required_regions
                else "single_right"
            ),
            "reference_hand_presence": {
                region: round(value, 4) for region, value in hand_presence.items()
            },
            "decision_source": (
                "weighted_region_thresholds" if score is not None
                else "insufficient_region_calibration"
            ),
        }
        if tracking.get("warning"):
            feedback.insert(
                0,
                {
                    "region": "tracking",
                    "severity": "warning",
                    "message": (
                        "Camera chưa theo dõi ổn định các tay cần dùng; "
                        "hệ thống vẫn chấm nhưng điểm có thể bị ảnh hưởng bởi "
                        "landmark bị thiếu. Hãy giữ tay trong khung hình rõ hơn."
                    ),
                },
            )
        if score is None:
            status = "not_scored"
        else:
            status = (
                "correct"
                if form["status"] in {"excellent", "good"}
                else "right_label_needs_practice"
            )

        base_payload.update(
            {
                "status": status,
                "evaluation_state": "SUCCESS" if score is not None else "NEEDS_REVIEW",
                "form": form,
                "feedback": feedback,
                "feedback_calibration": threshold_info,
                "nearest_references": [
                    {
                        "file": match["file"],
                        "distance": round(float(match["distance"]), 6),
                    }
                    for match in matches[:top_k]
                ],
            }
        )
        return EvaluationResult(base_payload)
