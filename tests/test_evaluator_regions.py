import json
import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np

from sign_eval.evaluator import SignEvaluator, region_assessment


class RegionalFeedbackTests(unittest.TestCase):
    def feedback_for(self, traces, threshold=1.0):
        evaluator = SignEvaluator.__new__(SignEvaluator)
        user = np.zeros((len(traces[0]), 48, 2), dtype=np.float32)
        comparisons = [
            ({"right_hand": float(np.mean(trace))}, {"right_hand": np.asarray(trace)})
            for trace in traces
        ]
        with patch.object(evaluator, "_region_thresholds", return_value={
            "thresholds": {"right_hand": threshold}, "sample_count": 3,
        }), patch("sign_eval.evaluator.region_distances_on_path", side_effect=comparisons):
            feedback, _ = evaluator._build_feedback(
                "Example", user,
                [{"reference": user, "path": []} for _ in traces],
                False, ("right_hand",),
            )
        return feedback[0]

    def test_localizes_longest_run_even_below_old_distance_limit(self):
        item = self.feedback_for([[.7, .7, .9, .9, .9, .7, .95, .95, .7, .7, .7]])
        self.assertGreater(item["score"], 70)
        self.assertLess(item["score"], 80)
        self.assertEqual(item["severity"], "needs_attention")
        self.assertEqual(item["segment"], {
            "start_frame": 2, "end_frame": 4, "start_percent": 20, "end_percent": 40,
        })
        self.assertIn("Vùng tay phải", item["message"])
        self.assertIn("Cần cải thiện", item["message"])
        self.assertIn("20–40%", item["message"])
        self.assertIn("khung hình 3–5/11", item["message"])

    def test_pass_boundary_and_lower_feedback_levels(self):
        for ratio, assessment, passed in [
            (.65, "Đạt", True), (23 / 30, "Đạt", True), (.767, "Cần cải thiện", False),
            (1, "Cần cải thiện", False), (1.001, "Cần luyện thêm", False),
        ]:
            with self.subTest(ratio=ratio):
                item = self.feedback_for([[ratio] * 5])
                self.assertEqual(item["severity"] == "ok", passed)
                self.assertEqual(region_assessment(item["score"]), assessment)
                self.assertIn(assessment, item["message"])
                self.assertEqual("segment" in item, not passed)

    def test_no_segment_is_invented_when_nearest_reference_matches(self):
        item = self.feedback_for([[.3] * 5, [.9] * 5, [.9] * 5])
        self.assertEqual(item["severity"], "needs_attention")
        self.assertNotIn("segment", item)
        self.assertIn("Chưa xác định được khoảng lệch cụ thể", item["message"])

    def test_zero_threshold_and_single_frame_have_valid_feedback(self):
        matching = self.feedback_for([[0]], threshold=0)
        self.assertEqual(matching["severity"], "ok")
        self.assertNotIn("segment", matching)
        different = self.feedback_for([[1]], threshold=0)
        self.assertEqual(different["score"], 0)
        self.assertEqual(different["segment"]["start_percent"], 0)
        self.assertEqual(different["segment"]["end_percent"], 0)
        self.assertIn("khung hình 1–1/1", different["message"])


class ActiveRegionEvaluatorTests(unittest.TestCase):
    def test_one_hand_label_does_not_score_or_require_the_unused_hand(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            label = "One hand"
            label_dir = root / "references" / label
            label_dir.mkdir(parents=True)

            reference = np.zeros((5, 48, 2), dtype=np.float32)
            reference[:, 21:42, 0] = np.arange(21)
            reference[:, 42:48, 0] = np.arange(6)
            filenames = ["a.npy", "b.npy", "c.npy"]
            for filename in filenames:
                np.save(label_dir / filename, reference)

            calibration = {
                "format_version": 3,
                "reference_root": str(root / "references"),
                "labels": {
                    label: {
                        "reference_files": filenames,
                        "reference_count": 3,
                        "top_k": 1,
                        "loo_top_k_distances": [0.0, 0.0, 0.0],
                        "region_pair_samples": [
                            ["a.npy", "b.npy"],
                            ["a.npy", "c.npy"],
                            ["b.npy", "c.npy"],
                        ],
                        "required_regions": ["right_hand", "face"],
                        "region_thresholds": {"right_hand": 0.0, "face": 0.0},
                        "region_threshold_sample_count": 3,
                        "quality": "ok",
                    }
                },
            }
            calibration_path = root / "calibration.json"
            calibration_path.write_text(json.dumps(calibration), encoding="utf-8")

            user = reference.copy()
            user[:, :21, 0] = np.arange(21) + 1000
            validity = np.ones((5, 3), dtype=bool)
            validity[:, 0] = False
            user_path = root / "user.npz"
            np.savez_compressed(user_path, landmarks=user, validity=validity)

            evaluator = SignEvaluator(
                calibration_path,
                validation_path=root / "missing-validation.json",
            )
            result = evaluator.evaluate(
                user_path,
                label,
                {"predicted_label": label, "confidence": 0.9, "margin": 0.5},
            ).to_dict()

            self.assertEqual(result["tracking"]["status"], "ok")
            self.assertEqual(result["form"]["required_regions"], ["right_hand", "face"])
            self.assertEqual(result["form"]["ignored_regions"], ["left_hand"])
            self.assertEqual(result["form"]["comparison_distance"], 0.0)
            self.assertEqual(result["status"], "correct")
            self.assertNotIn("left_hand", [item.get("region") for item in result["feedback"]])
            self.assertEqual(result["form"]["score"], 100)
            self.assertEqual(result["form"]["region_weights"], {"right_hand": 0.8, "face": 0.2})

            # A perfect landmark match cannot override a different predicted label,
            # even if confidence is low or absent.
            for confidence in (0.1, 0.7, None):
                with patch("sign_eval.evaluator.calculate_dtw") as dtw:
                    result = evaluator.evaluate(user_path, label, {
                        "predicted_label": "Different", "confidence": confidence,
                    }).to_dict()
                    dtw.assert_not_called()
                self.assertEqual(result["status"], "incorrect_label")
                self.assertIsNone(result["form"]["score"])
                self.assertEqual([item["region"] for item in result["feedback"]], ["recognition"])
            for recognition in [
                None,
                {}, {"predicted_label": " "}, {"predicted_label": None},
            ]:
                with self.subTest(recognition=recognition), patch("sign_eval.evaluator.calculate_dtw") as dtw:
                    result = evaluator.evaluate(user_path, label, recognition).to_dict()
                    dtw.assert_not_called()
                    self.assertEqual(result["status"], "needs_label_confirmation")
                    self.assertIsNone(result["form"]["score"])
                    self.assertNotIn("region_scores", result["form"])
                    self.assertTrue(all("score" not in item for item in result["feedback"]))
                    self.assertEqual(result["feedback"][0]["severity"], "blocking")

            for recognition in [
                {"predicted_label": " one HAND ", "confidence": 0.1, "margin": 0.01},
                {"predicted_label": label},
            ]:
                result = evaluator.evaluate(user_path, label, recognition).to_dict()
                self.assertEqual(result["status"], "correct")
                self.assertEqual(result["form"]["score"], 100)

            # The user's example must be scored from regional limits even when
            # the independent DTW percentile or an old validation disagrees.
            evaluator._validation_lookup = {"one hand": {"threshold_distance": 0}}
            with patch.object(evaluator, "_region_thresholds", return_value={
                "thresholds": {"right_hand": 1.302055, "face": 1.763011},
                "sample_count": 24,
            }), patch("sign_eval.evaluator.region_distances_on_path", return_value=(
                {"right_hand": 0.9662, "face": 0.2686},
                {"right_hand": np.full(5, 0.9662), "face": np.full(5, 0.2686)},
            )), patch.object(evaluator, "_reference_distribution", return_value=np.array([-1.0])):
                result = evaluator.evaluate(user_path, label, {
                    "predicted_label": label, "confidence": 0.9, "margin": 0.5
                }).to_dict()
            self.assertEqual(result["form"]["score"], 84.84)
            self.assertEqual(result["form"]["status"], "good")
            self.assertEqual(result["form"]["reference_percentile"], 0)
            self.assertEqual(result["form"]["decision_source"], "weighted_region_thresholds")
            self.assertEqual(result["status"], "correct")
            self.assertEqual(result["form"]["score"], round(sum(
                item["score"] * item["weight"] for item in result["feedback"]
            ), 2))

            with patch.object(evaluator, "_region_thresholds", return_value={
                "thresholds": None, "sample_count": 2,
            }):
                result = evaluator.evaluate(user_path, label, {
                    "predicted_label": label, "confidence": 0.9, "margin": 0.5,
                }).to_dict()
            self.assertIsNone(result["form"]["score"])
            self.assertEqual(result["status"], "not_scored")

            # A hand that is never tracked cannot receive a numeric score.
            evaluator.calibration["labels"][label]["required_regions"] = [
                "left_hand", "right_hand", "face"
            ]
            evaluator.calibration["labels"][label]["region_thresholds"] = {
                "left_hand": 0.0, "right_hand": 0.0, "face": 0.0
            }
            for detected_frames in (0, 1, 2):
                with self.subTest(detected_frames=detected_frames):
                    sparse_validity = np.zeros((5, 3), dtype=bool)
                    sparse_validity[:, 2] = True
                    sparse_validity[:detected_frames, :2] = True
                    sparse_user = user.copy()
                    sparse_user[detected_frames:, :42] = 0
                    np.savez_compressed(user_path, landmarks=sparse_user, validity=sparse_validity)
                    result = evaluator.evaluate(user_path, label, {
                        "predicted_label": label, "confidence": 0.9, "margin": 0.5,
                    }).to_dict()
                    self.assertEqual(result["tracking"]["status"], "low_quality")
                    if detected_frames < 2:
                        self.assertIsNone(result["form"]["score"])
                        self.assertEqual(result["evaluation_state"], "RECORD_AGAIN")
                        self.assertEqual(result["form"]["decision_source"], "missing_required_hand_tracking")
                    else:
                        self.assertIsNotNone(result["form"]["score"])
                        self.assertEqual(set(result["form"]["region_scores"]),
                                         {"left_hand", "right_hand", "face"})
                        self.assertTrue(any(item.get("region") == "tracking"
                                            and item["severity"] == "warning"
                                            for item in result["feedback"]))

            np.savez_compressed(user_path, landmarks=np.zeros_like(user), validity=validity)
            result = evaluator.evaluate(user_path, label, {
                "predicted_label": label, "confidence": 0.9, "margin": 0.5,
            }).to_dict()
            self.assertEqual(result["tracking"]["status"], "invalid")
            self.assertEqual(result["status"], "not_scored")


if __name__ == "__main__":
    unittest.main()
