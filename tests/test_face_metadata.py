import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from sign_eval.face_metadata import face_requirement
from sign_eval.evaluator import SignEvaluator
from sign_eval.landmarks import LandmarkSequence


class FaceMetadataTests(unittest.TestCase):
    def test_absent_label_defaults_to_unconfirmed_and_confirmed_entries_are_explicit(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "requirements.json"
            path.write_text(json.dumps({"schema_version": 1, "labels": {
                "A": {"face": "required"}, "B": {"face": "not_required"}
            }}), encoding="utf-8")
            self.assertEqual(face_requirement("A", path), "required")
            self.assertEqual(face_requirement("B", path), "not_required")
            self.assertEqual(face_requirement("C", path), "unconfirmed")
            path.write_text(json.dumps({"schema_version": 1, "labels": {"A": {"face": True}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                face_requirement("A", path)

    def test_missing_face_does_not_get_a_numeric_penalty_without_confirmation(self):
        evaluator = SignEvaluator.__new__(SignEvaluator)
        evaluator.calibration = {"labels": {"A": {}}}
        sequence = LandmarkSequence(np.ones((3, 48, 2), dtype=np.float32),
                                    np.array([[True, True, False]] * 3))
        with patch.object(evaluator, "_resolve_label", return_value="A"), \
             patch.object(evaluator, "_load_references", return_value=[]), \
             patch.object(evaluator, "_required_regions", return_value=(("left_hand", "right_hand", "face"), {})), \
             patch("sign_eval.evaluator.load_landmark_sequence", return_value=sequence), \
             patch("sign_eval.evaluator.tracking_report", return_value={"status": "ok"}), \
             patch("sign_eval.evaluator.calculate_dtw") as dtw:
            output = evaluator.evaluate("unused.npz", "A", {"predicted_label": "A"}).to_dict()
        self.assertEqual(output["face_requirement"], "unconfirmed")
        self.assertEqual(output["evaluation_state"], "NEEDS_REVIEW")
        self.assertIsNone(output["form"]["score"])
        dtw.assert_not_called()

        with patch.object(evaluator, "_resolve_label", return_value="A"), \
             patch.object(evaluator, "_load_references", return_value=[]), \
             patch.object(evaluator, "_required_regions", return_value=(("left_hand", "right_hand", "face"), {})), \
             patch("sign_eval.evaluator.load_landmark_sequence", return_value=sequence), \
             patch("sign_eval.evaluator.tracking_report", return_value={"status": "ok"}), \
             patch("sign_eval.evaluator.face_requirement", return_value="required"):
            required = evaluator.evaluate("unused.npz", "A", {"predicted_label": "A"}).to_dict()
        self.assertEqual(required["evaluation_state"], "RECORD_AGAIN")
        self.assertIsNone(required["form"]["score"])

        with patch.object(evaluator, "_resolve_label", return_value="A"), \
             patch.object(evaluator, "_load_references", return_value=[]), \
             patch.object(evaluator, "_required_regions", return_value=(("left_hand", "right_hand", "face"), {})), \
             patch("sign_eval.evaluator.load_landmark_sequence", return_value=sequence), \
             patch("sign_eval.evaluator.tracking_report", return_value={"status": "ok"}), \
             patch("sign_eval.evaluator.face_requirement", return_value="not_required"):
            not_required = evaluator.evaluate("unused.npz", "A", {"predicted_label": "A"}).to_dict()
        self.assertEqual(not_required["form"]["decision_source"], "hand_only_calibration_missing")
