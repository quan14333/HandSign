import unittest
from unittest.mock import patch
from sign_eval.evaluator import SignEvaluator
from sign_eval.desktop import result_view


class RetryMessageTests(unittest.TestCase):
    def test_mismatch_feedback_does_not_expose_other_label(self):
        evaluator = SignEvaluator.__new__(SignEvaluator)
        evaluator.calibration = {"labels": {"Target": {}}}
        with patch.object(evaluator, "_resolve_label", return_value="Target"), \
             patch.object(evaluator, "_load_references", return_value=[]), \
             patch.object(evaluator, "_required_regions", return_value=(("left_hand", "right_hand"), {})), \
             patch("sign_eval.evaluator.load_landmark_sequence"), \
             patch("sign_eval.evaluator.tracking_report", return_value={}):
            payload = evaluator.evaluate("unused.npz", "Target", {"predicted_label": "PRIVATE_OTHER_WORD", "confidence": 0.9}).to_dict()
        self.assertEqual(payload["feedback"][0]["message"], "Không khớp yêu cầu. Vui lòng thử lại.")
        view = result_view(payload)
        self.assertNotIn("PRIVATE_OTHER_WORD", view["feedback"])
        self.assertNotIn("PRIVATE_OTHER_WORD", view["prediction"])
