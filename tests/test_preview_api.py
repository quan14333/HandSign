import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
import api


class PreviewApiTests(unittest.TestCase):
    def test_empty_frame_is_rejected(self):
        response = TestClient(api.app).post("/framing", files={"image": ("empty.jpg", b"", "image/jpeg")})
        self.assertEqual(response.status_code, 422)

    def test_label_is_passed_to_framing_detector(self):
        label = api.lesson_labels()[0]
        with patch("sign_eval.preview.inspect_preview", return_value={"ready": True}) as detect:
            response = TestClient(api.app).post("/framing", data={"label": label},
                files={"image": ("frame.jpg", b"frame", "image/jpeg")})
        self.assertEqual(response.status_code, 200)
        detect.assert_called_once_with(b"frame", label)

    def test_ready_and_adjustment_pass_through_without_storing_frames(self):
        client = TestClient(api.app)
        for ready in (False, True):
            expected = {"ready": ready, "message": "Vị trí", "status": "ready" if ready else "no_face"}
            with patch("sign_eval.preview.inspect_preview", return_value=expected) as detect:
                response = client.post("/framing", files={"image": ("frame.jpg", b"frame", "image/jpeg")})
            self.assertEqual(response.json(), expected)
            detect.assert_called_once_with(b"frame")

    def test_invalid_large_and_unavailable_frames_are_actionable(self):
        client = TestClient(api.app)
        self.assertEqual(client.post("/framing", files={"image": ("x.jpg", b"x" * (512 * 1024 + 1))}).status_code, 413)
        with patch("sign_eval.preview.inspect_preview", side_effect=ValueError("Ảnh không hợp lệ")):
            self.assertEqual(client.post("/framing", files={"image": ("x.jpg", b"bad")}).status_code, 422)
        with patch("sign_eval.preview.inspect_preview", side_effect=RuntimeError("private")):
            response = client.post("/framing", files={"image": ("x.jpg", b"bad")})
            self.assertEqual(response.status_code, 503)
            self.assertNotIn("private", response.text)
