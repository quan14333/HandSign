"""Reusable, serialized camera framing detector for browser previews."""
from contextlib import ExitStack
from threading import Lock
import time

from .framing import assess_framing
from .face_metadata import face_requirement

_lock = Lock()
_stack = None
_detectors = None
_timestamp = 0


def inspect_preview(content: bytes, label: str | None = None) -> dict:
    import cv2
    import mediapipe as mp
    import numpy as np
    from record import create_landmarkers

    global _stack, _detectors, _timestamp
    if not content:
        raise ValueError("Ảnh camera trống. Vui lòng thử lại.")
    frame = cv2.imdecode(np.frombuffer(content, dtype=np.uint8), cv2.IMREAD_COLOR)
    if frame is None or max(frame.shape[:2]) > 1280:
        raise ValueError("Ảnh camera không hợp lệ hoặc quá lớn.")
    with _lock:
        if _detectors is None:
            stack = ExitStack()
            try:
                _detectors = create_landmarkers(stack)
                _stack = stack
            except Exception:
                stack.close()
                raise
        _, face, pose = _detectors
        image = mp.Image(image_format=mp.ImageFormat.SRGB,
                         data=cv2.cvtColor(cv2.flip(frame, 1), cv2.COLOR_BGR2RGB))
        _timestamp = max(_timestamp + 1, int(time.monotonic() * 1000))
        poses = pose.detect_for_video(image, _timestamp).pose_landmarks
        require_face = face_requirement(label) == "required" if label else False
        result = assess_framing(poses[0] if poses else [], bool(face.detect(image).face_landmarks), require_face=require_face)
    if result.ready and not require_face:
        return {"ready": True, "status": "ready", "message": "Vị trí phù hợp - giữ hai vai trong khung hình."}
    messages = {
        "ready": "Vị trí phù hợp · Giữ rõ mặt và hai vai trong khung hình.",
        "no_face": "Hướng mặt về camera và kiểm tra ánh sáng.",
        "no_shoulders": "Điều chỉnh khoảng cách để thấy đủ mặt và hai vai.",
        "not_visible": "Hai vai chưa rõ · Điều chỉnh vị trí hoặc ánh sáng.",
        "out_of_frame": "Lùi lại hoặc chỉnh góc camera để hai vai nằm trong hình.",
    }
    return {"ready": result.ready, "status": result.status, "message": messages[result.status]}


def close_preview():
    global _stack, _detectors
    with _lock:
        if _stack is not None:
            _stack.close()
        _stack = _detectors = None
