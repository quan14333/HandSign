"""Local HTTP adapter for the existing HandSign evaluation pipeline.
Run: python -m uvicorn api:app --host 127.0.0.1 --port 8001
"""
from contextlib import ExitStack, asynccontextmanager
import json
import logging
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Lock
from time import perf_counter

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from starlette.concurrency import run_in_threadpool

from sign_eval.paths import CALIBRATION_PATH, SAMPLE_VIDEO_ROOT
from recognizer import ModelSetupError

@asynccontextmanager
async def lifespan(app):
    # Warm the shared recognizer once so the first learner request does not pay
    # for checkpoint loading. Keep lessons/framing available if setup is missing.
    from recognizer import _load_model
    try:
        await run_in_threadpool(_load_model)
    except Exception:
        logging.exception("Recognition model is unavailable at startup")
    yield
    from sign_eval.preview import close_preview
    from record import close_evaluation_landmarkers
    await run_in_threadpool(close_preview)
    await run_in_threadpool(close_evaluation_landmarkers)


app = FastAPI(title="HandSign practice", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=os.getenv(
    "HANDSIGN_ALLOWED_ORIGINS", "http://localhost:5173,http://127.0.0.1:5173"
).split(","), allow_methods=["GET", "POST"], allow_headers=["Content-Type"])
_evaluation_lock = Lock()
_sample_lock = Lock()
MAX_BYTES = 25 * 1024 * 1024


@app.post("/framing")
async def framing(image: UploadFile = File(...), label: str | None = Form(None)):
    from sign_eval.preview import inspect_preview
    try:
        content = await image.read(512 * 1024 + 1)
        if len(content) > 512 * 1024:
            raise HTTPException(413, "Ảnh camera quá lớn.")
        if label is not None and label not in lesson_labels():
            raise HTTPException(422, "Dấu hiệu không có trong bộ mẫu HandSign.")
        return await run_in_threadpool(inspect_preview, content, label) if label else await run_in_threadpool(inspect_preview, content)
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("Camera framing unavailable")
        raise HTTPException(503, "Chưa kiểm tra được vị trí. Kiểm tra dịch vụ AI rồi thử lại.") from error
    finally:
        await image.close()
        

def lesson_labels():
    with CALIBRATION_PATH.open(encoding="utf-8") as source:
        return list(json.load(source)["labels"])
                                        

@app.get("/lessons")
def lessons():
    return lesson_labels()


@app.get("/samples/{label}")
def sample(label: str):
    if label not in lesson_labels():
        raise HTTPException(404, "Không tìm thấy động tác.")
    path = SAMPLE_VIDEO_ROOT / f"{label}.mp4"
    if not path.is_file():
        raise HTTPException(404, "Hiện không có video mẫu.")
    # Bundled FMP4 clips decode in OpenCV but not Chromium's HTML video player.
    # Cache VP8/WebM without modifying the original model demonstration assets.
    with _sample_lock:
        playable = browser_sample(path)
    return FileResponse(playable, media_type="video/webm")


def browser_sample(source: Path) -> Path:
    import cv2
    import math
    cache = source.parent.parent / "artifacts" / "browser_samples"
    cache.mkdir(parents=True, exist_ok=True)
    output = cache / (source.stem + ".webm")
    if output.is_file() and output.stat().st_mtime >= source.stat().st_mtime:
        return output
    temporary = output.with_suffix(".partial.webm")
    capture = cv2.VideoCapture(str(source))
    writer = None
    count = 0
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        fps = fps if math.isfinite(fps) and fps > 0 else 25
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            if writer is None:
                writer = cv2.VideoWriter(str(temporary), cv2.VideoWriter_fourcc(*"VP80"), fps, (frame.shape[1], frame.shape[0]))
                if not writer.isOpened():
                    raise HTTPException(503, "Chưa thể chuyển đổi video mẫu cho trình duyệt.")
            writer.write(frame)
            count += 1
    finally:
        capture.release()
        if writer is not None:
            writer.release()
    if not count or not temporary.is_file() or temporary.stat().st_size == 0:
        temporary.unlink(missing_ok=True)
        raise HTTPException(503, "Không đọc được video mẫu.")
    temporary.replace(output)
    return output


def evaluate_video(label: str, video_path: Path, directory: Path, *, timings: dict | None = None):
    import cv2
    import mediapipe as mp
    import numpy as np
    from record import evaluation_landmarkers, extract_hand_landmarks, extract_face_landmarks, trim_video
    from sign_eval.landmarks import trim_to_active_hands, zscore_normalize_sequence
    from evaluate import evaluate_recording

    frames, masks = [], []
    capture = cv2.VideoCapture(str(video_path))
    writer = None
    mirrored_video = directory / "mirrored.mp4"
    stages = {"video_decode_s": 0.0, "frame_preprocess_s": 0.0,
              "mediapipe_s": 0.0, "video_write_s": 0.0}
    try:
        if not capture.isOpened():
            raise ValueError("Không đọc được video. Hãy quay lại bằng Chrome hoặc Edge.")
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            fps = 25
        with ExitStack() as stack:
            started = perf_counter()
            hand, face, _pose = evaluation_landmarkers(stack)
            stages["landmarker_acquire_s"] = perf_counter() - started
            while True:
                started = perf_counter()
                ok, frame = capture.read()
                stages["video_decode_s"] += perf_counter() - started
                if not ok:
                    break
                if len(frames) >= min(1200, int(fps * 17)):
                    raise ValueError("Video quá dài. Mỗi lượt quay tối đa 15 giây.")
                # Desktop capture mirrors before both extraction and recognition.
                # MediaRecorder saves raw camera pixels, unlike the CSS preview.
                started = perf_counter()
                frame = cv2.flip(frame, 1)
                image = mp.Image(image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
                stages["frame_preprocess_s"] += perf_counter() - started
                if writer is None:
                    writer = cv2.VideoWriter(str(mirrored_video), cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
                    if not writer.isOpened():
                        raise RuntimeError("Cannot write normalized recording")
                started = perf_counter()
                writer.write(frame)
                stages["video_write_s"] += perf_counter() - started
                started = perf_counter()
                hands, valid = extract_hand_landmarks(hand.detect(image))
                facial, face_valid = extract_face_landmarks(face.detect(image))
                stages["mediapipe_s"] += perf_counter() - started
                frames.append(np.concatenate([hands.reshape(-1, 2), facial], axis=0))
                masks.append([valid[0], valid[1], face_valid])
    finally:
        capture.release()
        if writer is not None:
            writer.release()
        if timings is not None:
            timings.update({key: round(value, 4) for key, value in stages.items()})
    if len(frames) < 2:
        raise ValueError("Video quá ngắn hoặc không đọc được. Hãy thực hiện trọn vẹn động tác.")
    validity = np.asarray(masks, dtype=bool)
    active = np.flatnonzero(validity[:, :2].any(axis=1))
    if len(active) < 2:
        return {"status": "not_scored", "evaluation_state": "RECORD_AGAIN",
                "form": {"score": None, "region_scores": {}},
                "feedback": [{"message": "Camera chưa ghi nhận đủ chuyển động bàn tay. "
                                         "Hãy điều chỉnh góc quay để thấy rõ bàn tay và quay lại."}]}
    trimmed, trimmed_validity = trim_to_active_hands(np.asarray(frames, dtype=np.float32), validity)
    sequence = directory / "record.npz"
    np.savez_compressed(sequence, landmarks=zscore_normalize_sequence(trimmed), validity=trimmed_validity)
    trimmed_video = directory / "trimmed.mp4"
    started = perf_counter()
    trim_video(mirrored_video, trimmed_video, int(active[0]), int(active[-1]))
    if timings is not None:
        timings["trim_video_s"] = round(perf_counter() - started, 4)
    started = perf_counter()
    result = evaluate_recording(label, sequence, trimmed_video, directory / "evaluation.json")
    if timings is not None:
        timings["recognition_and_form_s"] = round(perf_counter() - started, 4)
    return result


@app.post("/evaluate")
async def evaluate(label: str = Form(...), video: UploadFile = File(...)):
    if label not in lesson_labels():
        await video.close()
        raise HTTPException(422, "Động tác không có trong bộ mẫu HandSign.")
    if not _evaluation_lock.acquire(blocking=False):
        await video.close()
        raise HTTPException(503, "AI đang xử lý một lượt khác. Vui lòng thử lại sau.")
    try:
        with TemporaryDirectory(prefix="handsign-") as temporary:
            directory = Path(temporary)
            path = directory / ("capture.mp4" if video.content_type and "mp4" in video.content_type else "capture.webm")
            size = 0
            with path.open("wb") as target:
                while chunk := await video.read(1024 * 1024):
                    size += len(chunk)
                    if size > MAX_BYTES:
                        raise HTTPException(413, "Video quá lớn. Hãy quay một lượt ngắn hơn.")
                    target.write(chunk)
            if not size:
                raise HTTPException(422, "Video trống. Vui lòng quay lại.")
            return await run_in_threadpool(evaluate_video, label, path, directory)
    except ModelSetupError as error:
        logging.exception("HandSign model setup failed")
        raise HTTPException(503, str(error)) from error
    except ValueError as error:
        raise HTTPException(422, str(error)) from error
    except HTTPException:
        raise
    except Exception as error:
        logging.exception("HandSign evaluation failed")
        raise HTTPException(503, "Chưa thể chạy model HandSign. Kiểm tra môi trường Python và model, sau đó thử lại.") from error
    finally:
        await video.close()
        _evaluation_lock.release()
