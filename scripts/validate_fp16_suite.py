"""Paired, request-level CPU/FP32/FP16 audit using existing sample videos only."""

import argparse
from contextlib import nullcontext
import ctypes
import json
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from time import perf_counter
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import api
import recognizer
import sign_eval.evaluator as evaluator_module


def process_rss_bytes():
    """Windows working set including native MediaPipe allocations."""
    class Counters(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("page_faults", ctypes.c_ulong),
                    ("peak_working_set", ctypes.c_size_t), ("working_set", ctypes.c_size_t),
                    ("quota_peak_paged", ctypes.c_size_t), ("quota_paged", ctypes.c_size_t),
                    ("quota_peak_nonpaged", ctypes.c_size_t), ("quota_nonpaged", ctypes.c_size_t),
                    ("pagefile", ctypes.c_size_t), ("peak_pagefile", ctypes.c_size_t)]
    counters = Counters()
    counters.cb = ctypes.sizeof(counters)
    ctypes.windll.kernel32.GetCurrentProcess.restype = ctypes.c_void_p
    ctypes.windll.psapi.GetProcessMemoryInfo.argtypes = (
        ctypes.c_void_p, ctypes.POINTER(Counters), ctypes.c_ulong
    )
    ok = ctypes.windll.psapi.GetProcessMemoryInfo(
        ctypes.windll.kernel32.GetCurrentProcess(), ctypes.byref(counters), counters.cb
    )
    return counters.working_set if ok else None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--indices", nargs="*", type=int, default=[])
    parser.add_argument("--discover", type=int, default=0, help="Audit the first N existing clips once")
    parser.add_argument("--scan-only", action="store_true", help="Audit selected indices once with FP32")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--reverse", action="store_true", help="Reverse the first GPU mode in each pair")
    parser.add_argument("--alternate-cache", action="store_true", help="Paired cache-off/on trial per clip")
    parser.add_argument("--fp16-only", action="store_true", help="Limit GPU trial to FP16")
    args = parser.parse_args()
    clips = sorted((Path(__file__).resolve().parents[1] / "sample_videos").glob("*.mp4"))
    if args.repeats < 1 or args.discover < 0:
        parser.error("repeats must be >= 1 and discover >= 0")
    scanning = bool(args.discover or args.scan_only)
    indices = list(range(min(args.discover, len(clips)))) if args.discover else args.indices
    if not indices or any(index < 0 or index >= len(clips) for index in indices):
        parser.error("provide valid --indices or --discover")
    processor, model, torch = recognizer._load_model()
    device = str(next(model.parameters()).device)
    gpu = device.startswith("cuda")
    original_predict = recognizer.predict_video
    original_decode = recognizer._load_video
    original_forward = model.forward
    original_dtw = evaluator_module.calculate_dtw
    original_tracking = evaluator_module.tracking_report
    original_recognition_gate = evaluator_module.SignEvaluator._recognition_status
    records = []

    def synchronize():
        if gpu:
            torch.cuda.synchronize()

    def measure(path, mode, request_id, warmup=False):
        parts = {"videomae_s": 0.0, "sample_decode_s": 0.0, "dtw_s": 0.0,
                 "dtw_calls": 0, "quality_gate_s": 0.0, "recognition_s": 0.0}
        captured = {}

        def decode(*a, **kw):
            start = perf_counter()
            try:
                return original_decode(*a, **kw)
            finally:
                parts["sample_decode_s"] += perf_counter() - start

        def forward(*a, **kw):
            synchronize()
            start = perf_counter()
            try:
                result = original_forward(*a, **kw)
                synchronize()
                return result
            finally:
                parts["videomae_s"] += perf_counter() - start

        def dtw(*a, **kw):
            start = perf_counter()
            try:
                return original_dtw(*a, **kw)
            finally:
                parts["dtw_s"] += perf_counter() - start
                parts["dtw_calls"] += 1

        def tracking(*a, **kw):
            start = perf_counter()
            try:
                return original_tracking(*a, **kw)
            finally:
                parts["quality_gate_s"] += perf_counter() - start

        def recognition_gate(*a, **kw):
            start = perf_counter()
            try:
                return original_recognition_gate(*a, **kw)
            finally:
                parts["quality_gate_s"] += perf_counter() - start

        def predict(*a, **kw):
            synchronize()
            start = perf_counter()
            context = torch.autocast("cuda", dtype=torch.float16) if mode == "fp16" else nullcontext()
            with context:
                result = original_predict(*a, **kw)
            synchronize()
            parts["recognition_s"] = perf_counter() - start
            captured.update(result)
            return result

        stages = {}
        cache_before = evaluator_module.reference_cache_stats()
        if gpu:
            torch.cuda.reset_peak_memory_stats()
        with TemporaryDirectory(prefix="handsign-validation-") as directory:
            with patch("recognizer.predict_video", side_effect=predict), \
                 patch("recognizer._load_video", side_effect=decode), \
                 patch.object(model, "forward", side_effect=forward), \
                 patch("sign_eval.evaluator.calculate_dtw", side_effect=dtw), \
                 patch("sign_eval.evaluator.tracking_report", side_effect=tracking), \
                 patch.object(evaluator_module.SignEvaluator, "_recognition_status", recognition_gate):
                synchronize()
                start = perf_counter()
                result = api.evaluate_video(path.stem, path, Path(directory), timings=stages)
                synchronize()
                elapsed = perf_counter() - start
        cache_after = evaluator_module.reference_cache_stats()
        form = result.get("form") or {}
        recognition = result.get("recognition") or {}
        return {
            "request_id": request_id, "clip": path.name, "mode": mode, "warmup": warmup,
            "total_s": round(elapsed, 4),
            "stages": stages,
            "instrumented": {key: round(value, 4) if isinstance(value, float) else value
                             for key, value in parts.items()},
            "predicted_label": captured.get("predicted_label", recognition.get("predicted_label")),
            "confidence": captured.get("confidence", recognition.get("confidence")),
            "margin": captured.get("margin", recognition.get("margin")),
            "top5": captured.get("top_predictions"),
            "recognition_gate": recognition.get("status"),
            "status": result.get("status"), "evaluation_state": result.get("evaluation_state"),
            "decision_source": form.get("decision_source"), "score": form.get("score"),
            "region_scores": form.get("region_scores"),
            "form_status": form.get("status"),
            "comparison_distance": form.get("comparison_distance"),
            "tracking": result.get("tracking"),
            "allocated_after_bytes": torch.cuda.memory_allocated() if gpu else None,
            "peak_allocated_bytes": torch.cuda.max_memory_allocated() if gpu else None,
            "peak_reserved_bytes": torch.cuda.max_memory_reserved() if gpu else None,
            "rss_after_bytes": process_rss_bytes(),
            "cuda_free_after_bytes": torch.cuda.mem_get_info()[0] if gpu else None,
            "reference_cache_hits": cache_after["hits"] - cache_before["hits"],
            "reference_cache_misses": cache_after["misses"] - cache_before["misses"],
            "reference_cache_entries": cache_after["entries"],
        }

    for index in indices:
        clip = clips[index]
        if args.alternate_cache:
            mode = "fp16" if gpu and args.fp16_only else "fp32"
            for enabled in (False, True):
                os.environ["HANDSIGN_CACHE_REFERENCE_DTW"] = "1" if enabled else "0"
                record = measure(clip, mode, f"{index:03d}-warm-{mode}-cache_{int(enabled)}", warmup=True)
                record["cache_enabled"] = enabled
                records.append(record)
            for repetition in range(args.repeats):
                order = (True, False) if (repetition + int(args.reverse)) % 2 else (False, True)
                for enabled in order:
                    os.environ["HANDSIGN_CACHE_REFERENCE_DTW"] = "1" if enabled else "0"
                    record = measure(clip, mode, f"{index:03d}-r{repetition + 1}-{mode}-cache_{int(enabled)}")
                    record["cache_enabled"] = enabled
                    records.append(record)
            continue
        modes = ["fp32", "fp16"] if gpu and not scanning else ["fp32"]
        if args.fp16_only and gpu:
            modes = ["fp16"]
        if not scanning or index == indices[0]:
            for mode in modes:
                records.append(measure(clip, mode, f"{index:03d}-warm-{mode}", warmup=True))
        for repetition in range(1 if scanning else args.repeats):
            order = modes[::-1] if gpu and (repetition % 2 == int(not args.reverse)) else modes
            for mode in order:
                records.append(measure(clip, mode, f"{index:03d}-r{repetition + 1}-{mode}"))
    print(json.dumps({"torch": torch.__version__, "device": device, "cuda_runtime": torch.version.cuda,
                      "numpy": __import__("numpy").__version__, "records": records}, ensure_ascii=True))


if __name__ == "__main__":
    main()
