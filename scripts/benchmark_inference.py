"""Small, fixed-clip benchmark; never downloads a model or changes scoring."""

import argparse
from contextlib import nullcontext
import io
import json
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory
import zipfile
from statistics import median
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import api
import sign_eval.evaluator as evaluator_module
from recognizer import NUM_FRAMES, _load_model, _load_video
from sign_eval.evaluator import SignEvaluator
from sign_eval.landmarks import calculate_dtw
from sign_eval.paths import REFERENCE_ARCHIVE


def timed(function, torch=None):
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    start = time.perf_counter()
    value = function()
    if torch is not None and torch.cuda.is_available():
        torch.cuda.synchronize()
    return value, round(time.perf_counter() - start, 4)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--pipeline-repeats", type=int, default=7)
    args = parser.parse_args()
    if not args.video.is_file() or args.repeats < 2 or args.pipeline_repeats < 1:
        parser.error("video must exist, repeats >= 2 and pipeline-repeats >= 1")
    (processor, model, torch), load_s = timed(_load_model)
    device = next(model.parameters()).device
    timing_torch = torch if device.type == "cuda" else None
    frames, decode_s = timed(lambda: _load_video(args.video, NUM_FRAMES))
    inputs, preprocess_s = timed(lambda: {
        key: value.to(device) for key, value in processor(frames, return_tensors="pt").items()
    }, timing_torch)

    def forward(half=False):
        precision = torch.autocast("cuda", dtype=torch.float16) if half else nullcontext()
        with torch.inference_mode(), precision:
            return torch.softmax(model(**inputs).logits.float(), dim=-1)[0].cpu()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    fp32, first_s = timed(forward, timing_torch)
    warm_times = [timed(forward, timing_torch)[1] for _ in range(args.repeats)]
    def summary(values):
        return {"median_s": round(median(values), 4),
                "p95_s": round(float(np.percentile(values, 95)), 4),
                "samples_s": values}
    def top_predictions(probabilities):
        values, indices = torch.topk(probabilities, k=min(5, probabilities.numel()))
        return [{"label": model.config.id2label[index.item()], "confidence": float(value)}
                for value, index in zip(values, indices)]
    fp32_predictions = top_predictions(fp32)
    result = {
        "video": args.video.name, "label": args.label,
        "torch": torch.__version__, "cuda_runtime": torch.version.cuda,
        "device": str(device), "model_load_s": load_s,
        "decode_and_sample_s": decode_s, "preprocess_s": preprocess_s,
        "model_first_s": first_s, "model_warm": summary(warm_times),
        "fp32_top_predictions": fp32_predictions,
        "fp32_margin": fp32_predictions[0]["confidence"] - fp32_predictions[1]["confidence"],
        "peak_vram_bytes_fp32": torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
        "peak_reserved_bytes_fp32": torch.cuda.max_memory_reserved() if device.type == "cuda" else None,
    }
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
        try:
            fp16, first_half_s = timed(lambda: forward(True), timing_torch)
            half_times = [timed(lambda: forward(True), timing_torch)[1] for _ in range(args.repeats)]
            delta = float((fp16 - fp32).abs().max())
            fp16_predictions = top_predictions(fp16)
            result["fp16_probe"] = {
                "model_first_s": first_half_s, "model_warm": summary(half_times),
                "peak_vram_bytes": torch.cuda.max_memory_allocated(),
                "peak_reserved_bytes": torch.cuda.max_memory_reserved(),
                "finite": bool(torch.isfinite(fp16).all()),
                "same_top_label": bool(fp16.argmax() == fp32.argmax()),
                "same_top5_labels": [p["label"] for p in fp16_predictions] == [p["label"] for p in fp32_predictions],
                "max_probability_delta": delta,
                "top_predictions": fp16_predictions,
                "margin": fp16_predictions[0]["confidence"] - fp16_predictions[1]["confidence"],
            }
        except RuntimeError as error:
            result["fp16_probe"] = {"error": type(error).__name__}

    evaluator = SignEvaluator()
    details = evaluator.calibration["labels"][args.label]
    names = details["reference_files"][:2]
    with zipfile.ZipFile(REFERENCE_ARCHIVE) as archive:
        sequences = [np.load(io.BytesIO(archive.read(f"{args.label}/{name}")), allow_pickle=False) for name in names]
    if len(sequences) == 2:
        _, result["reference_pair_dtw_s"] = timed(
            lambda: calculate_dtw(sequences[0], sequences[1], details["required_regions"])
        )
    pipeline_times, pipeline_outputs, pipeline_stages = [], [], []
    pipeline_dtw_times, pipeline_dtw_calls = [], []
    original_dtw = evaluator_module.calculate_dtw
    dtw_samples = []

    def timed_dtw(*args, **kwargs):
        started = time.perf_counter()
        try:
            return original_dtw(*args, **kwargs)
        finally:
            dtw_samples.append(time.perf_counter() - started)

    allocated_after_each = []
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()
    with TemporaryDirectory(prefix="handsign-benchmark-") as directory:
        _, pipeline_first_s = timed(
            lambda: api.evaluate_video(args.label, args.video, Path(directory)), timing_torch
        )
        for index in range(args.pipeline_repeats):
            stages = {}
            dtw_samples.clear()
            with patch("sign_eval.evaluator.calculate_dtw", side_effect=timed_dtw):
                output, elapsed = timed(
                    lambda: api.evaluate_video(args.label, args.video, Path(directory), timings=stages), timing_torch
                )
            pipeline_times.append(elapsed)
            pipeline_dtw_times.append(round(sum(dtw_samples), 4))
            pipeline_dtw_calls.append(len(dtw_samples))
            if device.type == "cuda":
                allocated_after_each.append(torch.cuda.memory_allocated())
            pipeline_stages.append(stages)
            tracking = output.get("tracking") or {}
            recognition = output.get("recognition") or {}
            pipeline_outputs.append({"status": output["status"],
                                     "evaluation_state": output.get("evaluation_state"),
                                     "predicted_label": recognition.get("predicted_label"),
                                     "confidence": recognition.get("confidence"),
                                     "margin": recognition.get("margin"),
                                     "form_score": output.get("form", {}).get("score"),
                                     "form_decision": output.get("form", {}).get("decision_source"),
                                     "region_scores": output.get("form", {}).get("region_scores"),
                                     "required_hand_fraction": tracking.get("required_hand_detected_fraction")})
    result["pipeline_first_s"] = pipeline_first_s
    result["pipeline_end_to_end"] = summary(pipeline_times)
    result["pipeline_outputs"] = pipeline_outputs
    result["pipeline_stages"] = pipeline_stages
    result["pipeline_dtw_s"] = summary(pipeline_dtw_times)
    result["pipeline_dtw_calls"] = pipeline_dtw_calls
    if device.type == "cuda":
        result["pipeline_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        result["pipeline_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
        result["pipeline_allocated_after_each_bytes"] = allocated_after_each
    if device.type == "cuda" and "error" not in result["fp16_probe"]:
        def predict_fp16(video_path, top_k=5):
            sampled = _load_video(video_path, NUM_FRAMES)
            batch = {key: value.to(device) for key, value in processor(sampled, return_tensors="pt").items()}
            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
                probabilities = torch.softmax(model(**batch).logits.float(), dim=-1)[0].cpu()
            ranked = top_predictions(probabilities)
            return {"predicted_label": ranked[0]["label"],
                    "confidence": ranked[0]["confidence"],
                    "margin": ranked[0]["confidence"] - ranked[1]["confidence"],
                    "top_predictions": ranked[:top_k]}

        half_pipeline_times, half_outputs, half_dtw_times, half_dtw_calls = [], [], [], []
        torch.cuda.reset_peak_memory_stats()
        with patch("recognizer.predict_video", side_effect=predict_fp16):
            with TemporaryDirectory(prefix="handsign-fp16-benchmark-") as directory:
                _, half_pipeline_first_s = timed(
                    lambda: api.evaluate_video(args.label, args.video, Path(directory)), timing_torch
                )
                for _ in range(args.pipeline_repeats):
                    dtw_samples.clear()
                    with patch("sign_eval.evaluator.calculate_dtw", side_effect=timed_dtw):
                        output, elapsed = timed(
                            lambda: api.evaluate_video(args.label, args.video, Path(directory)), timing_torch
                        )
                    recognition = output.get("recognition") or {}
                    half_pipeline_times.append(elapsed)
                    half_dtw_times.append(round(sum(dtw_samples), 4))
                    half_dtw_calls.append(len(dtw_samples))
                    half_outputs.append({"status": output["status"],
                                         "evaluation_state": output.get("evaluation_state"),
                                         "predicted_label": recognition.get("predicted_label"),
                                         "confidence": recognition.get("confidence"),
                                         "margin": recognition.get("margin"),
                                         "form_score": output.get("form", {}).get("score"),
                                         "region_scores": output.get("form", {}).get("region_scores")})
        result["fp16_probe"]["pipeline_first_s"] = half_pipeline_first_s
        result["fp16_probe"]["pipeline_end_to_end"] = summary(half_pipeline_times)
        result["fp16_probe"]["pipeline_outputs"] = half_outputs
        result["fp16_probe"]["pipeline_dtw_s"] = summary(half_dtw_times)
        result["fp16_probe"]["pipeline_dtw_calls"] = half_dtw_calls
        result["fp16_probe"]["pipeline_peak_vram_bytes"] = torch.cuda.max_memory_allocated()
        result["fp16_probe"]["pipeline_peak_reserved_bytes"] = torch.cuda.max_memory_reserved()
    print(json.dumps(result, ensure_ascii=True, indent=2))


if __name__ == "__main__":
    main()
