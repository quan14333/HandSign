# HandSign FP16 validation / deployment decision (2026-12-03)

**Decision: NOT READY.** Keep the existing production CPU environment and FP32 scoring path. GPU FP16 is a measured trial, not a deployed setting. No checkpoint, sampling rate, calibration or scoring logic was changed.

## Environment: FAIL for deployment

The GPU environment is `C:/AISC/.venv-gpu/Scripts/python.exe` (Python 3.10.10, torch 2.14.1+cu126, PyTorch CUDA runtime 12.6, RTX 2050 4096 MiB). The model actually executed on `cuda:0`. NumPy, OpenCV, MediaPipe, torch and Transformers imported and ran smoke operations; `pip check` printed `No broken requirements found`. That command checks installed distribution metadata and **does not** establish conformity to HandSign's standalone `requirements.txt`. GPU NumPy is 2.2.6 while `requirements.txt` requires `>=1.26,<2`. The GPU environment borrows other dependencies through a `.pth` path to the CPU environment, so it is not self-contained.

`pip -vv index versions numpy --index-url https://pypi.org/simple --retries 0 --timeout 6` failed at DNS resolution of `pypi.org` (`getaddrinfo failed`, Windows error 11001), before any wheel compatibility or TLS check. No SSL verification was disabled. An apparent local 1.26.4 wheel was 0 bytes and failed ZIP validation and pip install. `pip install --dry-run --no-index -r requirements.txt` likewise could not satisfy NumPy `<2`. The CPU environment was not modified. Obtain a valid trusted NumPy 1.26.4 Windows cp310 wheel or restore DNS, then install remaining requirements in an independent GPU environment and repeat dependency tests before deployment.

## Benchmark audit

`scripts/validate_fp16_suite.py` selected seven distinct existing labeled sample videos after a one-pass discovery of 20 initial and 16 spread-out clips. Each selected clip had its own warm-up; GPU FP32 and FP16 order alternated across three repeats. CPU ran three repeats independently. Each request ID records its own total, decode, preprocessing, MediaPipe, file write, trim, recognition/form, synchronized VideoMAE forward, actual evaluator DTW calls, quality/recognition gate time, score and GPU allocator statistics. GPU FP16 wraps the **original** `recognizer.predict_video` with autocast, retaining its frame sampling and top-k logic. CUDA is synchronized before/after timed forward and whole-request calls. The CPU and GPU runs were sequential, so host thermal/load effects remain a limit. p95 from only three samples is descriptive.

The previous CPU VideoMAE median 4.2746 s and pipeline median 4.2452 s came from different sets of calls; their medians must not be added or compared as nested timings. The pipeline calls `evaluate_recording`, which calls VideoMAE on the mirrored, hand-trimmed video unless it returns early from the quality gate. `_load_model` caches weights, **not** prediction outputs. In this suite, request `016-r1-fp16` returned `RECORD_AGAIN` after MediaPipe with `videomae_s=0` and zero DTW calls; `000-r1-fp16` took 4.1851 s end-to-end, including 0.2197 s synchronized VideoMAE, 3.0734 s MediaPipe and 0.1159 s for 18 DTW calls. This explains why some pipeline calls legitimately have no model inference and why independent component medians are not additive.

## Fixed-suite latency (seconds)

Each cell is **median / p95** of three post-warm-up requests. Full min/max and request IDs are in `artifacts/gpu_validation/summary.json` and the raw CPU/GPU JSON files. `artifacts/gpu_validation/manifest.json` fixes the seven source clips by SHA-256 and size, avoiding index drift if the folder changes. Video names are project filenames, not independent expert confirmation that every performance is correct.

| Clip | CPU FP32 | GPU FP32 | GPU FP16 | Observed state / score |
| --- | ---: | ---: | ---: | --- |
| An ủi | 4.0459 / 6.8804 | 4.4487 / 4.6865 | 4.8034 / 4.8354 | SUCCESS / 88.98 |
| Biết | 7.5550 / 8.2528 | 3.8834 / 3.9371 | 4.0638 / 4.4057 | RECORD_AGAIN / no score |
| Ban khoan | 12.5877 / 18.0275 | 3.1036 / 3.2163 | 2.8583 / 3.1301 | SUCCESS / 92.28 |
| Chúng ta | 3.4079 / 3.9224 | 0.9884 / 1.0338 | 1.0082 / 1.0329 | RECORD_AGAIN before model / no score |
| Con gấu | 7.4232 / 7.4443 | 1.3073 / 2.5898 | 1.1277 / 1.1826 | SUCCESS / 88.07 |
| Có thể | 8.8530 / 9.6096 | 5.0246 / 5.1025 | 4.7873 / 5.0069 | incorrect_label / no score |
| Lấy bệnh | 9.1875 / 9.4268 | 5.3721 / 5.3978 | 5.2008 / 5.2170 | SUCCESS / 84.90 |

GPU FP16 was faster than GPU FP32 in the per-clip median on five of seven videos; it was slower on `An ủi` and `Biết`. The `Chúng ta` CPU/GPU difference cannot be attributed to CUDA inference, because no model ran in that path. Do not interpret the CPU/GPU differences as a controlled hardware-only speedup: the GPU process uses NumPy 2.2.6 and borrowed packages, and processes were not interleaved. End-to-end FP16 benefit is therefore **not established consistently**.

## Parity, memory and coverage

Across 21 CPU/GPU FP32/GPU FP16 triplets: 21/21 same top-1, ordered top-5, state, form status, total score and region scores. Maximum top-5 probability difference across paired modes was 0.000496; maximum margin difference 0.000796. `Con gấu` had the most ambiguous tested prediction: FP32 top-one 0.487609, margin 0.392238; FP16 top-one 0.487113, margin 0.391569. `Lấy bệnh` stayed at 84.90 in all modes, close to the form-status threshold at 85. These are observed tolerances on these clips, not universal FP16 error bounds. `NEEDS_REVIEW` did not occur naturally among the 36 sampled videos. The existing missing-face evaluator test exercises `NEEDS_REVIEW` without a numeric penalty, but it is not a real-video FP16 parity trial.

Maximum PyTorch peak allocated across the GPU suite was 662,023,680 bytes (631.35 MiB); peak reserved was 738,197,504 bytes (704 MiB). No OOM occurred. Allocated bytes after the first/last requests were 363,376,128 / 373,009,920, with intermediate increases and later decreases; the short sequence does not establish the absence of a long-run leak. These allocator numbers exclude driver/MediaPipe/other-process use. The prior masked-CUDA fallback smoke in the GPU environment ran on CPU and returned SUCCESS and 88.98 points. The GPU environment currently remains dependency-incompatible.

## Actual bottlenecks and next experiments

For active-model requests, the per-request component medians (reported separately, never summed) were CPU/GPU FP32/GPU FP16: MediaPipe 2.6891/2.8879/3.1244 s; synchronized VideoMAE 4.2330/0.4405/0.2645 s; DTW 0.1218/0.1089/0.0798 s. This pooled view hides clip-specific costs: `006-r1-fp16` (`Ban khoan`) spent 1.0634 s in **496 DTW calls** in a 2.7900 s request. Its recognition/form stage was 1.4987 s. `045-r1-fp16` (`Lấy bệnh`) spent 3.9507 s in MediaPipe, versus 0.2271 s in VideoMAE and 0.1904 s in DTW. Typical video decode, preprocessing, write and trim stage values were on the order of 0.01, 0.01, 0.02 and 0.05 s. Tracking/recognition status checks were around 0.0003 s. The local pipeline has no database step; it writes video, landmark NPZ and evaluation JSON. The harness does not isolate NPZ/JSON serialization, reference loading or the arithmetic of score aggregation individually; they are included in the request total or recognition/form residual, not claimed as precise component timings.

1. **Investigate reference-pair DTW reuse.** `Ban khoan` recomputes a reference distribution for each new evaluator instance, causing hundreds of DTW calls. First verify that a read-only cache keyed by calibration digest and required regions preserves byte-for-byte distances and scores; measure paired latency before considering a change.
2. **Profile/reuse MediaPipe landmarkers.** It dominates several FP16 requests. Prototype persistent landmarker lifecycle with thread-safety and per-frame landmark parity checks, then measure end-to-end gain. Preserve all frames used by DTW.

No optimization above was implemented. Before a READY decision: resolve the dependency mismatch; validate real `NEEDS_REVIEW` video and a broader set of near-boundary learner recordings with verified labels; repeat controlled CPU/FP32/FP16 paired benchmarking in the compatible environment; and soak-test longer sequential/concurrent requests with actual total-device VRAM monitoring. No commit or push was made.
