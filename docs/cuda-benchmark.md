# HandSign CUDA acceptance trial (2026-12-03)

## Environment

- CPU: `.venv-handsign/Scripts/python.exe`, Python 3.10.10, torch 2.14.1+cpu, NumPy 1.26.4.
- GPU: `C:/AISC/.venv-gpu/Scripts/python.exe`, Python 3.10.10, torch 2.14.1+cu126, CUDA **runtime 12.6**, GeForce RTX 2050 with 4096 MiB physical VRAM. The driver's CUDA 13.0 is distinct from the PyTorch runtime.
- The GPU environment has NumPy 2.2.6. `C:/AISC/.venv-gpu/Lib/site-packages/handsign_dependencies.pth` points to the CPU environment's site-packages to supply Transformers 4.57.6, MediaPipe 0.10.35, OpenCV 4.11.0, FastAPI and fastdtw, while keeping GPU torch first on `sys.path`. This is a **trial-only** arrangement: NumPy 2.2.6 violates `requirements.txt` (`numpy<2`). An attempted install of NumPy 1.26.4 failed because the package index was inaccessible. Provision a self-contained compatible environment before deployment. The CPU environment and torch wheels were not altered.
- Checkpoint, 16-frame VideoMAE sampling, reference data, DTW, calibration and scoring were unchanged. The 16 sampled frames are for VideoMAE only; form/DTW retains the full-rate trimmed landmark sequence.

## Reproduction

Run from `C:/AISC/HandSign` in PowerShell with other intensive jobs idle. The script synchronizes CUDA before and after timed calls, uses batch size 1, excludes the first forward and first pipeline call from warm statistics, and reports all samples with median/p95. FP16 autocast is a benchmark-local prediction override; production remains FP32.

```powershell
$clip = Get-ChildItem sample_videos -File -Filter '*.mp4' | Select-Object -Skip 1 -First 1
& .\.venv-handsign\Scripts\python.exe scripts\benchmark_inference.py --video $clip.FullName --label $clip.BaseName --repeats 7 --pipeline-repeats 7
& C:\AISC\.venv-gpu\Scripts\python.exe scripts\benchmark_inference.py --video $clip.FullName --label $clip.BaseName --repeats 7 --pipeline-repeats 7
```

## Measurements: `An ủi.mp4`

Seconds, seven warm samples per configuration. CPU and GPU ran sequentially in separate processes. The GPU FP16 pipeline followed GPU FP32 within its process; execution order and MediaPipe host-side variation can bias the end-to-end comparison. A seven-sample p95 is descriptive, not a service SLO.

| Mode | VideoMAE median / p95 | Pipeline median / p95 | First pipeline | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: | ---: |
| CPU FP32 | 4.2746 / 4.5045 | 4.2452 / 8.6798 | 11.0654 | n/a |
| GPU FP32 | 0.2065 / 0.2074 | 4.4066 / 5.6254 | 6.7742 | 420.04 / 484 MiB |
| GPU FP16 autocast | 0.0603 / 0.0610 | 2.0015 / 2.2661 | 1.9750 | 392.87 / 484 MiB |

GPU FP32 model inference is about 20.7 times faster than CPU FP32; GPU FP16 is about 3.4 times faster than GPU FP32. End-to-end FP32 medians (CPU 4.2452 vs GPU 4.4066) do **not** establish a stable GPU FP32 pipeline speedup. The GPU FP32 samples were `[4.5222, 4.3589, 6.0321, 4.4066, 4.6763, 3.1968, 1.8220]`; CPU samples were `[8.1853, 8.5619, 8.7303, 4.2452, 2.6481, 2.5280, 2.7782]`; GPU FP16 samples were `[1.8385, 1.8199, 2.0259, 2.3332, 2.1096, 1.9111, 2.0015]`. MediaPipe alone used 3.236 s in one GPU FP32 pipeline sample and 3.0374 s in one CPU sample. An interleaved, controlled trial is needed before choosing a deployment mode.

One direct CPU sample had video decode+sampling 0.3243 s, preprocessing 0.0669 s and reference-pair DTW 0.0084 s. The script separately records pipeline video decode, preprocessing, MediaPipe, video write, trim and combined recognition/form. It also wraps the evaluator's DTW calls without changing their arguments or return values. On three additional full-pipeline runs per mode, there were 18 DTW calls per request: total DTW median/p95 was CPU FP32 0.1132/0.1216 s, GPU FP32 0.1387/0.1564 s and GPU FP16 0.1181/0.1214 s. These are separate measurements from the seven-sample latency table. The model parameter was actually on `cuda:0`. Seven GPU FP32 pipeline requests ended at a stable 363,376,128 allocated bytes (346.54 MiB); no OOM occurred. Peak allocated/reserved are PyTorch allocator metrics, not total device usage.

## Parity and acceptance boundary

Direct VideoMAE FP32/FP16 agreed on the ordered top five: `An ủi`, `Bệnh nhân`, `Phục hồi`, `Biếu tặng`, `Tập luyện`. CPU FP32 top-one probability was 0.981162786, GPU FP32 0.981159985, GPU FP16 0.981163323; margins respectively 0.979257776, 0.979255155, 0.979258101. The maximum per-class GPU FP32/FP16 probability difference was 0.000005017. All seven responses per mode were `correct/SUCCESS`, with form score 88.98 and region scores left 84.10, right 88.36, face 100.00. The full pipeline mirrors and trims video; its recognition probability differs from the direct-video probe, so compare like with like.

The other sample `Ăn mừng` produced `not_scored/RECORD_AGAIN` in both CPU and GPU FP32 under the current required-hand gate: the required right hand was observed in 1/20 frames, despite recognition confidence around 0.98663. An older `correct` observation predates this gate. This clip does not establish score parity. No missing face requirement was inferred.

Targeted GPU-environment tests: `pytest -q tests/test_recognizer.py tests/test_api.py tests/test_evaluator_regions.py tests/test_face_metadata.py` yielded **19 passed, 12 subtests passed**. The earlier broad CPU acceptance suite was not repeated. `CUDA_VISIBLE_DEVICES=-1` in the GPU environment loaded the model on `cpu` and returned `correct/SUCCESS`, score 88.98, with no GPU allocation. FP16 is not enabled in production. Do not promote GPU solely on model timing or these two clips: the NumPy requirement is unmet, the scored set is small, and FP32 end-to-end speedup is unproven.
