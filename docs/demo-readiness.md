# HandSign GPU environment and demo acceptance — 2026-12-03

> This records the earlier failed environment and benchmark history. The later isolated GPU acceptance is in `docs/gpu-isolated-acceptance.md`; its PASS/READY decisions supersede the historical status below.

## GPU recheck after NumPy/Pillow repair (later on 2026-12-03)

NumPy is now **1.26.4** and Pillow **11.3.0**, both located inside `C:\AISC\.venv-gpu` and within the project requirements. CUDA PyTorch 2.14.1+cu126 ran a real batch-1 CUDA convolution on `cuda:0`; this is **not** a VideoMAE inference result. `include-system-site-packages=false`, no CPU venv path in `sys.path`, and the old cross-venv `.pth` remains absent. The GPU venv still lacks `fastdtw`, `mediapipe`, `opencv-contrib-python`, `transformers`, `huggingface-hub`, `fastapi`, `uvicorn`, and `python-multipart`. `verify_gpu_environment.py` therefore **FAIL**; `pip check` alone says no broken installed packages because missing project packages are not inspected by pip check. `import api` in the GPU venv fails at `fastapi`. The CPU venv still meets all requirements (`pip install --dry-run --no-index -r requirements.txt`), and one actual CPU sample gave `SUCCESS`/86.61 with warm-up 8.979 s and later request 7.152 s.

In this recheck, DNS lookup for `pypi.org` was denied, an HTTPS HEAD to the official simple index failed before TLS with “No such host is known”, and `pip install --dry-run --index-url https://pypi.org/simple --retries 0` could not resolve `fastdtw`. Pip has no configured custom index or proxy. `pip cache list` contains no built wheels, and no nonzero `.whl` file exists under `C:\AISC`. No SSL verification was disabled, no unsupported package-copy installation was attempted, and CPU venv packages were not borrowed. Install the eight missing dependencies using the official index **from a Windows session with working DNS/HTTPS**, then run the verifier with `--model`, relevant tests, seven-clip benchmark and CPU fallback again. The GPU demo and production gates below remain **NOT READY**. The previous sections retain the original trial data and original environment diagnosis for provenance; their NumPy/Pillow versions describe the earlier state, not this recheck.

## Decision

**GPU dependency FAIL; GPU DEMO_READY = NO; GPU PRODUCTION_READY = NO.** The isolated GPU venv has CUDA PyTorch 2.14.1+cu126, NumPy 2.2.6 and Pillow 12.3.0; the project requires `numpy>=1.26,<2` and `Pillow>=10,<12`. The earlier GPU trials borrowed OpenCV, MediaPipe, Transformers and other packages from the CPU venv through `handsign_dependencies.pth`. That link was removed. `include-system-site-packages=false` and the GPU process no longer has the CPU venv on `sys.path`; GPU backend imports now fail until its own dependencies are installed. A successful `pip check` on a partially installed environment is not proof that `requirements.txt` is satisfied. Run `scripts/verify_gpu_environment.py --model` after installing to check origins, imports, CUDA tensor and checkpoint placement.

The CPU venv remains independent and functional. For a controlled demonstration with the **existing sample clips**, use CPU FP32 with `HANDSIGN_CACHE_REFERENCE_DTW=1` and `HANDSIGN_REUSE_LANDMARKERS=0`. This is an opt-in demo configuration, not a production default. Cache stays off by default. The GPU settings below are historic measurements, **not an executable recommendation in the current GPU venv**.

## Network and install blocker

Python 3.10.10 in `C:\AISC\.venv-gpu`, pip has no global/user/site `pip.ini`, proxy, or custom package index. Both `pypi.org` and `files.pythonhosted.org` fail DNS resolution (Windows access denied / `getaddrinfo` 11001). HTTPS HEAD requests failed before TLS, so the host has **not** demonstrated working HTTPS to official PyPI. The previously located local NumPy wheel is 0 bytes and invalid; do not use it. Do not disable SSL verification or attach another venv through a `.pth` file.

The official NumPy 1.26.4 Windows x64 CPython 3.10 wheel is `numpy-1.26.4-cp310-cp310-win_amd64.whl` (15.8 MB, SHA-256 `b97fe8060236edf3662adfc2c633f56a08ae30560c56310562cb4f95500022d5`). Once DNS/HTTPS works on the Windows machine, use a PowerShell session:

```powershell
$GPU_PY = 'C:\AISC\.venv-gpu\Scripts\python.exe'
Resolve-DnsName pypi.org
Invoke-WebRequest -Method Head https://pypi.org/simple/numpy/
$NUMPY_RELEASE = Invoke-RestMethod https://pypi.org/pypi/numpy/1.26.4/json
$NUMPY_WHEEL = $NUMPY_RELEASE.urls | Where-Object filename -eq 'numpy-1.26.4-cp310-cp310-win_amd64.whl'
Invoke-WebRequest -Method Head $NUMPY_WHEEL.url
& $GPU_PY -m pip config debug
& $GPU_PY -m pip install --index-url https://pypi.org/simple --only-binary=:all: --no-deps 'numpy==1.26.4'
& $GPU_PY -m pip install --dry-run --index-url https://pypi.org/simple -r 'C:\AISC\HandSign\requirements.txt'
# Review the dry run: it must leave the existing CUDA torch installed.
& $GPU_PY -m pip install --index-url https://pypi.org/simple -r 'C:\AISC\HandSign\requirements.txt'
& $GPU_PY -m pip check
& $GPU_PY 'C:\AISC\HandSign\scripts\verify_gpu_environment.py' --model
```

If Windows cannot reach PyPI, transfer **official, compatible wheels** via a trusted machine with working HTTPS; verify wheel hash and nonzero size before `pip install --no-index --find-links <trusted-wheel-directory> ...`. A single NumPy wheel does not supply the other missing requirements. Do not replace CUDA torch blindly. After restoring dependencies, rerun the seven-clip A/B/C/D acceptance in the isolated GPU venv; old GPU results alone cannot close this gate.

## Cache correctness

The optional, locked, 64-entry process cache stores only the leave-one-out reference distribution, not learner distances. The shared key includes calibration file SHA-256; label; ordered regions; top-k; every ordered template's name, shape, dtype and landmark SHA-256; NumPy and fastdtw versions; the region indices and a fingerprint of the relevant validation, normalization, loading and DTW code and defaults. A change to any of these invalidates reuse. The per-evaluator cache also checks these values when enabled. Stored arrays are frozen and copied on retrieval. Cache does not remove templates or alter the scoring formula; a fresh process starts cold. Concurrent requests remain safe, though simultaneous misses may redundantly compute the same entry.

`Băn khoăn` has 31 templates: 465 reference-to-reference DTWs and 31 learner-to-reference DTWs on the first request, then 31 on warm requests. With the current-protocol CPU two-clip smoke, `Băn khoăn` cache-off warm-ups and requests made 496 calls each; first cache-on warm-up made 496 calls with one miss; two subsequent cache-on requests made 31 calls with one hit each. Score remained 92.28. The missing-landmark `Chúng ta` clip remained `not_scored`, with zero DTWs in both modes. Targeted unit tests exercise a changed template within the same evaluator, changed top-k, changed DTW distance implementation and normalization, then an exact-value comparison to the uncached distribution.

After the final key change, a further CPU single-clip smoke confirmed first cache-on request was a miss and the next two were hits. Cold warm-up times were 15.805 s off and 12.214 s on; the two later measured requests had median 12.130 s off and 8.005 s on. All six requests kept score 92.28. This single-clip recheck confirms functioning cache instrumentation, not a new seven-clip speed claim.

## End-to-end benchmark (seconds, median / p95)

These **historical trial** results were recorded before GPU isolation was repaired. Seven real project sample clips, three measured alternating cache-off/cache-on pairs per clip and mode after warm-up; A/B were paired in one CPU process, C and D are separate GPU processes. Cross-process MediaPipe and host timing varied, so comparing C against D is descriptive rather than a controlled precision speedup. Raw per-request measurements include min/max, stage timings and outputs in `artifacts/gpu_validation/`; paired summary is `cache_trial_summary.json`. Cache pool for MediaPipe was disabled.

| Clip | A CPU FP32 off | B CPU FP32 on | C GPU FP32 on | D GPU FP16 on |
| --- | ---: | ---: | ---: | ---: |
| An ủi | 8.784 / 9.005 | 8.610 / 9.148 | 4.747 / 4.758 | 4.534 / 4.552 |
| Biết | 7.702 / 8.757 | 7.503 / 7.601 | 3.542 / 3.716 | 3.770 / 3.846 |
| Băn khoăn | 11.621 / 11.841 | 8.034 / 8.205 | 1.620 / 2.102 | 4.101 / 4.165 |
| Chúng ta | 3.173 / 3.191 | 3.147 / 3.539 | 1.643 / 3.017 | 1.261 / 1.320 |
| Con gấu | 7.199 / 7.521 | 7.239 / 7.365 | 3.780 / 3.810 | 3.355 / 3.407 |
| Cơ thể | 8.748 / 9.099 | 9.095 / 9.208 | 4.927 / 5.200 | 5.009 / 5.215 |
| Lây bệnh | 9.419 / 9.520 | 8.884 / 8.987 | 5.565 / 5.737 | 4.947 / 5.006 |

An independent five-pair GPU FP32 Băn khoăn trial gave 7.901 / 8.391 s off and 4.228 / 5.085 s on; DTW median 3.769 to 0.240 s, calls 496 to 31. Its absolute timing differs substantially from the seven-clip GPU FP32 run, confirming host variability. In a later GPU FP16 **single-clip** cold/warm protocol smoke, cold off/on warm-ups were 11.202 / 7.906 s (both 496 DTWs); three warm cache-off requests had median 7.645 s (496 each), cache-on median 4.138 s (31 each), hit/miss counts 0/1 on first cache-on and 1/0 subsequently. This does not substitute for diversity across clips.

Cache-off/on output parity was 21/21 CPU, 21/21 GPU FP32, 21/21 GPU FP16, plus 5/5 additional GPU FP32 pairs. These compared top-5 probabilities, margin, total and regional scores, comparison distance, status and decision. In the GPU trial, `Băn khoăn` score 92.28 (right hand 92.14, face 92.83), and cache did not alter it. Missing landmark clips stayed without a numeric score; a real learner `NEEDS_REVIEW` clip and concurrent production traffic are not established by this seven-clip set. CPU fallback was exercised in the previous CUDA trial by hiding CUDA; the current executable fallback is the separate CPU venv.

Peak PyTorch VRAM allocated: C 681,291,264 bytes (reserved 757,071,872); D 652,799,488 bytes (reserved 738,197,504). Minimum free VRAM after D requests was 2,696,308,327 bytes. There was no OOM in 56 sequential requests per GPU mode. D RSS started at 1,615,237,120 bytes, peaked at 1,721,847,808 and ended at 652,328,960; no monotonic growth in that bounded run. CPU RSS peaked at 993,574,912 bytes. These are not soak or concurrency results. On cache-warm Băn khoăn in the GPU FP16 trial, MediaPipe (~2.87 s median) dominated the 0.22 s DTW; video sampling and model were smaller. The landmarker pool gave no stable end-to-end gain and stays off.

## Acceptance gates

| Gate | Result |
| --- | --- |
| CPU sample demo with cache | Suitable for a controlled demo, with cold-label latency expected; CPU fallback is available through the CPU environment. |
| GPU demo on RTX 2050 | **NOT READY:** GPU venv missing project dependencies; NumPy and Pillow are outside the required ranges after removing cross-venv borrowing. |
| Production | **NOT READY to promote GPU/cache:** isolated environment retest, more representative learner recordings, real review cases, concurrent-load and soak tests, resource monitoring/cleanup are outstanding. Keep current production CPU configuration and default-off cache. |

The final changed-code targeted run passed **7 tests and 12 subtests** (`tests/test_runtime_optimizations.py`, `tests/test_evaluator_regions.py`); CPU `pip check` and an offline requirements dry run passed. The isolated GPU dependency verifier failed, as expected. Previously accepted unrelated tests were not rerun.

No checkpoint, reference templates, scoring formula, CPU venv, or training code was modified. No commit/push.
