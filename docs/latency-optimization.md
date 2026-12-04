# HandSign request-latency optimization trial — 2026-12-03

> Historical GPU trial: the cross-venv `.pth` used for these measurements was removed later on 2026-12-03. See `docs/demo-readiness.md` for the current isolated-environment status, Pillow mismatch, expanded cache invalidation, and acceptance decision. The GPU measurements below cannot establish readiness for the present venv.

## Decision

**Dependency: FAIL.** The GPU trial environment `C:/AISC/.venv-gpu` still has NumPy 2.2.6 against `requirements.txt`'s `numpy>=1.26,<2`, and imports other packages via a `.pth` link into the CPU environment. PyPI DNS resolution fails (`getaddrinfo` 11001); the only located local NumPy 1.26.4 wheel was a zero-byte placeholder. `pip check` reports no broken installed metadata, but `pip install --dry-run --no-index -r requirements.txt` fails at NumPy. No TLS checks were disabled, no CPU environment packages were modified, and GPU deployment is **not ready**.

Two optimizations were implemented behind independent **off-by-default** environment flags:

| Flag | Change | Outcome |
| --- | --- | --- |
| `HANDSIGN_CACHE_REFERENCE_DTW=1` | A bounded 64-entry, thread-protected process cache for a reference-reference leave-one-out distribution. Key includes calibration digest, label, ordered regions, top-k, and SHA-256 of **every** reference array. Returns a copy. | Validated; substantial benefit after the first request for labels with many templates. |
| `HANDSIGN_REUSE_LANDMARKERS=1` | Hold the three MediaPipe task objects across evaluations; a lock serializes entire use per video. Close at API shutdown or process exit. | Correctness passed, but no stable end-to-end improvement was established; leave off. |

No checkpoint, frame sampling, reference, template count or scoring formula was changed. The desktop webcam already constructs task objects once per capture session. The API created three task objects **once per video**, outside the per-frame loop; it did not construct them each frame. The API does not use pose detections for scoring, although its shared constructor creates a pose task. Reuse removes video-level initialization (roughly 0.3–0.4 seconds in isolated trials), not the per-frame MediaPipe cost. The default `create_landmarkers` path remains available.

## DTW cause and exactness

The `Băn khoăn` calibration has 31 reference templates, selected regions `right_hand` and `face`, and top-k 3. Each scoring request previously ran 31 user-reference DTWs plus $31\times30/2=465$ reference-reference DTWs, totaling **496**. `SignEvaluator` was reconstructed per request, so its instance cache did not survive. After a first request primes the process cache, subsequent requests still compare the learner to **all 31** templates and perform 31 DTWs; the 465 identical reference-reference comparisons are reused. A cold first request for this label still pays the original cost. Unit tests verify 465 calls then zero reference-reference calls in a second evaluator, exact array equality to uncached computation, and invalidation when even one reference landmark changes. The cache is capped to 64 derived arrays and never keys by path alone.

## Paired before/after end-to-end (seconds)

The same seven existing project sample clips were used. For each clip and mode, cache off/on ran in the **same process**, each had one warm-up, and the order alternated across three measured pairs. An additional GPU FP32 `Băn khoăn` run had five measured pairs. Precision is unchanged within each pair; the MediaPipe reuse flag was off. Values are **median off → on**; request-level min/max, p95, stage times and memory are in `artifacts/gpu_validation/cache_trial_summary.json` and the raw paired JSONs. With only three pairs per clip, small differences are noise, not evidence of an improvement.

| Clip | CPU FP32 | GPU FP32 | GPU FP16 | Observed decision |
| --- | ---: | ---: | ---: | --- |
| An ủi | 8.7841 → 8.6104 | 4.5605 → 4.7467 | 4.6126 → 4.5344 | SUCCESS, 88.98 |
| Biết | 7.7023 → 7.5027 | 3.8350 → 3.5418 | 3.7374 → 3.7702 | RECORD_AGAIN, no score |
| Băn khoăn | **11.6209 → 8.0335** | **2.5026 → 1.6197** | **7.6353 → 4.1012** | SUCCESS, 92.28 |
| Chúng ta | 3.1734 → 3.1467 | 1.1876 → 1.6426 | 1.6603 → 1.2609 | RECORD_AGAIN before VideoMAE |
| Con gấu | 7.1993 → 7.2389 | 3.5883 → 3.7797 | 3.1867 → 3.3549 | SUCCESS, 88.07 |
| Cơ thể | 8.7483 → 9.0947 | 5.0149 → 4.9265 | 4.9708 → 5.0094 | incorrect_label, no score |
| Lây bệnh | 9.4188 → 8.8839 | 5.1561 → 5.5649 | 4.9467 → 4.9465 | SUCCESS, 84.90 |

An additional `Băn khoăn` GPU FP32 five-pair run yielded **7.9008 → 4.2282 s** median, p95 **8.3905 → 5.0848 s**. Reference caching reduced that run's median DTW **3.7686 → 0.2401 s** and calls **496 → 31**. The full seven-clip GPU FP32 run saw its own DTW median **0.9555 → 0.0660 s** on `Băn khoăn`. This large absolute difference between runs, even with the same video and device, demonstrates host timing variability; use each within-process pair for causal attribution. GPU FP16 median DTW was **3.7375 → 0.2184 s** in its paired run; CPU DTW likewise fell from roughly **3.7–4.1 s** to **0.18–0.23 s**. The end-to-end gain on this particular label is backed by adjacent comparisons; it must not be extrapolated to labels without reference-reference work. For `Chúng ta`, no VideoMAE or DTW runs after an early quality gate, so changes in total time are host-side variance.

## MediaPipe result and parity

With landmarker reuse off, its measured creation stage was typically **0.3–0.4 s per video** (one outlier 0.927 s). With reuse on, subsequent acquisition was near zero. Per-frame MediaPipe nevertheless varied from under 1 s to 2–3 s for some clips across separate long runs, including when reuse was **off**. Thus cross-process latency changes cannot be attributed to the pool. Full GPU runs with both flags had **14/14** exact matching before/after output pairs, but some end-to-end medians worsened. The pool remains experimental and disabled by default.

Cache off/on paired parity was **21/21 CPU**, **21/21 GPU FP32**, **21/21 GPU FP16**, plus **5/5 GPU FP32** in the additional `Băn khoăn` trial, including top-5 probabilities, margin, tracking, `comparison_distance`, score, regional scores, status and decision. Missing-landmark clips `Biết` and `Chúng ta` retained `RECORD_AGAIN` without a numeric score. This validates the tested sample outputs, not all possible learner recordings or a real-video `NEEDS_REVIEW` case.

The GPU FP16 seven-clip paired process completed 56 sequential requests, peak PyTorch allocated **652,799,488 bytes**, reserved **738,197,504 bytes**, minimum free device memory after requests **2,696,308,327 bytes**, no CUDA OOM. The analogous GPU FP32 process completed 56 requests with peak allocated **681,291,264 bytes** and reserved **757,071,872 bytes**, also without OOM. The FP16 process working set (including native allocations) was **1,615,237,120 bytes** after its first request, peaked at **1,721,847,808**, and ended at **652,328,960**; no monotonic growth in this run. CPU paired process also completed 56 requests; working set started **772,124,672**, peaked **993,574,912**, and ended **849,666,048** bytes. These finite runs do not prove long-term leak freedom, especially for the disabled pool. With `CUDA_VISIBLE_DEVICES=-1` in the CUDA PyTorch environment, the post-change fallback ran on CPU, produced `correct`/92.28 and 496 → 31 DTWs with cache enabled, with no CUDA allocations.

Targeted CPU tests: **16 passed, 12 subtests passed**, plus the updated two optimization tests **2 passed**. Targeted GPU tests after changes: **18 passed, 12 subtests passed**. No broad previously accepted suite was repeated. The benchmark scripts synchronize CUDA around each VideoMAE forward and entire request, keep per-request IDs, and retain cold/warm samples separately. The previous CPU/GPU baseline has substantial cross-process MediaPipe and CPU timing variance; paired off/on results above are the primary evidence for this optimization.

## Configuration recommendation

- **Demo now:** existing CPU FP32 environment with `HANDSIGN_CACHE_REFERENCE_DTW=1` is the conservative speed option, particularly for `Băn khoăn`. Keep `HANDSIGN_REUSE_LANDMARKERS` off. The first request to a label still incurs cache population; warm a legitimate label if the demo requires predictable latency. GPU FP16 remains an engineering trial while the environment violates requirements.
- **Production now:** retain the current CPU FP32 deployment and default-off flags. Before opting into the cache, validate additional real learner recordings and review states and monitor a longer multi-request soak. Do not promote the GPU environment until NumPy `<2` and dependency isolation are fixed, then repeat parity and end-to-end acceptance in that environment.

No model training, score changes, commit or push occurred.
