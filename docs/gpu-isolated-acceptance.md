# HandSign isolated GPU acceptance — 2026-12-03

## Status and configuration

**Environment PASS; fixed-sample GPU demo READY; production NOT READY.** The actual GPU venv `C:\AISC\.venv-gpu` (Python 3.10.10) now satisfies all of `requirements.txt`: NumPy 1.26.4, Pillow 11.3.0, torch 2.14.1+cu126, CUDA runtime 12.6, OpenCV 4.11.0.86, MediaPipe 0.10.35, fastdtw 0.3.4, Transformers 4.57.6, huggingface-hub 0.36.2, FastAPI 0.162.5, uvicorn 0.54.0, python-multipart 0.0.32. `pip check` PASS; `scripts/verify_gpu_environment.py --model` PASS, including module origins under the GPU venv, no CPU venv in `sys.path`, `include-system-site-packages=false`, CUDA tensor and local VideoMAE checkpoint placed on `cuda:0`. The CPU venv was not changed.

The API default remains GPU FP32. The new optional `HANDSIGN_GPU_PRECISION=fp16` enables autocast around the recognizer forward only when its model is on CUDA; with CUDA hidden it uses CPU FP32. For the curated demo, use this opt-in flag, `HANDSIGN_CACHE_REFERENCE_DTW=1`, and `HANDSIGN_REUSE_LANDMARKERS=0`. Restart backend after setting flags and warm the model before a live presentation. The reference cache is still off by default for other deployments; landmarker pool stays off. No checkpoint, template, video, sampling resolution or scoring formula was changed.

## Seven-clip latency (seconds, median / p95)

The same seven sample video hashes in `artifacts/gpu_validation/manifest.json` were used. CPU ran in its unchanged CPU venv; GPU ran in the newly isolated GPU venv. Cache was on, MediaPipe pool off. Each clip/mode had a warm-up and three measured requests; GPU mode order was alternated. CUDA was synchronized around VideoMAE and entire request. These are independent CPU/GPU processes, not a simultaneous A/B: host and MediaPipe timing shifted between runs. Request IDs, min/max, stages, predictions, memory and tracking are preserved in `cpu_isolated_suite.json`, `gpu_isolated_suite.json` and `isolated_suite_summary.json`.

| Clip | CPU FP32 | GPU FP32 | GPU FP16 | State |
| --- | ---: | ---: | ---: | --- |
| An ủi | 2.812 / 3.003 | 4.510 / 4.605 | 4.188 / 4.250 | SUCCESS, 88.98 |
| Biết | 2.558 / 2.619 | 3.692 / 3.721 | 3.573 / 3.667 | RECORD_AGAIN, no score |
| Băn khoăn | 2.683 / 2.835 | 1.489 / 1.601 | 1.344 / 1.404 | SUCCESS, 92.28 |
| Chúng ta | 1.106 / 1.161 | 1.065 / 1.157 | 1.045 / 1.055 | RECORD_AGAIN, no score |
| Con gấu | 2.442 / 2.597 | 1.288 / 1.299 | 1.073 / 1.139 | SUCCESS, 88.07 |
| Cơ thể | 3.196 / 3.227 | 1.679 / 1.835 | 1.517 / 1.590 | incorrect_label, no score |
| Lây bệnh | 3.247 / 3.340 | 1.805 / 1.839 | 1.651 / 1.678 | SUCCESS, 84.90 |

GPU FP16 was faster than GPU FP32 in 7/7 clip medians and faster than CPU in 5/7; CPU was faster on An ủi and Biết. An independent paired cache trial ran slower in absolute terms, especially on FP16, confirming cross-process host variability. Do not combine component medians from different requests or generalize this small, fixed suite to all learner videos. On scored active requests the median VideoMAE stage was 1.402 s CPU, 0.269 s GPU FP32, 0.109 s GPU FP16. Median MediaPipe was 0.992 / 1.149 / 1.153 s respectively. MediaPipe dominates the measured warm FP16 path.

Separate cold process measurement on An ủi: model load **32.085 s**; first FP32 model forward 1.043 s vs warm median 0.207 s; first FP16 forward 0.405 s vs warm median 0.060 s. First pipeline request *after model loading* was 7.144 s FP32 and 4.454 s FP16 in that process. The table above excludes model startup; `api.lifespan` loads the model before serving. These cold data are one process and one video, not a cold-start distribution.

## Parity, cache and memory

There were **21/21 paired repeats** with the same CPU/GPU top-1 label, top-5 ordering, overall score, per-region scores, state and form decision. Maximum top-1 probability difference was 0.000496; maximum margin difference 0.000796; maximum top-5 probability difference 0.000496. The scored `An ủi` API result under the opt-in FP16 flag returned `SUCCESS`/88.98, left hand 84.10, right hand 88.36, face 100.00. Two consecutive FP32 HTTP uploads also returned 200/88.98; FP16 upload returned 200/88.98 on `cuda:0`. The server started with the local model on CUDA, served `/lessons` (100 labels), and shut down cleanly. No OOM or scoring exception occurred in 56 sequential GPU suite requests plus separate cache/API probes.

In the isolated GPU cache-off/on trial on An ủi, Băn khoăn, Chúng ta, output parity was **6/6** FP32 and **6/6** FP16, including probabilities, margins, score, region values, tracking and state. Băn khoăn has 31 templates: first cache-on request was a miss and still made 496 DTWs; warm cache-on made 31 with two hits over two measured pairs, versus 496 when off. FP32 paired median was 4.271 to 3.166 s, FP16 8.233 to 4.292 s; the cross-process FP16 absolute figures differ sharply from the seven-clip suite. Cache did not skip any template or change score 92.28. Missing-landmark Chúng ta made zero DTWs and stayed RECORD_AGAIN. Cache key/invalidation details and unit tests are documented in `docs/demo-readiness.md`; the flag is still opt-in.

In the seven-clip run, peak PyTorch allocated VRAM was **642,756,096 bytes** (about 613 MiB), peak reserved **717,225,984 bytes** (about 684 MiB); minimum reported free VRAM after a request **2,717,279,847 bytes**. Per-mode peaks were 642,756,096 bytes FP32 and 623,898,112 bytes FP16. Process RSS began at 1,469,902,848 bytes, peaked at 1,744,809,984, and ended at 1,735,012,352; after warm-up it fluctuated near 1.7 GB without a monotonic increase across clips. This bounded sequential run does not establish absence of a long-term leak. With `CUDA_VISIBLE_DEVICES=-1`, the *same GPU venv* ran the full Băn khoăn pipeline on CPU with score 92.28, no CUDA allocation and correct cache miss/hit. With the new `HANDSIGN_GPU_PRECISION=fp16` flag still set, an additional actual An ủi CPU fallback request ran in CPU mode, `SUCCESS`/88.98, without CUDA allocation.

## Tests and remaining gates

Targeted GPU tests: 5 evaluator-region `unittest` tests (including subtests), 2 runtime-optimization tests invoked directly, and **8/8 recognizer tests** including the new precision/CPU-fallback behavior. The unchanged CPU venv also passed the 8 recognizer tests. The GPU venv has no pytest; HTTP `TestClient` tests could not run because Starlette 1.7 requires optional **httpx2**, which is not part of project `requirements.txt`. Actual Uvicorn `/lessons` and multipart `/evaluate` HTTP smoke passed. MediaPipe emitted a Clearcut telemetry connection error (`12007`) when the network was unavailable; landmark inference and HTTP scoring completed. An unrelated old full suite was not rerun.

**Demo:** READY on this RTX 2050 for the seven available sample clips, with the FP16 opt-in, warm model, DTW cache opt-in and MediaPipe pool off. The fastest mode varies with clip and host conditions; retain CPU fallback. **Production:** NOT READY. The seven fixed clips are not representative learner recordings; a real `NEEDS_REVIEW` clip, concurrent load, long soak/resource recovery and the missing optional API test dependency remain outstanding. Do not infer production reliability from no OOM in finite sequential trials.

No commit or push.
