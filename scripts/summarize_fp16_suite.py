"""Summarize the fixed-suite JSON without combining independent component medians."""

import json
from pathlib import Path
from statistics import median
import sys


def percent95(values):
    sorted_values = sorted(values)
    position = 0.95 * (len(sorted_values) - 1)
    lower = int(position)
    return sorted_values[lower] + (sorted_values[min(lower + 1, len(sorted_values) - 1)]
                                   - sorted_values[lower]) * (position - lower)


def main():
    cpu, gpu = [json.loads(Path(filename).read_text(encoding="utf-8-sig"))
                for filename in sys.argv[1:3]]
    cpu_ids = {id(record) for record in cpu["records"]}
    measured = [record for dataset in (cpu, gpu) for record in dataset["records"]
                if not record["warmup"]]
    grouped = {}
    for record in measured:
        grouped.setdefault((record["clip"], "cpu" if id(record) in cpu_ids else record["mode"]), []).append(record)
    # Use the request ID as a stable pairing key across the two independent processes.
    table = []
    parity = []
    for clip in sorted(set(record["clip"] for record in measured)):
        modes = [grouped[(clip, mode)] for mode in ("cpu", "fp32", "fp16")]
        row = {"clip": clip}
        for name, group in zip(("cpu", "gpu_fp32", "gpu_fp16"), modes):
            values = [item["total_s"] for item in group]
            row[name] = {"median": round(median(values), 4), "p95": round(percent95(values), 4),
                         "min": min(values), "max": max(values)}
        table.append(row)
        for index, (a, b, c) in enumerate(zip(*modes), 1):
            outputs = (a, b, c)
            tops = [[entry["label"] for entry in (item["top5"] or [])] for item in outputs]
            deltas = [abs((x["confidence"] or 0) - (y["confidence"] or 0))
                      for x, y in ((a, b), (b, c))]
            parity.append({"clip": clip, "repeat": index,
                           "same_top1": len({item["predicted_label"] for item in outputs}) == 1,
                           "same_top5": tops[0] == tops[1] == tops[2],
                           "same_decision": len({(item["status"], item["evaluation_state"],
                                                  item["form_status"], item["score"],
                                                  json.dumps(item["region_scores"], sort_keys=True))
                                                 for item in outputs}) == 1,
                           "max_top1_conf_delta": max(deltas),
                           "max_margin_delta": max(abs((a["margin"] or 0) - (b["margin"] or 0)),
                                                   abs((b["margin"] or 0) - (c["margin"] or 0))),
                           "max_top5_conf_delta": max(
                               [abs(p["confidence"] - q["confidence"])
                                for left, right in ((a, b), (b, c))
                                for p, q in zip(left["top5"] or [], right["top5"] or [])] or [0]),
                           "top5": tops,
                           "outputs": [{"mode": label, "status": item["status"],
                                        "state": item["evaluation_state"], "score": item["score"],
                                        "regions": item["region_scores"],
                                        "confidence": item["confidence"], "margin": item["margin"]}
                                       for label, item in zip(("cpu", "fp32", "fp16"), outputs)]})
    active = [record for record in measured if record["instrumented"]["videomae_s"] > 0]
    stage_names = ("video_decode_s", "frame_preprocess_s", "mediapipe_s", "video_write_s",
                   "trim_video_s", "recognition_and_form_s")
    stage_medians = {}
    for mode in ("cpu", "fp32", "fp16"):
        items = [item for item in active if ("cpu" if id(item) in cpu_ids else item["mode"]) == mode]
        stage_medians[mode] = {name: round(median([item["stages"].get(name, 0) for item in items]), 4)
                               for name in stage_names}
        for name in ("videomae_s", "sample_decode_s", "dtw_s", "quality_gate_s", "recognition_s"):
            stage_medians[mode][name] = round(median([item["instrumented"][name] for item in items]), 4)
    print(json.dumps({"table": table,
                      "parity_summary": {"pairs": len(parity),
                                         "top1_equal": sum(item["same_top1"] for item in parity),
                                         "top5_equal": sum(item["same_top5"] for item in parity),
                                         "decisions_equal": sum(item["same_decision"] for item in parity),
                                         "max_top1_conf_delta": max(item["max_top1_conf_delta"] for item in parity),
                                         "max_margin_delta": max(item["max_margin_delta"] for item in parity),
                                         "max_top5_conf_delta": max(item["max_top5_conf_delta"] for item in parity)},
                      "parity_exceptions": [item for item in parity if not
                                             (item["same_top1"] and item["same_top5"] and item["same_decision"])],
                      "stage_medians_active_requests": stage_medians,
                      "gpu_peak_allocated": max(item["peak_allocated_bytes"] or 0 for item in gpu["records"]),
                      "gpu_peak_reserved": max(item["peak_reserved_bytes"] or 0 for item in gpu["records"]),
                      "gpu_allocated_after": [item["allocated_after_bytes"] for item in gpu["records"]]},
                     ensure_ascii=True))


if __name__ == "__main__":
    main()
