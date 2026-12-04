"""Report paired cache-off/on timings and exact evaluation parity."""

import json
from pathlib import Path
from statistics import median
import sys


def summarize(filename):
    data = json.loads(Path(filename).read_text(encoding="utf-8-sig"))
    records = data["records"]
    groups = {}
    pairs = {}
    for record in records:
        if record["warmup"]:
            continue
        key = (record["clip"], record["mode"])
        groups.setdefault(key, {False: [], True: []})[record["cache_enabled"]].append(record)
        pair_key = (record["clip"], record["mode"], record["request_id"].split("-")[1])
        pairs.setdefault(pair_key, {})[record["cache_enabled"]] = record
    rows = []
    for (clip, mode), variants in sorted(groups.items()):
        def stats(items):
            values = sorted(item["total_s"] for item in items)
            position = (len(values) - 1) * 0.95
            lower = int(position)
            p95 = values[lower] + (values[min(lower + 1, len(values) - 1)]
                                   - values[lower]) * (position - lower)
            return {"median_s": round(median(values), 4), "p95_s": round(p95, 4),
                    "min_s": values[0], "max_s": values[-1],
                    "dtw_median_s": round(median(item["instrumented"]["dtw_s"] for item in items), 4),
                    "dtw_calls": sorted({item["instrumented"]["dtw_calls"] for item in items}),
                    "mediapipe_median_s": round(median(item["stages"]["mediapipe_s"] for item in items), 4)}
        rows.append({"clip": clip, "mode": mode,
                     "off": stats(variants[False]), "on": stats(variants[True])})
    def output(record):
        return tuple(json.dumps(record[key], sort_keys=True, ensure_ascii=True)
                     for key in ("status", "evaluation_state", "form_status", "score",
                                 "region_scores", "comparison_distance", "tracking",
                                 "predicted_label", "top5", "confidence", "margin"))
    matches = [output(pair[False]) == output(pair[True]) for pair in pairs.values()]
    return {"device": data["device"], "rows": rows, "exact_pairs": f"{sum(matches)}/{len(matches)}",
            "rss_first": records[0]["rss_after_bytes"],
            "rss_last": records[-1]["rss_after_bytes"],
            "rss_max": max(r["rss_after_bytes"] for r in records),
            "peak_allocated_max": max(r["peak_allocated_bytes"] or 0 for r in records),
            "peak_reserved_max": max(r["peak_reserved_bytes"] or 0 for r in records),
            "cuda_free_min": min((r["cuda_free_after_bytes"] for r in records
                                  if r["cuda_free_after_bytes"] is not None), default=None)}


if __name__ == "__main__":
    print(json.dumps([summarize(filename) for filename in sys.argv[1:]], ensure_ascii=True))
