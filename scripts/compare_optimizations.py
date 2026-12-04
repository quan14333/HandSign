"""Compare request-level HandSign trials with the same fixed source videos."""

import json
from pathlib import Path
from statistics import median
import sys


def load(filename):
    return json.loads(Path(filename).read_text(encoding="utf-8-sig"))["records"]


def main():
    before, after = map(load, sys.argv[1:3])
    rows = []
    for index in sorted({r["request_id"].split("-")[0] for r in before}):
        for mode in sorted({r["mode"] for r in before if r["request_id"].startswith(index)}):
            def measured(records):
                return [r for r in records if r["request_id"].startswith(index + "-r")
                        and r["mode"] == mode]
            old, new = measured(before), measured(after)
            if len(old) != len(new):
                raise ValueError(f"Different request counts for {index}/{mode}")
            def metrics(items):
                values = sorted(r["total_s"] for r in items)
                pos = (len(values) - 1) * 0.95
                low = int(pos)
                return {"median": round(median(values), 4),
                        "p95": round(values[low] + (values[min(low + 1, len(values)-1)]
                                               - values[low]) * (pos - low), 4),
                        "min": values[0], "max": values[-1],
                        "mp_median": round(median(r["stages"]["mediapipe_s"] for r in items), 4),
                        "init_median": round(median(r["stages"].get("landmarker_acquire_s", 0)
                                                    for r in items), 4),
                        "dtw_median": round(median(r["instrumented"]["dtw_s"] for r in items), 4),
                        "dtw_calls": sorted({r["instrumented"]["dtw_calls"] for r in items})}
            paired = []
            for a, b in zip(old, new):
                def decision(record):
                    return (record["status"], record["evaluation_state"],
                            record["form_status"], record["score"],
                            record["region_scores"], record["decision_source"],
                            record["tracking"], record["comparison_distance"],
                            record["predicted_label"], record["top5"])
                paired.append(decision(a) == decision(b))
            rows.append({"index": index, "clip": old[0]["clip"], "mode": mode,
                         "before": metrics(old), "after": metrics(new),
                         "exact_output_pairs": f"{sum(paired)}/{len(paired)}",
                         "peak_before": max(r["peak_allocated_bytes"] or 0 for r in old),
                         "peak_after": max(r["peak_allocated_bytes"] or 0 for r in new)})
    print(json.dumps(rows, ensure_ascii=True))


if __name__ == "__main__":
    main()
