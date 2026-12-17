"""Summarize engines.py JSONL using per-recording medians."""

from collections import defaultdict
import json, statistics, sys

rows = defaultdict(list)
for line in sys.stdin:
    r = json.loads(line)
    group = "synthetic" if r["name"].startswith("paired/") else "recorded"
    rows[r["size"], r["mode"], group, r["name"], r["engine"]].append(r)

for size, mode, group in sorted({k[:3] for k in rows}):
    clips = sorted({k[3] for k in rows if k[:3] == (size, mode, group)})
    totals = []
    for engine in ("python", "rust"):
        samples = [rows[size, mode, group, c, engine] for c in clips]
        if not all(samples):
            raise ValueError("missing paired timing")
        elapsed = sum(statistics.median(r["seconds"] for r in runs) for runs in samples)
        totals.append(elapsed)
        errors = sum(runs[0]["edits"] for runs in samples)
        words = sum(runs[0]["words"] for runs in samples)
        print(
            size, mode, group, engine, f"{elapsed:.3f}s", f"{errors}/{words}", end="   "
        )
    print(f"{totals[0] / totals[1]:.2f}x")
