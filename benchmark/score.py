"""Verify and summarize stored hypotheses without running any speech model."""

from bench import norm, Levenshtein, json, Path

for path in sorted(Path(__file__).parent.glob("*-*.json")):
    if not path.name.startswith(("small-", "medium-")):
        continue
    rows = json.loads(path.read_text())
    for k in ["receiver", "clean", "degraded"]:
        selected = [
            r
            for r in rows
            if (r[0] if r[0] in ["clean", "degraded"] else "receiver") == k
        ]
        if not selected:
            continue
        total = errors = missed = 0
        for station, reference, result, e, n in selected:
            a, b = norm(reference), norm(result)
            assert len(a) == n and Levenshtein.distance(a, b) == e
            total += n
            errors += e
            if "canceled" in a and "canceled" not in b:
                missed += 1
        print(
            path.name,
            k,
            errors,
            total,
            round(100 * errors / total, 2),
            "missing cancellation words",
            missed,
        )
