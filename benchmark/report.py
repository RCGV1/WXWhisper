"""Recompute recognition statistics on the stored paired transcripts."""

from bench import *

for size in ("small", "medium"):
    rows = json.loads((Path(__file__).parent / "results" / f"{size}.json").read_text())
    assert len(rows) == 128
    for i in (2, 3):
        edits = words = positive = missed = negated = lost = false = 0
        for row in rows:
            ref, hyp = norm(row[1]), norm(row[i])
            edits += Levenshtein.distance(ref, hyp)
            words += len(ref)
            if "not" in ref and "canceled" in ref:
                negated += 1
                lost += int("not" not in hyp or "canceled" not in hyp)
            elif "canceled" in ref:
                positive += 1
                missed += int("canceled" not in hyp or "not" in hyp)
            elif "canceled" in hyp:
                false += 1
        print(
            size,
            "first" if i == 2 else "beta",
            f"{edits}/{words} = {100 * edits / words:.2f}% WER",
            f"cancel {positive - missed}/{positive}, retained negations {negated - lost}/{negated}, other prompts with cancellation word {false}",
        )
