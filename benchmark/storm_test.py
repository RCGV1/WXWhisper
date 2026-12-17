"""Score local archive excerpts, with no redistribution of receiver audio."""

from bench import *
import hashlib


def run_storms(size, directory):
    model = load("../models", size, 0.6)
    result = []
    for f, a, b, s, src in json.load(open("storms.json")):
        path = directory / f
        x = read(path)[round(a * 16000) : round(b * 16000) if b else None]
        parts = [c for c in chunks(x) if modulated(c)]
        t = " ".join(
            correct(recognize(model, [p])[0], "../models/places.json.gz") for p in parts
        )
        e = Levenshtein.distance(norm(s), norm(t))
        print(size, src, e, len(norm(s)), flush=True)
        result.append(
            dict(
                file=f,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                edits=e,
                words=len(norm(s)),
                transcript=t,
            )
        )
    Path("results/" + size + "-storms.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    for size in ["medium", "small"]:
        run_storms(size, Path(sys.argv[1]))
