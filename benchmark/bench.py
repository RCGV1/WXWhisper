import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wxwhisper import *
from training.channel import degrade
from local_names import correct
from rapidfuzz.distance import Levenshtein
from whisper_normalizer.english import EnglishTextNormalizer
import re, soundfile as sf, json, time

normalizer = EnglishTextNormalizer()


def norm(s):
    s = re.sub(r"miles (?:an|per) hour|m\.p\.h\.", "mph", s.lower())
    return normalizer(s).split()


def read(f):
    x, s = sf.read(f, dtype="float32")
    if x.ndim > 1:
        x = x.mean(1)
    return resample_poly(x, 16000, s)


def samples():
    for station, a, b, ref in json.load(open("references.json")):
        f = next(Path(".").glob("*" + station + ".mp3"), None)
        if not f:
            continue
        x = read(f)[round(a * 16000) : round(b * 16000)]
        yield station, ref, x
    for k in ["clean", "degraded"]:
        for i, s in enumerate(json.load(open("paired.json"))):
            x = read(f"paired/{i}.wav")
            yield k, s, x if k == "clean" else degrade(x, 79832 + i)


def run(size, weight, samples):
    model = load("../models", size, weight)
    outputs = []
    for k in ["KEC94", "WXK85", "KWO39", "WZ2523", "WXJ73", "clean", "degraded"]:
        items = [v for v in samples if v[0] == k]
        if not items:
            continue
        parts = [list(chunks(v[2])) for v in items]
        flat = sum(parts, [])
        texts = []
        for i in range(0, len(flat), 8):
            texts.extend(recognize(model, flat[i : i + 8]))
        err = n = bad = 0
        for (_, s, x), p in zip(items, parts):
            t = " ".join(texts[: len(p)])
            del texts[: len(p)]
            if weight:
                t = correct(t, "../models/places.json.gz")
            e = Levenshtein.distance(norm(s), norm(t))
            err += e
            n += len(norm(s))
            if "cancel" in s and "canceled" not in norm(t):
                bad += 1
            outputs.append([k, s, t, e, len(norm(s))])
        print(size, weight, k, err, n, round(100 * err / n, 2), bad, flush=True)
        Path(f"replay-{size}-{weight}.json").write_text(json.dumps(outputs, indent=1))


if __name__ == "__main__":
    data = list(samples())
    for size in ["small", "medium"]:
        for strength in [0, 0.6]:
            run(size, strength, data)
