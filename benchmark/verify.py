"""Run the released recognizer on all 128 status and forecast samples."""

from bench import *
from wxwhisper import decode_once


def dataset():
    for folder in ["holdout", "challenge"]:
        for i, (_, s) in enumerate(json.load(open(folder + ".json"))):
            yield folder, s, read(f"{folder}/{i}.wav")
    for group, ref, x in samples():
        if group in ("clean", "degraded"):
            yield group, ref, x


def evaluate(size):
    data = list(dataset())
    model = load("../models", size, 0.6)
    result = []
    for k in range(0, len(data), 8):
        batch = data[k : k + 8]
        audio = [x for _, _, x in batch]
        first = decode_once(model, audio)
        final = recognize(model, audio)
        for (group, ref, x), a, b in zip(batch, first, final):
            result.append(
                [
                    group,
                    ref,
                    correct(a, "../models/places.json.gz"),
                    correct(b, "../models/places.json.gz"),
                ]
            )
        print(size, len(result), flush=True)
    Path("results").mkdir(exist_ok=True)
    Path("results", size + ".json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    for size in ("medium", "small"):
        evaluate(size)
