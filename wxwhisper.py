"""Local weather speech decoder. Model loading never falls back to the network."""

import math, os, sys
from pathlib import Path
import numpy as np
from scipy.signal import resample_poly
import mlx.core as mx
import mlx.nn as nn
from mlx_whisper.audio import log_mel_spectrogram
from mlx_whisper.load_models import load_model
from mlx_whisper.decoding import decode, DecodingOptions


class WeatherNorm(nn.Module):
    def __init__(self, original, path, strength):
        super().__init__()
        self.original = original
        weights = mx.load(str(path))
        self.a = weights["a.weight"]
        self.b = weights["b.weight"]
        self.strength = strength

    def __call__(self, x):
        h = self.original(x)
        z = mx.fast.layer_norm(h.astype(mx.float32), None, None, 1e-5)
        delta = nn.gelu(z @ self.a.T) @ self.b.T
        return (h + self.strength * delta).astype(h.dtype)


def load(root, size, strength):
    if size not in ("small", "medium"):
        raise ValueError("SAME_MODEL must be small or medium")
    folder = Path(root).resolve() / size
    if not (folder / "weights.npz").is_file():
        raise FileNotFoundError(folder / "weights.npz")
    model = load_model(str(folder), mx.float16)
    if strength:
        adapter = folder / "weather.safetensors"
        model.decoder.ln = WeatherNorm(model.decoder.ln, adapter, strength)
        if os.getenv("SAME_STATUS", "1") != "0":
            model._status_path = str(folder / "status.safetensors")
    return model


def pcm(data, rate):
    if not 1000 <= rate <= 384000 or len(data) % 2:
        raise ValueError("invalid sample rate or truncated PCM")
    x = np.frombuffer(data, "<i2").astype("f") / 32768
    if len(x) and rate != 16000:
        g = math.gcd(rate, 16000)
        x = resample_poly(x, 16000 // g, rate // g)
    return x


def chunks(x):
    while len(x) > 464000:
        # Seek a pause between 21 and 28 seconds.
        a = (
            336000
            + int(np.argmin(np.mean(x[336000:448000].reshape(-1, 1600) ** 2, axis=1)))
            * 1600
            + 800
        )
        yield x[:a]
        x = x[a:]
    if len(x):
        yield x


def decode_once(model, clips):
    mel = mx.stack([log_mel_spectrogram(x, padding=480000 - len(x)) for x in clips])
    opts = DecodingOptions(
        language="en",
        without_timestamps=True,
        sample_len=min(215, 24 + int(max(map(len, clips)) / 2000)),
    )
    results = decode(model, mel, opts)
    return [
        r.text.strip() if r.no_speech_prob < 0.8 or r.avg_logprob > -0.6 else ""
        for r in results
    ]


def recognize(model, clips):
    from status_pass import second_pass, unclear

    texts = decode_once(model, clips)
    path = getattr(model, "_status_path", None)
    if path:
        for i, (x, t) in enumerate(zip(clips, texts)):
            if len(x) <= 256000 and unclear(t):
                norm = model.decoder.ln
                adapter = WeatherNorm(norm.original, path, norm.strength)
                texts[i] = second_pass(model, x, t, decode_once, adapter)
    return texts


def modulated(c):
    """Reject silence, steady carriers and stationary noise before decoding."""
    if len(c) < 4000:
        return False
    level = c[: len(c) // 400 * 400].reshape(-1, 400).std(axis=1)
    low, high = np.percentile(level, [10, 95])
    return high > 0.0001 and high > 1.25 * low


def frames(stream, rate):
    while header := stream.read(4):
        size = int.from_bytes(header, "little")
        if len(header) != 4 or size % 2 or size > rate * 2 * 301:
            raise ValueError("invalid WX1 frame")
        data = stream.read(size)
        if len(data) != size:
            raise ValueError("truncated WX1 frame")
        yield data


def main():
    root = os.getenv("SAME_MODELS", str(Path(__file__).resolve().parent / "models"))
    rate = int(os.getenv("SAME_RATE", "48000"))
    if not 1000 <= rate <= 384000:
        raise ValueError("invalid sample rate")
    if sys.argv[1:] not in ([], ["--worker"]):
        raise SystemExit("usage: transcribe [--worker]")
    worker = len(sys.argv) > 1

    def init():
        return load(
            root,
            os.getenv("SAME_MODEL", "medium"),
            float(os.getenv("SAME_ADAPT", "0.6")),
        )

    model = init() if worker else None
    if worker:
        print("WX1", flush=True)
    for data in frames(sys.stdin.buffer, rate) if worker else [sys.stdin.buffer.read()]:
        parts = [c for c in chunks(pcm(data, rate)) if modulated(c)]
        if parts and model is None:
            model = init()
        texts = [recognize(model, [c])[0] for c in parts]
        if texts and os.getenv("SAME_CORRECT", "1") != "0":
            from local_names import correct

            texts = [correct(t, Path(root) / "places.json.gz") for t in texts]
        if worker or texts:
            print(" ".join(" ".join(texts).split()), flush=True)


if __name__ == "__main__":
    main()
