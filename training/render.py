from match import *
import json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor

model = None


def make(item):
    global model
    i, (f, s) = item
    if model is None:
        model = PiperVoice.load("bryce.onnx")
    r = np.random.default_rng(12000 + i)
    cfg = SynthesisConfig(
        length_scale=float(r.uniform(0.97, 1.16)), noise_scale=0.46, noise_w_scale=0.34
    )
    x = np.concatenate(
        [a.audio_float_array for a in model.synthesize(s, syn_config=cfg)]
    )
    x = resample_poly(x, 16000, model.config.sample_rate)
    x = sosfilt(
        butter(
            4,
            [r.uniform(150, 350), r.uniform(2700, 3900)],
            fs=16000,
            btype="bandpass",
            output="sos",
        ),
        x,
    )
    x += r.normal(size=len(x)) * x.std() * 10 ** (-r.uniform(12, 32) / 20)
    x = np.pad(x, (int(r.integers(1000, 5000)), 1800))
    sf.write(f"audio/{i}.wav", x, 16000)
    return len(x)


if __name__ == "__main__":
    rows = json.load(open("texts.json"))
    Path("audio").mkdir(exist_ok=True)
    with ProcessPoolExecutor(8) as pool, open("lengths", "w") as out:
        for l in pool.map(make, enumerate(rows)):
            print(l, file=out, flush=True)
