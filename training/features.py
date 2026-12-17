from mlx_whisper.load_models import load_model
from mlx_whisper.tokenizer import get_tokenizer
from mlx_whisper.audio import log_mel_spectrogram
import mlx.core as mx, numpy as np, soundfile as sf, json, time, sys
from pathlib import Path

size = sys.argv[1]
if size not in ("small", "medium"):
    raise ValueError(size)
tok = get_tokenizer(False)
model = load_model("../models/" + size, mx.float16)
d = model.decoder
from channel import degrade

rows = json.load(open("texts.json"))
lengths = [sf.info(f"audio/{i}.wav").frames for i in range(len(rows))]
packs = []
pack = []
n = 0
for i in np.random.default_rng(517).permutation(len(rows)).tolist():
    if lengths[i] > 470000:
        raise ValueError(i)
    if n + lengths[i] > 458000:
        packs.append(pack)
        pack = []
        n = 0
    pack.append(i)
    n += lengths[i]
if pack:
    packs.append(pack)
packs += [[i + len(rows) for i in p] for p in packs]


def waveform(i):
    x = sf.read(f"audio/{i % len(rows)}.wav", dtype="float32")[0]
    return degrade(x, 501 + i) if i >= len(rows) else x


json.dump(packs, open(size + "-packs.json", "w"))
print(len(packs), sum(map(len, packs)), flush=True)


def batch(group):
    mel = []
    ids = []
    for p in group:
        x = np.concatenate([waveform(i) for i in p])
        mel.append(log_mel_spectrogram(x, padding=480000 - len(x)))
        ids.append(
            [50257, 50362]
            + tok.encode(" " + " ".join(rows[i % len(rows)][1] for i in p))
            + [50256]
        )
    L = max(map(len, ids))
    y = np.array([r + [0] * (L - len(r)) for r in ids], dtype=np.int32)
    a = model.encoder(mx.stack(mel).astype(mx.float16))
    x = d.token_embedding(mx.array(y[:, :-1])) + d.positional_embedding[: L - 1]
    for b in d.blocks:
        x = b(x, a, mask=d._mask)[0]
    h = np.array(d.ln(x))
    mask = np.arange(L - 1)[None, :] < np.array(list(map(len, ids)))[:, None] - 1
    mask[:, 0] = False
    return h[mask], y[:, 1:][mask]


Path(size).mkdir(exist_ok=True)
start = time.time()
for j in range(0, len(packs), 128):
    file = Path(size) / f"{j:05}.npz"

    group = packs[j : j + 128]
    hs, ys = zip(*(batch(group[k : k + 8]) for k in range(0, len(group), 8)))
    np.savez(file, h=np.concatenate(hs), y=np.concatenate(ys))
    print(j, time.time() - start, flush=True)
