import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
from pathlib import Path
import numpy as np, time, sys, json

size = sys.argv[1]
if size not in ("small", "medium"):
    raise ValueError(size)
root = Path("../models") / size
mx.random.seed(354)
np.random.seed(354)
w = mx.array(np.load(root / "weights.npz")["decoder.token_embedding.weight"])
D = w.shape[1]


class Adapter(nn.Module):
    def __init__(self):
        super().__init__()
        self.a = nn.Linear(D, 128, bias=False)
        self.b = nn.Linear(128, D, bias=False)
        self.b.weight = mx.zeros_like(self.b.weight)

    def __call__(self, h):
        return self.b(nn.gelu(self.a(mx.fast.layer_norm(h, None, None, 1e-5))))


net = Adapter()
opt = optim.AdamW(0.003, weight_decay=0.02)


def loss(net, h, y):
    x = h.astype(mx.float32)
    delta = net(x)
    logits = (x + delta).astype(mx.float16) @ w.T
    return nn.losses.cross_entropy(
        logits.astype(mx.float32), y, reduction="mean"
    ) + 0.004 * mx.mean(delta**2)


grad = nn.value_and_grad(net, loss)


def fit(files, epochs):
    hs = []
    ys = []
    for file in files:
        z = np.load(file)
        hs.append(z["h"])
        ys.append(z["y"])
    h = mx.array(np.concatenate(hs))
    y = mx.array(np.concatenate(ys))
    print("tokens", len(y), flush=True)
    for ep in range(epochs):
        order = np.random.permutation(len(y))
        losses = []
        for i in range(0, len(y), 1024):
            j = mx.array(order[i : i + 1024].astype("i"))
            l, g = grad(net, h[j], y[j])
            opt.update(net, g)
            mx.eval(l, net.parameters(), opt.state)
            losses.append(l.item())
        print(ep, np.mean(losses), flush=True)


net.load_weights(str(root / "weather.safetensors"))
opt.learning_rate = 0.0012
fit(
    sorted(Path(size + "-cache").glob("*.npz")) * 3 + sorted(Path(size).glob("*.npz")),
    3,
)
net.save_weights(size + "-status-rebuilt.safetensors")
