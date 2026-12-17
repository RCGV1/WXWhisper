"""Run a local comparison using the same PCM for both passes."""

import os, sys, subprocess, wave
from pathlib import Path

root = Path(__file__).resolve().parent
with wave.open(str(root / "benchmark/paired/0.wav"), "rb") as f:
    data = f.readframes(f.getnframes())
    rate = f.getframerate()
print("WXWhisper   /   Synthetic sample   /   Not a live alert", flush=True)
for name, value in [("First pass", "0"), ("Status check", "1")]:
    env = dict(
        os.environ, SAME_PYTHON=sys.executable, SAME_STATUS=value, SAME_RATE=str(rate)
    )
    text = (
        subprocess.check_output([root / "transcribe"], input=data, env=env)
        .decode()
        .strip()
    )
    print(f"{name:14}  {text}", flush=True)
