"""Replay a local WAV through the Rust WX1 captions worker without radio access."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import time
import wave

ROOT = Path(__file__).resolve().parents[1]


def requests(source):
    rate = source.getframerate()
    if (source.getnchannels(), source.getsampwidth(), source.getcomptype()) != (
        1,
        2,
        "NONE",
    ):
        raise ValueError("expected uncompressed mono s16le WAV")
    while True:
        start = source.tell() / rate
        block = source.readframes(rate * 6)
        if not block:
            return
        if len(block) > 8 * rate:
            yield start, "draft", block[: 8 * rate]
        yield start, "final", block


def replay(path, model, live):
    with wave.open(str(path)) as source:
        rate = source.getframerate()
        env = dict(
            os.environ,
            SAME_ENGINE="rust",
            SAME_MODEL=model,
            SAME_LIVE=str(int(live)),
            SAME_STATUS="0",
            SAME_RATE=str(rate),
        )
        begin = time.monotonic()
        with subprocess.Popen(
            [ROOT / "transcribe", "--worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            env=env,
        ) as p:
            if p.stdout.readline() != b"WX1\n":
                raise RuntimeError("WX1 worker did not start")
            print(
                json.dumps(dict(ready_ms=round(1000 * (time.monotonic() - begin)))),
                flush=True,
            )
            for start, kind, pcm in requests(source):
                begin = time.monotonic()
                p.stdin.write(struct.pack("<I", len(pcm)) + pcm)
                p.stdin.flush()
                line = p.stdout.readline()
                if not line.endswith(b"\n"):
                    raise RuntimeError("missing WX1 reply")
                print(
                    json.dumps(
                        dict(
                            start=start,
                            kind=kind,
                            duration=len(pcm) / (rate * 2),
                            ms=round(1000 * (time.monotonic() - begin)),
                            text=line.decode().strip(),
                        )
                    ),
                    flush=True,
                )
            p.stdin.close()
            if p.wait():
                raise RuntimeError("worker exited with an error")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("wav", type=Path)
    parser.add_argument("--model", choices=["small", "medium"], default="medium")
    parser.add_argument(
        "--baseline", action="store_true", help="disable live processing"
    )
    args = parser.parse_args()
    replay(args.wav, args.model, not args.baseline)
