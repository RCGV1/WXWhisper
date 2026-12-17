"""Run both launchers on identical PCM. Timings include process or pipe round trips."""

import argparse, os, struct, subprocess, sys, time, json
from pathlib import Path
from bench import read, norm, resample_poly, np, Levenshtein

root = Path(__file__).resolve().parents[1]
here = root / "benchmark"


def samples(directory):
    for i in (0, 1, 23):
        yield (
            "paired/" + str(i),
            json.loads((here / "paired.json").read_text())[i],
            read(here / f"paired/{i}.wav"),
        )
    if directory:
        import hashlib

        hashes = {
            r["file"]: r["sha256"]
            for r in json.loads((here / "results/medium-storms.json").read_text())
        }
        for f, a, b, ref, _ in json.loads((here / "storms.json").read_text()):
            if hashlib.sha256((directory / f).read_bytes()).hexdigest() != hashes[f]:
                raise ValueError(f)
            yield (
                f,
                ref,
                read(directory / f)[round(a * 16000) : round(b * 16000) if b else None],
            )


def run(size, engine, mode, data, rounds):
    env = dict(
        os.environ,
        SAME_PYTHON=sys.executable,
        SAME_ENGINE=engine,
        SAME_MODEL=size,
        SAME_RATE="48000",
        SAME_STATUS="1",
        SAME_ADAPT="0.6",
        SAME_CORRECT="1",
        SAME_PRECISION="full",
        SAME_DEVICE="metal",
        SAME_MODELS=str(root / "models"),
    )
    cmd = [root / "transcribe"]
    proc = None

    def request(pcm):
        if proc is None:
            return subprocess.check_output(cmd, env=env, input=pcm).decode().strip()
        proc.stdin.write(struct.pack("<I", len(pcm)) + pcm)
        proc.stdin.flush()
        line = proc.stdout.readline()
        if not line:
            raise RuntimeError("worker closed stdout")
        return line.decode().strip()

    try:
        if mode == "warm":
            proc = subprocess.Popen(
                cmd + ["--worker"],
                env=env,
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
            )
            if proc.stdout.readline() != b"WX1\n":
                raise RuntimeError("missing WX1")
            if request(bytes(48000)):
                raise RuntimeError("nonempty silence")
            request(data[2][2])
        for trial in range(rounds):
            for name, ref, pcm in data:
                start = time.perf_counter()
                text = request(pcm)
                elapsed = time.perf_counter() - start
                print(
                    json.dumps(
                        dict(
                            size=size,
                            engine=engine,
                            mode=mode,
                            trial=trial,
                            name=name,
                            seconds=elapsed,
                            audio=len(pcm) / 96000,
                            edits=Levenshtein.distance(norm(ref), norm(text)),
                            words=len(norm(ref)),
                            text=text,
                        )
                    ),
                    flush=True,
                )
    finally:
        if proc:
            proc.stdin.close()
            if proc.wait(timeout=30):
                raise RuntimeError("worker failed")


if __name__ == "__main__":
    args = argparse.ArgumentParser()
    args.add_argument("--captures", type=Path)
    args.add_argument("--rounds", type=int, default=3)
    opt = args.parse_args()
    data = [
        (
            name,
            ref,
            np.clip(np.rint(resample_poly(x, 3, 1) * 32768), -32768, 32767)
            .astype("<i2")
            .tobytes(),
        )
        for name, ref, x in samples(opt.captures)
    ]
    for mode in ("warm", "cold"):
        for size in ("small", "medium"):
            for engine in ("rust", "python") if size == "small" else ("python", "rust"):
                run(size, engine, mode, data, opt.rounds if mode == "warm" else 1)
