"""Download a pinned MIT-licensed MLX Whisper checkpoint once, then verify it."""

from pathlib import Path
import argparse, hashlib, subprocess, tempfile

MODELS = {
    "small": (
        "52a88bf6e98b114a210c21bb83e22d6e1505cb73",
        "1bb29b030aca711a035f7a084a0eefac6251ecc2bdd356fa748858fbad082f5a",
    ),
    "medium": (
        "8d0335069b551e8586b8a4680674403d9417dfe4",
        "66cda8c3df03af0b922764620d46734240ab82c54348c5848238c8604bdadbdb",
    ),
}


def verify(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise SystemExit(f"Unexpected SHA-256 for {path}. No files replaced.")


def fetch(size):
    rev, digest = MODELS[size]
    path = Path(__file__).resolve().parent / "models" / size / "weights.npz"
    if path.exists():
        verify(path, digest)
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
            dest = Path(tmp) / "download"
            url = f"https://huggingface.co/mlx-community/whisper-{size}.en-mlx/resolve/{rev}/weights.npz"
            subprocess.run(
                [
                    "curl",
                    "--fail",
                    "--location",
                    "--proto",
                    "=https",
                    "--retry",
                    "3",
                    "--output",
                    str(dest),
                    url,
                ],
                check=True,
            )
            verify(dest, digest)
            dest.replace(path)
    print("Verified", size)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "size", choices=["small", "medium", "both"], nargs="?", default="medium"
    )
    size = p.parse_args().size
    for name in MODELS if size == "both" else [size]:
        fetch(name)
