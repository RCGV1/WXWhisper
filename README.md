![WXWhisper — offline weather radio transcription](docs/banner.svg)

<p align="center">
  <a href="https://github.com/RCGV1/WXWhisper/releases/tag/v0.1.0-beta.2"><img alt="Beta release" src="https://img.shields.io/badge/release-0.1.0--beta.2-1b7264?style=for-the-badge"></a>
  <a href="LICENSE"><img alt="GPLv3" src="https://img.shields.io/badge/license-GPLv3-294452?style=for-the-badge"></a>
  <a href="https://github.com/sponsors/RCGV1"><img alt="Sponsor me on GitHub" src="https://img.shields.io/badge/%E2%99%A5%20Sponsor%20me-RCGV1-b92c70?style=for-the-badge"></a>
</p>

**WXWhisper turns English NOAA Weather Radio audio into plain text on your Mac.** Feed it a recording or pipe in receiver audio. After setup, speech and location lookups stay on your machine. No API key, cloud transcription or internet connection is needed to run it.

The [Meshtastic SAME EAS Alerter](https://github.com/RCGV1/Meshtastic-SAME-EAS-Alerter) uses WXWhisper Small and Medium for offline transcription. SAME headers control alert delivery.

[Quick start](#quick-start) · [Live captions](#live-captions) · [Rust setup](rust/README.md) · [Comparison video](docs/comparison.mp4) · [Test results](#what-we-measured) · [Model card](MODEL_CARD.md) · [Training](training/README.md)

> [!WARNING]
> **Experimental transcripts can reverse the meaning of a warning.** Use an official alert source for decisions. Keep SAME decoding independent of transcription. This project is unaffiliated with NOAA and the National Weather Service.

## Hear the difference

[![Play a 19-second comparison of first-pass and checked transcripts](docs/preview.png)](https://github.com/RCGV1/WXWhisper/blob/main/docs/comparison.mp4)

**[▶ Watch the 19-second comparison](https://github.com/RCGV1/WXWhisper/blob/main/docs/comparison.mp4)** · [Download MP4](https://github.com/RCGV1/WXWhisper/releases/download/v0.1.0-beta.2/comparison.mp4) · [Download the interactive listening demo](https://github.com/RCGV1/WXWhisper/releases/download/v0.1.0-beta.2/demo.html)

Listen to two recovered cancellations and a hazard name the model still gets wrong. The demo uses synthetic audio and recorded Medium output. Open `docs/demo.html` locally to switch between all three clips. No installation needed.

## Quick start

Apple Silicon Mac · Python 3.12 · MLX. The first download is approximately 1.5 GB for Medium or 481 MB for Small.

```sh
git clone https://github.com/RCGV1/WXWhisper.git
cd WXWhisper
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python fetch_weights.py medium
.venv/bin/python demo.py
```

The demo runs both passes on the same audio. The installer checks the base weights against a pinned SHA-256 digest. To use the lighter model, run `.venv/bin/python fetch_weights.py small` and then `SAME_MODEL=small .venv/bin/python demo.py`.

### Transcribe a recording

```sh
# Raw mono signed 16-bit little-endian PCM
SAME_RATE=48000 ./transcribe < recording.pcm

# WAV or another audio format, with ffmpeg installed
ffmpeg -loglevel error -i forecast.wav -ac 1 -ar 16000 -f s16le - | SAME_RATE=16000 ./transcribe
```

The executable reads one recording through EOF and prints text on stdout. For a receiver integration, set the alerter’s `--transcribe` option to the absolute path of `transcribe`. This program does not transmit radio signals.

| Environment variable | Default | Purpose |
|---|---|---|
| `SAME_ENGINE` | `python` | Choose Python/MLX or `rust` with Candle |
| `SAME_MODEL` | `medium` | Select `small` or `medium` |
| `SAME_RATE` | `48000` | PCM input rate in Hz |
| `SAME_STATUS` | `1` | Use the specialist pass for ambiguous short messages |
| `SAME_CORRECT` | `1` | Format times and check spelling in location lists |
| `SAME_ADAPT` | `0.6` | Strength of the learned residual |
| `SAME_MODELS` | `./models` | Model directory, relative to the launcher by default |
| `SAME_PYTHON` | `./.venv/bin/python` | Interpreter override |

Set `SAME_ADAPT=0 SAME_CORRECT=0` to compare against frozen Whisper.

## Live captions

**Beta 2 adds opt-in Rust captions for routine forecasts.** The Meshtastic receiver uses Medium with a provisional draft after four seconds and a replacement after six. It keeps alert handling separate. Model weights are unchanged.

On 79 new six-second broadcast windows, Medium word error rate fell from **12.7% to 8.4%**. On the 18 windows reserved for the final check, it fell from **17.6% to 12.6%**. Those examples are part of the 79. [Test design, timings and known errors](benchmark/LIVE.md)

After building Rust below and installing Medium, replay a local mono 16-bit PCM WAV with the same window sizes.

```sh
python3 benchmark/live_replay.py forecast.wav
```

The replay prints one JSON line per update. A draft and its final share a start time. Replace the draft instead of appending both. Captions can invent temperatures, wind speeds and locations. [Configure a resident worker](rust/README.md#live-forecast-worker)

## Rust or Python?

Rust includes the optional live mode. Both engines use the same weights. For Apple Silicon, follow the quick start above and build the Candle executable with a current stable Rust toolchain.

```sh
cargo build --release --locked --manifest-path rust/Cargo.toml --features metal
SAME_ENGINE=rust ./transcribe < recording.pcm
```

**Five recorded broadcasts on an Apple M1 Ultra** · Total processing time in seconds, lower is better.

| Model and launch mode | Python / MLX | Rust / Candle | Faster engine |
|---|---:|---:|---|
| Small, fresh process per clip | 9.98 | **5.84** | Rust 1.71× |
| Small, resident worker | 6.48 | **4.08** | Rust 1.59× |
| Medium, fresh process per clip | 14.32 | **11.94** | Rust 1.20× |
| Medium, resident worker | **6.25** | 8.34 | MLX 1.33× |

With live mode off, the transcripts matched exactly for each model across all five recordings and three synthetic clips. For the short synthetic set, warm MLX was faster with both sizes. MLX batches the five cancellation checks. Rust runs them in sequence.

Use Rust Small for a resident receiver processing longer messages on this Mac. For long recordings on resident Medium, start with MLX. The short live caption mode uses Rust. Fresh-process times include one run per clip. Resident results sum the medians of three runs per clip. Other machines can differ. [Benchmark details](benchmark/README.md#rust-and-mlx-timing-protocol) · [CPU builds and alerter setup](rust/README.md)

## What we measured

**128 synthetic clips · 1,380 normalized words · 48 cancellations · 8 explicit negations**
Lower word error rate (WER) is better. The first pass already includes weather adaptation. The beta adds a targeted status check.

| Model | First-pass WER | Beta WER | Cancellation word retained | Negations retained |
|---|---:|---:|---:|---:|
| Small | 4.20% | 3.91% | 46 → 47 of 48 | 8 of 8 |
| **Medium** | **2.97%** | **2.54%** | **46 → 48 of 48** | **8 of 8** |

These are development tests. Some clips share prompts or audio with simulated interference. Retaining a word does not prove the entire message is right.

### Recorded broadcasts

| Test set | Small WER | Medium WER |
|---|---:|---:|
| Six receiver excerpts, 598 words | 2.01% | 1.17% |
| Five additional storm excerpts, 632 words | 3.64% | 2.22% |

The second set includes tornado, severe thunderstorm and flash flood messages. Both systems still miss place names. Frozen Medium scored **0.50%** on the first set, better than adapted Medium. No real cancellation appears in these tests. [Sources and scoring limitations](benchmark/README.md)

## How it works

1. Whisper small.en or medium.en runs on Apple Silicon with a trained weather decoder adapter.
2. If a clip of up to 16 seconds contains ambiguous alert wording, a second adapter decodes five versions at nearby playback rates. At least three must agree on status. Conflicting status cues or detected negation block the replacement.
3. The program selects a complete transcript and applies optional local formatting. A GeoNames index helps spell towns when several nearby places occur together.

## Help improve it

[Open an issue](https://github.com/RCGV1/WXWhisper/issues) with the station, approximate time, expected text, model size and what went wrong. Only share recordings you have permission to distribute. Reports of missed negation, wrong locations and incorrect times are especially useful.

[**♥ Sponsor me on GitHub**](https://github.com/sponsors/RCGV1) to support more receiver testing and training.

## License

Original project code and adapter contributions are licensed under [GNU GPL version 3 only](LICENSE). Whisper, GeoNames and other third-party materials retain their own terms. See [component notices](licenses/NOTICE.md).
