![WXWhisper — offline weather radio transcription](docs/banner.svg)

<p align="center">
  <a href="https://github.com/RCGV1/WXWhisper/releases/tag/v0.1.0-beta.1"><img alt="Beta release" src="https://img.shields.io/badge/release-0.1.0--beta.1-1b7264?style=for-the-badge"></a>
  <a href="LICENSE"><img alt="GPLv3" src="https://img.shields.io/badge/license-GPLv3-294452?style=for-the-badge"></a>
  <a href="https://github.com/sponsors/RCGV1"><img alt="Sponsor me on GitHub" src="https://img.shields.io/badge/%E2%99%A5%20Sponsor%20me-RCGV1-b92c70?style=for-the-badge"></a>
</p>

**WXWhisper turns English NOAA Weather Radio audio into plain text on your Mac.** Feed it a recording or pipe in receiver audio. After setup, speech and location lookups stay on your machine. No API key, cloud transcription or internet connection is needed to run it.

[Quick start](#quick-start) · [Comparison video](docs/comparison.mp4) · [Test results](#what-we-measured) · [Model card](MODEL_CARD.md) · [Training](training/README.md)

> [!WARNING]
> **Experimental transcripts can reverse the meaning of a warning.** Use an official alert source for decisions. Keep SAME decoding independent of transcription. This project is unaffiliated with NOAA and the National Weather Service.

## Hear the difference

[![Play a 19-second comparison of first-pass and checked transcripts](docs/preview.png)](https://github.com/RCGV1/WXWhisper/blob/main/docs/comparison.mp4)

**[▶ Watch the 19-second comparison](https://github.com/RCGV1/WXWhisper/blob/main/docs/comparison.mp4)** · [Download MP4](https://github.com/RCGV1/WXWhisper/releases/download/v0.1.0-beta.1/comparison.mp4) · [Download the interactive listening demo](https://github.com/RCGV1/WXWhisper/releases/download/v0.1.0-beta.1/demo.html)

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
| `SAME_MODEL` | `medium` | Select `small` or `medium` |
| `SAME_RATE` | `48000` | PCM input rate in Hz |
| `SAME_STATUS` | `1` | Use the specialist pass for ambiguous short messages |
| `SAME_CORRECT` | `1` | Format times and check spelling in location lists |
| `SAME_ADAPT` | `0.6` | Strength of the learned residual |
| `SAME_MODELS` | `./models` | Model directory, relative to the launcher by default |
| `SAME_PYTHON` | `./.venv/bin/python` | Interpreter override |

Set `SAME_ADAPT=0 SAME_CORRECT=0` to compare against frozen Whisper.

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
