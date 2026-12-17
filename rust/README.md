# WXWhisper in Rust

The [Meshtastic SAME EAS Alerter](https://github.com/RCGV1/Meshtastic-SAME-EAS-Alerter) uses these models to transcribe weather radio messages. This standalone Candle engine shares the alerter’s WX1 worker protocol and the Python engine’s model files. The beta status check is enabled by default. Rust decodes its five votes sequentially. MLX batches them.

## Build from the project root

Use a current stable Rust toolchain. The optional one-time download helper uses Python 3.11+ and curl. Inference runs entirely in Rust. If the model files are already installed, skip the download.

```sh
python3 fetch_weights.py small
cargo build --manifest-path rust/Cargo.toml --release --locked --features metal
SAME_ENGINE=rust SAME_MODEL=small ./transcribe < recording.pcm
```

For CPU only, omit `--features metal`. Apple CPU builds can enable `--features accelerate`. A Metal build can also use CPU via `SAME_DEVICE=cpu`. Optional `SAME_PRECISION=q8` quantizes CPU projections and tied embeddings in memory. Quantization can change the transcript.

Run the executable directly from the project root with `SAME_MODEL=small rust/target/release/wxwhisper < recording.pcm`. Both launchers default to Medium. For a portable installation point `SAME_MODELS` at an absolute models directory. Each selected model needs config.json, weights.npz, weather.safetensors and status.safetensors. Keep places.json.gz alongside the size directories for location correction. For earlier models lacking the status adapter use `SAME_STATUS=0`.

## Live forecast worker

Set these options on a dedicated routine caption process. Use the standard settings for any separate alert transcription worker.

```sh
python3 fetch_weights.py medium
SAME_ENGINE=rust SAME_MODEL=medium SAME_LIVE=1 SAME_STATUS=0 SAME_RATE=48000 ./transcribe --worker
```

The receiver controls timing. Send the first four seconds as one WX1 request and the full six seconds from the same starting point as the next. Treat the first result as provisional. Replace it with the final, then advance by six seconds. At 48 kHz these frames contain 384,000 and 576,000 bytes. The decoder never suppresses repeated messages across requests.

* `SAME_LIVE=1` enables short-window processing in Rust. It adds a 250 ms silent prefix for requests up to 12 seconds. It checks for loops, short fragments and some unsupported numbers. Failed frames can be retried without the adapter or return blank. It may truncate an unconfirmed second wind report. Place and marine corrections use context, including [Harrison-Dever Crib](https://www.ndbc.noaa.gov/station_page.php?station=chii2) and the [Sheboygan to Pentwater forecast area](https://forecast.weather.gov/product.php?issuedby=LM&product=GLF&site=NWS).
* `SAME_PREWARM` defaults to 1 for live Metal workers and 0 otherwise. It runs internal silence through the model before WX1 readiness. Allow up to a minute for startup on a cold Mac. Start the worker in parallel with the receiver and keep it alive. This moves the wait to startup. It does not eliminate compilation time.
* `SAME_STATUS=0` disables the separate cancellation check for this routine worker only. Never route warnings based on draft or final text.

For a local recording use `python3 benchmark/live_replay.py forecast.wav` from the project root. Add `--baseline` for the same worker with live mode disabled. This helper replays frames without waiting for wall-clock playback.

## Alerter integration

Use the absolute path to WXWhisper’s transcribe script with the alerter’s `--transcribe` flag. The following local replay requires a receiver build supporting `--persistent`. Older builds can omit that option.

```sh
SAME_ENGINE=rust SAME_MODEL=small Meshtastic-SAME-EAS-Alerter \
  --simulate --fast --test-channel 2 --persistent \
  --transcribe "$PWD/transcribe" < test-broadcast.pcm
```

The receiver handles alert headers, preview timing and delivery. Speech errors must never decide whether to send a warning. The alerter integration was tested with a local development snapshot. Its public branch may differ.

## Protocol

By default, send raw mono s16le through EOF. Set SAME_RATE in Hz, default 48000. With `--worker` the process loads once, writes `WX1` followed by a newline, then accepts repeated requests. Prefix each clip with a four-byte unsigned little-endian byte count. Each reply is a single UTF-8 line with a newline, including a blank line for silence. Each frame must contain whole samples and at most 301 seconds of audio. Close stdin between frames to exit. Errors go to stderr.

## Checks

```sh
cargo test --manifest-path rust/Cargo.toml --release --locked --features metal -- --include-ignored
.venv/bin/python -m pip install -r development.txt
.venv/bin/python fetch_weights.py both
.venv/bin/python benchmark/engines.py > timings.jsonl
.venv/bin/python benchmark/speed_report.py < timings.jsonl
```

The default benchmark runs three bundled synthetic clips on Metal. Pass `--captures DIRECTORY` to engines.py to add the five exact recordings identified in [the benchmark notes](../benchmark/README.md). Their hashes are checked before timing. Those recordings are excluded from the release.
