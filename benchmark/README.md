# Receiver and synthetic evaluation

The receiver excerpts came from publicly accessible streams listed by [NOAA Weather Radio Online](https://noaaweatherradio.org/). KEC94, WXK85 and KWO39 were captured starting around 04:01 UTC on December 17, 2026. WZ2523 and WXJ73 were captured around 04:03 UTC. Callsigns identify the relayed broadcasts. This is a test of internet-relayed receiver audio, not direct SDR reception. Stream headers and initial speech were used to identify the feeds.

References are edited from the following historical NWS texts hosted by Iowa Environmental Mesonet. They are unofficial transcripts. Formatting, intros, spoken times and spoken county lists were aligned to the broadcast. For instance the Oklahoma City radio phrasing used “until midnight” for “this evening.” For Quad Cities the radio list names a subset of counties from the bulletin.

* [KEC94 ZFPPSR](https://mesonet.agron.iastate.edu/api/1/nwstext/202612162305-KPSR-FPUS55-ZFPPSR)
* [WXK85 ZFPOUN](https://mesonet.agron.iastate.edu/api/1/nwstext/202612162235-KOUN-FPUS54-ZFPOUN)
* [KWO39 SPSLOT](https://mesonet.agron.iastate.edu/api/1/nwstext/202612170252-KLOT-WWUS83-SPSLOT)
* [WZ2523 SPSLMK](https://mesonet.agron.iastate.edu/api/1/nwstext/202612162006-KLMK-WWUS83-SPSLMK)
* [WXJ73 WSWDVN](https://mesonet.agron.iastate.edu/archive/data/2026/12/17/text/noaaport/WSW_20261217.txt)

recordings.json gives station, starting and ending seconds, SHA-256 of the complete capture and filename. references.json contains the same time windows with reference words. The captures are intentionally excluded from distribution. Stored hypotheses can be rescored without them. Exact receiver decoding requires those original captures. The live links now carry different programs.

The score files use rows of source, reference, transcript, edit count and reference word count. score.py verifies edits using EnglishTextNormalizer and RapidFuzz Levenshtein distance on words. Common variants of miles per hour are normalized to mph. WER is total edits divided by total reference words. The CLI files were generated from the same excerpts resampled to 48 kHz, packed as signed little-endian 16-bit mono and sent through the executable in a fresh environment.

bench.py can rerun the paired 24-clip synthetic set. It skips missing receiver files and saves separate replay results. The generated John audio uses no training clips. The same 24 clips are degraded with seeded training/channel.py. The 16 active/cancelled prompts follow related training patterns with different location phrases. The test is deliberately narrow. Errors on other voices, conditions or warnings may be much higher.

## Beta evaluation

Install development.txt in the project environment. From the root run `.venv/bin/python benchmark/report.py` to rescore stored synthetic results. With both sets of base weights installed, run `cd benchmark` then `../.venv/bin/python verify.py` to regenerate them. This overwrites results/small.json and results/medium.json.

The 128 rows include 80 holdout and challenge examples plus the 24 paired examples in both clean and degraded conditions. These examples informed development. The cancellation count checks for the normalized word “canceled” without “not.” Negation retention checks both words. Neither count evaluates meaning or geographic correctness. The original six receiver excerpts report first-pass CLI scores.

### Five further recordings

| Source | Words | Small edits | Medium edits |
|---|---:|---:|---:|
| [Union City tornado warning](https://mesonet.agron.iastate.edu/api/1/nwstext/202603062126-KIWX-WFUS53-TORIWX) | 183 | 4 | 3 |
| [Wisconsin severe thunderstorm warning](https://mesonet.agron.iastate.edu/archive/data/2024/08/01/text/noaaport/SVR_20240801.txt) | 115 | 7 | 3 |
| [Tennessee flash flood emergency](https://mesonet.agron.iastate.edu/archive/data/2010/05/02/text/noaaport/FFW_20100502.txt) | 228 | 9 | 7 |
| [Alabama tornado emergency](https://mesonet.agron.iastate.edu/archive/data/2010/04/25/text/noaaport/TOR_20100425.txt) | 44 | 1 | 1 |
| KZZ48 Owenton special weather statement | 62 | 2 | 0 |

The first four files come from [Wikimedia Commons](https://commons.wikimedia.org/wiki/Category:NOAA_Weather_Radio_audio). KZZ48 came from wxradio.org at 06:54 UTC on December 17, 2026 and shares the SPSLMK bulletin above. See storms.json for exact filenames, offsets and edited references. We used frozen Whisper to help locate and align excerpts with bulletin text. The references are not independent verbatim human transcriptions. Selection and alignment can bias scores.

The files in results ending in -storms.json include full recording hashes and predictions. With matching local captures, run `../.venv/bin/python storm_test.py /path/to/captures` from benchmark to replace those results. Original broadcasts are excluded.

## Rust and MLX timing protocol

Run the commands in [Rust setup](../rust/README.md#checks). To summarize the stored run, use `python3 benchmark/speed_report.py < benchmark/results/m1-ultra.jsonl`. The file includes SHA-256 hashes of the stripped transcript strings for direct comparison.

One Apple M1 Ultra running macOS 27.2.1 used Candle 0.11.1 with Metal and MLX on the same machine. Both engines used the same beta weights, default corrections, status check and 48 kHz signed 16-bit mono PCM. We resampled the 16 kHz evaluation waveform before timing. Audio preparation, downloads, compilation, WER scoring and real-time playback are excluded.

* **Warm** uses one resident worker per model and engine. After silence and one synthetic warm-up, the client times from sending the frame through receiving the full response. We sum per-clip medians over three rounds.
* **Fresh process** launches the executable once per clip, including startup, model loading and exit. The filesystem and Metal caches can be warm. These individual timings have more uncertainty.
* Rust ran first for Small, Python first for Medium. Engines ran sequentially in groups. System load, cache state and run order can affect results. The comparison measures the complete implementations, including batching and audio processing. It cannot isolate language overhead.
* Synthetic clips 0, 1 and 23 from paired/ cover a cancellation, an active warning and a forecast. The five recorded clips use the storm references above. WER uses one prediction per clip. The stored timing run does not cover the full synthetic development suite, physical Raspberry Pi devices, or live RF input.
