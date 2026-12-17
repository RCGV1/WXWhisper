# WXWhisper Small and Medium

Version 0.1.0-beta.2 targets offline transcription of English US weather radio on Apple Silicon. Use the output for review alongside the recording. Never trigger, suppress or cancel alerts based on the transcript.

The [Meshtastic SAME EAS Alerter](https://github.com/RCGV1/Meshtastic-SAME-EAS-Alerter) uses these models for local transcription. [Rust and persistent worker setup](rust/README.md)

## Architecture

These are trained adapters for frozen Whisper small.en and medium.en. A bias-free projection maps normalized decoder states to 128 units, applies GELU and projects back to the original dimension. The residual is scaled by 0.6 at inference before token prediction. Each size ships with a general weather adapter and a specialized status adapter.

The status pass runs on ambiguous segments up to 16 seconds long. It decodes five resampled versions, requiring at least three votes for one status, no detected opposite status or negation, and a match on the first four normalized words. It selects one full hypothesis, preferring complete cancellation phrases and minimizing summed word distance to agreeing hypotheses. The votes share a model and audio, so their errors can be correlated. The pass adds latency. Set `SAME_STATUS=0` to disable it.

## Data and evaluation

[Training](training/README.md) uses synthetic speech with simulated channel impairments. [Evaluation](benchmark/README.md) includes held-out voices, synthetic development examples, internet receiver feeds and archived recordings. See [results](README.md#what-we-measured) and [licensing](licenses/NOTICE.md).

The second adapter targets short statements. Longer statements can bypass it entirely. The gate depends on the initial wording, so a confident wrong status can survive unchanged. Negation may be missed by every pass. The prefix check cannot protect every hazard or place name. Both models can hallucinate, mishear numbers and omit counties. Location correction can introduce errors. The demo includes a hazard misheard as “pollinator watch.”

The 48 synthetic cancellation tests include repeated audio under different conditions. No recorded cancellation was evaluated. Neither safety performance nor reliability on live partial transcripts has been established. Single-use mode waits for EOF. A persistent worker returns a line per complete audio frame.


## Live caption mode

Beta 2 keeps the Beta 1 weights. A private experiment fitting new Chicago cuts increased errors and was discarded. Live inference changes are confined to the Rust decoder and are off by default. [Read the separate evaluation](benchmark/LIVE.md) for measurement errors, missed words and incorrect units. This mode was tested on routine broadcast captions with the specialist alert pass disabled.
