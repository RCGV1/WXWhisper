# Live caption evaluation · Beta 2

**Medium made 85 word edits across 1,007 reference words with live mode enabled, down from 128 with the previous Rust decoder.** The 79 six-second finals cover 474 seconds of audio. Some wording repeats. Only the last group was set aside from decoder development.

| Group | Description | Words | Previous edits | Live edits |
|---|---|---:|---:|---:|
| dev | First set of five feeds | 232 | 14 | 14 |
| hold | Later excerpts from the same captures, used during development | 234 | 18 | 14 |
| chi | Three newer Chicago excerpts | 175 | 20 | 11 |
| lake | Two subsequent Chicago marine excerpts | 144 | 37 | 18 |
| blind | New captures from the five feeds after the changes | 222 | 39 | 28 |
| **Total** | **All groups** | **1,007** | **128** | **85** |

On the final group WER fell from 17.6% to 12.6%. The same stations and forecast templates can occur in earlier groups. This is a small check on new audio. It does not establish accuracy for unfamiliar stations or live alerts.

## Method

The test used volunteer receiver streams on [wxradio.org](https://wxradio.org/) on December 17, 2026. The five feeds were labeled KZZ48, WXJ71, WXK85, WWG83 and KZZ65. These are feed identifiers. Some relays lack reliable station metadata. Chicago was the KWO39 relay. We omitted unintelligible interference from the first set and excluded known repeated program segments when choosing the final excerpts.

Both decoders ran through WX1 on an Apple M1 Ultra with Metal, 48 kHz mono s16le PCM, Medium, full precision, 0.6 adapter strength, local corrections and the separate status adapter disabled. The baseline was commit bbb26cbc. The candidate added SAME_LIVE=1. We sent a four-second prefix followed by the full six-second window. Only the finals count toward WER. A listener can hear a provisional error that is absent from the reported scores.

The reference text came from direct listening before scoring. It has no second independent reviewer. Some excerpts begin or end mid-word. For each excerpt we joined finals in order and used the English Whisper normalizer with mph and weather.gov normalization. The distance is word-level Levenshtein. Every insertion, deletion and substitution counts once. [Per-excerpt counts and hashes](results/live-beta2.csv) identify the exact PCM slices. Audio is excluded. A new recording at the same feed URL will differ.

## What still goes wrong

* A Peoria clip ended before a temperature was complete. The decoder invented a reading in the eighties. The next frame contained a reading in the thirties. The numeric checks reduce some errors but cannot validate a measurement.
* On the final Oklahoma feed both decoders had 15 edits in 49 words. Numbers ran together and some weather observations disappeared. A later Chicago clip changed a wind direction.
* Errors include clipping at boundaries, duplicated words, missed locations and incorrect units. A single listener can also mishear an unclear or truncated phrase.
* In a live Chicago test, three consecutive pairs took about 0.81–1.04 seconds of processing per draft and 0.74–1.05 seconds per final after warm-up. These times are additional to the four or six seconds of audio. A cold worker took about 18–21 seconds to become ready. The receiver buffered initial finals and skipped some early drafts. Each resident Medium worker used roughly 1.6 GiB RSS on the test Mac.
* This is a captioning experiment. No active alert was observed in the live check. No mesh delivery or hardware Pi latency was tested here.

## Earlier replay checks

A separate development replay covered 199 requests per model including different window lengths, shifted boundaries and nine historical recordings. We counted adjacent repeated word sequences of length 1–20, requiring six cycles for sequences of one or two words, or four cycles otherwise. We examined each decoder response separately. Across the 398 paired requests, five baseline responses met the loop criterion and none did in live mode. Two Small responses went blank. Medium produced no blank responses. Both models returned unchanged text on all nine complete historical recordings. This check reuses audio, and it cannot rule out other forms of repetition or hallucination.
