# Rebuilding the adapters

Start in the repository root on Apple Silicon with the virtual environment from the [quick start](../README.md#quick-start). The training archive contains synthetic WAVs only. Download it separately from the tagged release.

```sh
.venv/bin/python -m pip install -r development.txt
.venv/bin/python fetch_weights.py medium
gh release download v0.1.0-beta.1 --repo RCGV1/WXWhisper -p 'wxwhisper-training-*.tar.gz'
echo '7084d32b82dc0f9a986a6e23d140b469948f7f79ecb7dcf6e41f5d9a0f685871  wxwhisper-training-0.1.0-beta.1.tar.gz' | shasum -a 256 -c - &&
tar -xzf wxwhisper-training-0.1.0-beta.1.tar.gz
cd training
../.venv/bin/python features.py medium
../.venv/bin/python fit.py medium
../.venv/bin/python extract.py medium
../.venv/bin/python refine.py medium
```

Substitute `small` throughout for the other model. Run in a clean checkout to avoid stale feature caches. Outputs are `medium-rebuilt.safetensors` and `medium-status-rebuilt.safetensors`. Refinement starts from the distributed `../models/medium/weather.safetensors`. To test a full chain from your rebuilt first pass, point the load in refine.py at your rebuilt file. Runtime or hardware differences can change results.

## What goes into each stage

* The 1,120 Bryce recordings correspond to texts.json by array index. They cover 1,000 historical NWS samples and 120 original examples. The 2.84 hours of speech are packed into sequences and repeated with seeded simulated radio interference, giving 872 sequences and 51,386 teacher-forced token targets. See channel.py for filtering, noise, fades, clipping and dropouts.
* The 460 extra recordings correspond to extra.json. They add 400 status examples and 60 place lists using Bryce and Norman. Refinement replays extra features three times alongside one copy of the first-stage features for 69,971 targets per epoch.
* Both stages use three epochs of AdamW with weight decay 0.02 and batch size 1,024. Learning rates are 0.003 then 0.0012. Only the residual projections are trained. Logs are included for each size.

The archived WAVs remove the need to regenerate speech. Voice selection and rendering utilities are optional and require separate source inputs. No Apple or proprietary NOAA synthesis is used in these training sets. See [source credits and terms](../licenses/NOTICE.md).
