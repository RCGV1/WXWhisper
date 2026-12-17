import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from training.match import *
import json
from pathlib import Path

m = PiperVoice.load("john.onnx")
rows = []
for hazard, area in zip(
    [
        "flash flood warning",
        "tornado warning",
        "severe thunderstorm warning",
        "winter weather advisory",
        "tornado watch",
        "blizzard warning",
        "high wind warning",
        "winter storm warning",
    ],
    [
        "central Hamilton County",
        "eastern Jackson County",
        "Portage County",
        "southern Cook County",
        "the Nashville area",
        "the northern mountains",
        "the lower valley",
        "eastern Washington",
    ],
):
    for status in [
        "has been cancelled",
        "remains in effect until eight thirty this evening",
    ]:
        rows.append(f"The {hazard} for {area} {status}.")
rows += [
    "The temperature at the airport was forty three degrees at noon.",
    "Northwest winds fifteen to twenty miles per hour with gusts as high as thirty five.",
    "Overnight lows will range from thirty two to thirty seven.",
    "A fifty percent chance of showers after midnight.",
    "The storm was moving southeast at forty five miles per hour.",
    "The warning will expire at nine fifteen central standard time.",
    "No warnings are in effect for the listening area.",
    "Thursday morning will be partly sunny with highs near seventy five.",
]
Path("paired").mkdir(exist_ok=True)
json.dump(rows, open("paired.json", "w"), indent=1)
for i, s in enumerate(rows):
    x = np.concatenate([a.audio_float_array for a in m.synthesize(s)])
    sf.write(f"paired/{i}.wav", resample_poly(x, 16000, m.config.sample_rate), 16000)
