from piper_tts import PiperVoice, SynthesisConfig
import soundfile as sf, numpy as np
from scipy.signal import resample_poly, butter, sosfilt
from scipy.fft import dct
import onnxruntime as ort

old = ort.SessionOptions


def opts():
    o = old()
    o.intra_op_num_threads = 2
    return o


ort.SessionOptions = opts


def stats(x):
    x = sosfilt(butter(4, [220, 3300], fs=16000, btype="bandpass", output="sos"), x)
    w = np.lib.stride_tricks.sliding_window_view(x, 640)[::160]
    w = w[w.std(1) > x.std() * 0.33]
    w = w / (w.std(1)[:, None] + 1e-8)
    ac = np.fft.irfft(abs(np.fft.rfft(w, n=1280)) ** 2)
    f = ac[:, 65:224].argmax(1) + 65
    f = 16000 / f[ac[np.arange(len(f)), f] > 300]
    power = abs(np.fft.rfft(w * np.hanning(640)))[:, 10:130] ** 2
    bands = np.log(power.reshape(len(w), 24, 5).mean(2) + 1e-6)
    return np.r_[len(x) / 16000, np.percentile(f, [25, 50, 75])], dct(
        bands, norm="ortho"
    )[:, 1:14].mean(0)


if __name__ == "__main__":
    x, s = sf.read("paul.mp3")
    target, z = stats(resample_poly(x, 16000, s))
    print("Paul", target)
    for name in ["joe", "norman", "john", "bryce"]:
        m = PiperVoice.load(name + ".onnx")
        text = "The zone forecast for central and southeast Montgomery County. For the rest of the overnight, mostly clear. Lows in the upper fifties. Today, mostly sunny. Highs in the lower eighties. Southeast winds around five miles an hour. Tonight, mostly clear. Lows in the lower sixties. South winds around five miles an hour. Wednesday, mostly sunny. Highs in the mid eighties. South winds five to ten miles an hour."
        x = np.concatenate([a.audio_float_array for a in m.synthesize(text)])
        a, b = stats(resample_poly(x, 16000, m.config.sample_rate))
        print(name, a, "spectral distance", np.linalg.norm(b - z), flush=True)
