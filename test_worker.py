import io
import unittest
from wxwhisper import frames


class WorkerProtocol(unittest.TestCase):
    def test_repeated_requests(self):
        stream = io.BytesIO(bytes(4) + bytes([2, 0, 0, 0, 1, 3]))
        self.assertEqual(list(frames(stream, 48000)), [b"", bytes([1, 3])])

    def test_invalid_or_truncated_frames(self):
        for data in [
            bytes([2]),
            bytes([1, 0, 0, 0, 1]),
            bytes([2, 0, 0, 0, 1]),
            bytes([254, 255, 255, 255]),
        ]:
            with self.assertRaises(ValueError):
                list(frames(io.BytesIO(data), 48000))


class LiveReplay(unittest.TestCase):
    def test_draft_and_final_share_the_same_start(self):
        from benchmark.live_replay import requests
        import wave

        b = io.BytesIO()
        with wave.open(b, "wb") as w:
            w.setparams((1, 2, 48000, 0, "NONE", "NONE"))
            w.writeframes(bytes(48000 * 2 * 8))
        b.seek(0)
        with wave.open(b) as w:
            frames = list(requests(w))
        self.assertEqual(
            [(t, k, len(x)) for t, k, x in frames],
            [(0, "draft", 384000), (0, "final", 576000), (6, "final", 192000)],
        )
        self.assertEqual(frames[0][2], frames[1][2][:384000])
