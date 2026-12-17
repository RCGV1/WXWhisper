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
