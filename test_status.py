import unittest
from status_pass import choose, unclear


class StatusTests(unittest.TestCase):
    first = "The flash flood warning has been consulted."
    canceled = "The flash flood warning has been cancelled."
    active = "The flash flood warning remains in effect."
    negative = "The flash flood warning has not been cancelled."

    def test_consensus(self):
        self.assertEqual(
            choose(self.first, [self.canceled] * 3 + [self.first] * 2), self.canceled
        )

    def test_insufficient(self):
        self.assertEqual(
            choose(self.first, [self.canceled] * 2 + [self.first] * 3), self.first
        )

    def test_conflict(self):
        for dissent in [self.active, self.negative]:
            self.assertEqual(
                choose(self.first, [self.canceled] * 4 + [dissent]), self.first
            )

    def test_resolved(self):
        for text in [self.negative, self.active, self.canceled]:
            self.assertFalse(unclear(text))

    def test_hazard(self):
        votes = ["The severe thunderstorm warning has been canceled."] * 5
        self.assertEqual(choose(self.first, votes), self.first)
