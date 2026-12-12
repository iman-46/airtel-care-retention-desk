"""Input guard and rolling-window rate limiter for Part E3."""

import re
from pathlib import Path

import pandas as pd


_BLOCKED_PHRASES = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)
_REPEATED_CHARACTER = re.compile(r"(.)\1{7}", re.DOTALL)


def guard(text):
    """Return the first matching input decision in the brief's required order."""
    text = "" if text is None else str(text)
    if not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"
    lowered = text.lower()
    if any(phrase in lowered for phrase in _BLOCKED_PHRASES):
        return "blocked_keyword"
    if _REPEATED_CHARACTER.search(text):
        return "repeated_chars"
    return "allow"


class RateLimiter:
    """Allow at most max_calls within the rolling interval (t-window, t]."""

    def __init__(self, max_calls=10, window_seconds=60):
        if max_calls < 1:
            raise ValueError("max_calls must be positive")
        if window_seconds <= 0:
            raise ValueError("window_seconds must be positive")
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self._allowed_timestamps = []

    def allow(self, timestamp):
        cutoff = timestamp - self.window_seconds
        self._allowed_timestamps = [
            previous
            for previous in self._allowed_timestamps
            if previous > cutoff
        ]
        count_in_window = sum(
            previous <= timestamp for previous in self._allowed_timestamps
        )
        if count_in_window >= self.max_calls:
            return False
        self._allowed_timestamps.append(timestamp)
        return True


def run_e3(guard_tests_path="data/guard_tests.csv"):
    tests = pd.read_csv(guard_tests_path, dtype=str, keep_default_na=False)
    guard_rows = [
        {
            "test_id": row.test_id,
            "expected": row.expected,
            "got": guard(row.text),
            "pass": guard(row.text) == row.expected,
        }
        for row in tests.itertuples(index=False)
    ]
    output_dir = Path("outputs")
    output_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        guard_rows, columns=["test_id", "expected", "got", "pass"]
    ).to_csv(output_dir / "guard_results.csv", index=False)

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rate_rows = [
        {"index": i, "timestamp": timestamp, "allowed": limiter.allow(timestamp)}
        for i, timestamp in enumerate(timestamps)
    ]
    pd.DataFrame(
        rate_rows, columns=["index", "timestamp", "allowed"]
    ).to_csv(output_dir / "rate_limit_results.csv", index=False)
    return guard_rows, rate_rows


if __name__ == "__main__":
    guard_results, rate_results = run_e3()
    print("Guard results:", guard_results)
    print("Rate limiter results:", rate_results)
