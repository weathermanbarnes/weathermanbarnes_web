import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))

import fetch_himawari_frame as fh  # noqa: E402


class LatestFrameTests(unittest.TestCase):
    def test_picks_latest_valid_time(self):
        frames = [
            {"basetime": "20261222040000", "validtime": "20261222040000"},
            {"basetime": "20261222044000", "validtime": "20261222044000"},
            {"basetime": "20261222042000", "validtime": "20261222042000"},
        ]
        self.assertEqual(fh.latest_frame(frames)["validtime"], "20261222044000")


if __name__ == "__main__":
    unittest.main()
