import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))

import fetch_satellite as fs  # noqa: E402


def pixel(lat, lon):
    x, y = fs.scan_angles(np.array([[lat]]), np.array([[lon]]))
    col, row = fs.pixel_for_angles(x, y)
    return float(col[0, 0]), float(row[0, 0])


class GeostationaryGeometryTests(unittest.TestCase):
    def test_sub_satellite_point_is_image_centre(self):
        col, row = pixel(0.0, fs.SAT_LON)
        self.assertAlmostEqual(col, fs.FULL_DISK_PX / 2, places=3)
        self.assertAlmostEqual(row, fs.FULL_DISK_PX / 2, places=3)

    def test_australia_is_south_west_of_centre(self):
        col, row = pixel(-25.0, 134.0)
        self.assertLess(col, fs.FULL_DISK_PX / 2)
        self.assertGreater(row, fs.FULL_DISK_PX / 2)


if __name__ == "__main__":
    unittest.main()
