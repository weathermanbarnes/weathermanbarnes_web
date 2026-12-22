import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))

import fetch_satellite as fs  # noqa: E402


def view(lat, lon):
    return pixel(lat, lon)[2]


def pixel(lat, lon):
    x, y, visible = fs.scan_angles(np.array([[lat]]), np.array([[lon]]))
    col, row = fs.pixel_for_angles(x, y)
    return float(col[0, 0]), float(row[0, 0]), bool(visible[0, 0])


class GeostationaryGeometryTests(unittest.TestCase):
    def test_sub_satellite_point_is_image_centre(self):
        col, row, _ = pixel(0.0, fs.SAT_LON)
        self.assertAlmostEqual(col, fs.FULL_DISK_PX / 2, places=3)
        self.assertAlmostEqual(row, fs.FULL_DISK_PX / 2, places=3)

    def test_australia_is_south_west_of_centre(self):
        col, row, _ = pixel(-25.0, 134.0)
        self.assertLess(col, fs.FULL_DISK_PX / 2)
        self.assertGreater(row, fs.FULL_DISK_PX / 2)

    def test_far_side_is_not_visible(self):
        self.assertTrue(view(-25.0, 134.0))
        self.assertFalse(view(0.0, 240.0))


if __name__ == "__main__":
    unittest.main()
