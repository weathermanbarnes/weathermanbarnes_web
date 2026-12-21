import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "ingest"))

import fetch_observations as fo  # noqa: E402


class LatestObservationTests(unittest.TestCase):
    def test_picks_newest_row_with_air_temp(self):
        payload = {"observations": {"data": [
            {"local_date_time_full": "20260101120000", "air_temp": 20.0},
            {"local_date_time_full": "20260101150000", "air_temp": None},
            {"local_date_time_full": "20260101140000", "air_temp": 24.5},
        ]}}
        self.assertEqual(fo.latest_observation(payload)["air_temp"], 24.5)

    def test_returns_none_when_no_temperatures(self):
        self.assertIsNone(fo.latest_observation({"observations": {"data": []}}))


class FetchStationTests(unittest.TestCase):
    station = {"name": "Test Airport", "state": "NSW", "product": "IDN60901", "wmo": "94767"}

    def test_failed_fetch_is_recorded_not_raised(self):
        with mock.patch.object(fo, "fetch_json", side_effect=OSError("boom")), \
                mock.patch.object(fo.time, "sleep"):
            record, history = fo.fetch_station(self.station)
        self.assertIsNone(record["air_temp"])
        self.assertEqual(record["error"], "boom")
        self.assertEqual(record["id"], "IDN60901.94767")
        self.assertIsNone(history)

    def test_successful_fetch_copies_observation_and_history(self):
        payload = {"observations": {"data": [
            {"local_date_time_full": "20260101150000", "air_temp": 31.2, "apparent_t": 33.0,
             "lat": -33.94, "lon": 151.17, "rel_hum": 40, "wind_spd_kmh": 22,
             "dewpt": 12.0, "mslp": 1015.2, "wind_dir": "SE", "gust_kmh": 30, "rain_trace": "0.2"},
            {"local_date_time_full": "20260101143000", "air_temp": 30.0, "apparent_t": 32.0,
             "lat": -33.94, "lon": 151.17, "rel_hum": 42, "wind_spd_kmh": 20,
             "dewpt": 11.5, "mslp": 1015.0, "wind_dir": "S", "gust_kmh": 28, "rain_trace": "0.0"},
        ]}}
        with mock.patch.object(fo, "fetch_json", return_value=payload):
            record, history = fo.fetch_station(self.station)
        self.assertEqual(record["air_temp"], 31.2)
        self.assertEqual(record["lat"], -33.94)
        self.assertEqual(record["observed_local"], "20260101150000")
        self.assertIsNone(record["error"])
        self.assertEqual(history["time"], ["20260101143000", "20260101150000"])
        self.assertEqual(history["air_temp"], [30.0, 31.2])
        self.assertEqual(history["wind_dir"], ["S", "SE"])
        self.assertEqual(history["rain_trace"], ["0.0", "0.2"])


if __name__ == "__main__":
    unittest.main()
