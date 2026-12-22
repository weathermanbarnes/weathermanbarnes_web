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
             "dewpt": 12.0, "press_msl": 1015.2, "wind_dir": "SE", "gust_kmh": 30, "rain_trace": "0.2"},
            {"local_date_time_full": "20260101143000", "air_temp": 30.0, "apparent_t": 32.0,
             "lat": -33.94, "lon": 151.17, "rel_hum": 42, "wind_spd_kmh": 20,
             "dewpt": 11.5, "press_msl": 1015.0, "wind_dir": "S", "gust_kmh": 28, "rain_trace": "0.0"},
        ]}}
        with mock.patch.object(fo, "fetch_json", return_value=payload):
            record, history = fo.fetch_station(self.station)
        self.assertEqual(record["air_temp"], 31.2)
        self.assertEqual(record["rain_since_9am"], 0.2)
        self.assertEqual(record["lat"], -33.94)
        self.assertEqual(record["observed_local"], "20260101150000")
        self.assertIsNone(record["error"])
        self.assertEqual(history["time"], ["20260101143000", "20260101150000"])
        self.assertEqual(history["air_temp"], [30.0, 31.2])
        self.assertEqual(history["mslp"], [1015.0, 1015.2])
        self.assertEqual(history["wind_dir"], ["S", "SE"])
        self.assertEqual(history["rain_trace"], ["0.0", "0.2"])


class MergeHistoryTests(unittest.TestCase):
    def history(self, times, temp):
        cols = {f: [None] * len(times) for f in fo.HISTORY_FIELDS}
        cols["time"] = times
        cols["air_temp"] = [temp] * len(times)
        return cols

    def test_keeps_seven_days_and_prefers_new_values(self):
        old = self.history(["20251201000000", "20260101000000"], 10.0)
        new = self.history(["20260101000000", "20260101000030"], 20.0)
        merged = fo.merge_history(old, new)
        self.assertEqual(merged["time"], ["20260101000000", "20260101000030"])
        self.assertEqual(merged["air_temp"], [20.0, 20.0])

    def test_none_when_no_rows(self):
        self.assertIsNone(fo.merge_history(None, self.history([], None)))


if __name__ == "__main__":
    unittest.main()
