"""Choice of the service point version valid on the operating day."""

import pandas as pd

from trains.stations import OPEN_END, load_versions, locate

HEADER = "number;designationOfficial;validFrom;validTo;wgs84East;wgs84North;lv95East;lv95North;meansOfTransport;status\n"


def versions(*rows):
    return pd.DataFrame(
        [{"BPUIC": b, "official_name": n, "valid_from": pd.Timestamp(f), "valid_to": pd.Timestamp(t),
          "lon": x, "lat": y, "lv95_east": None, "lv95_north": None, "means_of_transport": "TRAIN"}
         for b, n, f, t, x, y in rows]
    )


def stops(*pairs):
    return pd.DataFrame([{"BPUIC": b, "BETRIEBSTAG": pd.Timestamp(d)} for b, d in pairs])


def test_version_valid_on_the_day_is_chosen():
    v = versions(("85", "Old", "2020-01-01", "2026-06-14", 7.0, 46.0),
                 ("85", "New", "2026-06-15", "2099-12-31", 7.1, 46.1))
    located, counts = locate(stops(("85", "2026-06-14"), ("85", "2026-06-15")), v)
    located = located.set_index("BETRIEBSTAG")
    assert located.loc["2026-06-14", "official_name"] == "Old"
    assert located.loc["2026-06-15", "lon"] == 7.1
    assert counts["stop_days_with_coordinates"] == 2 and counts["stop_days_overlapping_versions"] == 0


def test_validity_bounds_are_inclusive():
    v = versions(("85", "Only", "2026-06-10", "2026-06-10", 7.0, 46.0))
    located, _ = locate(stops(("85", "2026-06-10"), ("85", "2026-06-11")), v)
    assert located.set_index("BETRIEBSTAG")["lon"].isna().to_dict() == {
        pd.Timestamp("2026-06-10"): False, pd.Timestamp("2026-06-11"): True}


def test_station_without_version_is_kept_and_counted():
    v = versions(("85", "A", "2020-01-01", "2099-12-31", 7.0, 46.0))
    located, counts = locate(stops(("85", "2026-06-10"), ("99", "2026-06-10")), v)
    assert len(located) == 2
    assert counts["stop_days_without_version"] == 1 and counts["stations_without_coordinates"] == 1


def test_overlapping_versions_are_counted_and_one_is_kept():
    v = versions(("85", "First", "2020-01-01", "2099-12-31", 7.0, 46.0),
                 ("85", "Second", "2026-01-01", "2099-12-31", 7.5, 46.5))
    located, counts = locate(stops(("85", "2026-06-10")), v)
    assert len(located) == 1 and located["official_name"].iloc[0] == "First"
    assert counts["stop_days_overlapping_versions"] == 1


def test_load_keeps_validated_versions_and_open_end(tmp_path):
    path = tmp_path / "sp.csv"
    path.write_text(
        "﻿" + HEADER
        + "8500001;A;2020-01-01;9999-12-31;7.0;46.0;2600000;1200000;TRAIN;VALIDATED\n"
        + "8500001;A draft;2026-01-01;9999-12-31;7.0;46.0;2600000;1200000;TRAIN;DRAFT\n"
        + "8500002;B;2020-01-01;2025-12-31;8.0;47.0;2700000;1250000;TRAIN;REVOKED\n",
        encoding="utf-8",
    )
    v = load_versions(path)
    assert list(v["official_name"]) == ["A"]
    assert v["valid_to"].iloc[0] == OPEN_END and v["lon"].iloc[0] == 7.0
