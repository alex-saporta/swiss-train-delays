"""Coordinates of each stop, from the version of the service point valid on the operating day.

    uv run python -m trains.stations 2026-06    # download the service points if needed, report coverage

Source: opentransportdata.swiss, "Dienststellen" (service-point-v2), file with every version of each
service point and its validity dates. Same terms as the actual data: the source is cited, and the
table is not republished; it is downloaded by this script into data/ref/.
"""

import argparse
import datetime as dt
import time
import urllib.request
from pathlib import Path

import pandas as pd

from trains.ingest import STOPS

ROOT = Path(__file__).resolve().parent.parent
REF = ROOT / "data" / "ref"
URL = (
    "https://data.opentransportdata.swiss/dataset/39e5f264-257a-4f3f-bccc-5322c37058c5/resource/"
    "975949a4-5bbe-488e-b9f8-8222d1e7b49d/download/full-swiss-service-point.csv"
)
COLUMNS = {
    "number": "BPUIC", "designationOfficial": "official_name", "validFrom": "valid_from", "validTo": "valid_to",
    "wgs84East": "lon", "wgs84North": "lat", "lv95East": "lv95_east", "lv95North": "lv95_north",
    "meansOfTransport": "means_of_transport", "status": "status",
}
OPEN_END = pd.Timestamp("2262-04-11")  # pandas cannot hold 9999-12-31


def download(day: dt.date | None = None) -> Path:
    """The file changes daily, so each download is named after its date and kept as it is."""
    path = REF / f"full-swiss-service-point-{(day or dt.date.today()).isoformat()}.csv"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".csv.part")
        urllib.request.urlretrieve(URL, partial)
        partial.replace(path)
    return path


def latest() -> Path:
    paths = sorted(REF.glob("full-swiss-service-point-????-??-??.csv"))
    return paths[-1] if paths else download()


def load_versions(path: Path) -> pd.DataFrame:
    """Validated versions only: DRAFT, IN_REVIEW and REVOKED are not versions in force."""
    raw = pd.read_csv(path, sep=";", dtype=str, encoding="utf-8-sig", usecols=list(COLUMNS))
    versions = raw.rename(columns=COLUMNS)
    versions = versions[versions["status"] == "VALIDATED"].copy()
    versions["valid_from"] = pd.to_datetime(versions["valid_from"], format="%Y-%m-%d")
    versions["valid_to"] = pd.to_datetime(
        versions["valid_to"].where(versions["valid_to"] != "9999-12-31"), format="%Y-%m-%d"
    ).fillna(OPEN_END)
    for column in ("lon", "lat", "lv95_east", "lv95_north"):
        versions[column] = pd.to_numeric(versions[column], errors="coerce")
    return versions.drop(columns="status").reset_index(drop=True)


def locate(stops: pd.DataFrame, versions: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """One row per (BPUIC, operating day) in `stops`, with the version valid that day.

    A stop with no valid version keeps its row, with empty coordinates, and is counted. Two versions
    valid on the same day would make the choice arbitrary: they are counted, and the first one by
    start date is kept."""
    days = stops[["BPUIC", "BETRIEBSTAG"]].drop_duplicates()
    joined = days.merge(versions, on="BPUIC", how="left")
    valid = (joined["valid_from"] <= joined["BETRIEBSTAG"]) & (joined["BETRIEBSTAG"] <= joined["valid_to"])
    matched = joined[valid].sort_values(["BPUIC", "BETRIEBSTAG", "valid_from"])
    overlaps = matched.duplicated(["BPUIC", "BETRIEBSTAG"])
    matched = matched[~overlaps]
    located = days.merge(matched.drop(columns=["valid_from", "valid_to"]), on=["BPUIC", "BETRIEBSTAG"], how="left")
    has_coordinates = located["lon"].notna() & located["lat"].notna()
    counts = {
        "stop_days": len(days),
        "stations": int(days["BPUIC"].nunique()),
        "stop_days_with_coordinates": int(has_coordinates.sum()),
        "stop_days_without_version": int(located["official_name"].isna().sum()),
        "stop_days_overlapping_versions": int(overlaps.sum()),
        "stations_without_coordinates": int(located.loc[~has_coordinates, "BPUIC"].nunique()),
    }
    return located, counts


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    args = parser.parse_args()
    start = time.perf_counter()
    path = latest()
    versions = load_versions(path)
    paths = sorted((STOPS / args.month).glob("????-??-??.parquet"))
    stops = pd.concat([pd.read_parquet(p, columns=["BPUIC", "BETRIEBSTAG"]) for p in paths], ignore_index=True)
    located, counts = locate(stops, versions)
    rows = stops.merge(located[["BPUIC", "BETRIEBSTAG", "lon"]], on=["BPUIC", "BETRIEBSTAG"], how="left")
    counts["stop_rows"] = len(rows)
    counts["stop_rows_with_coordinates"] = int(rows["lon"].notna().sum())
    print("service points:", path.name, "| validated versions:", len(versions), "| days:", len(paths))
    print(counts)
    missing = located[located["lon"].isna()]["BPUIC"].value_counts().head(10)
    if len(missing):
        print("stations without coordinates (stop-days):", missing.to_dict())
    print("seconds", round(time.perf_counter() - start, 1))


if __name__ == "__main__":
    main()
