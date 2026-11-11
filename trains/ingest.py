"""Download a monthly archive of actual data and keep the train stops, one parquet file per day.

    uv run python -m trains.ingest 2026-06            # download if needed, then filter every day
    uv run python -m trains.ingest 2026-06 --days 1   # only the first day, to measure the time

Source: opentransportdata.swiss, "Ist-Daten" (actual data). Free use; the source must be cited,
and the raw data are not republished. Raw zips stay in data/raw/, filtered days go to
data/stops/<month>/<day>.parquet. The CSV files are read straight from the zip, in chunks,
and are never extracted to disk (about 600 MB each).
"""

import argparse
import contextlib
import shutil
import subprocess
import time
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
STOPS = ROOT / "data" / "stops"
ARCHIVE_URL = "https://archive.opentransportdata.swiss/istdaten/{year}/ist-daten-{month}.zip"
CHUNK_ROWS = 500_000
KEPT = [
    "BETRIEBSTAG", "FAHRT_BEZEICHNER", "BETREIBER_ABK", "LINIEN_ID", "LINIEN_TEXT", "VERKEHRSMITTEL_TEXT",
    "ZUSATZFAHRT_TF", "FAELLT_AUS_TF", "BPUIC", "HALTESTELLEN_NAME", "ANKUNFTSZEIT", "AN_PROGNOSE",
    "AN_PROGNOSE_STATUS", "ABFAHRTSZEIT", "AB_PROGNOSE", "AB_PROGNOSE_STATUS", "DURCHFAHRT_TF",
]
TIMES = {"ANKUNFTSZEIT": "%d.%m.%Y %H:%M", "ABFAHRTSZEIT": "%d.%m.%Y %H:%M",
         "AN_PROGNOSE": "%d.%m.%Y %H:%M:%S", "AB_PROGNOSE": "%d.%m.%Y %H:%M:%S"}
FLAGS = ("ZUSATZFAHRT_TF", "FAELLT_AUS_TF", "DURCHFAHRT_TF")
# One schema for every chunk: a column that is empty in one chunk must not change its type.
SCHEMA = pa.schema(
    [
        ("BETRIEBSTAG", pa.timestamp("ms")),
        *[(name, pa.string()) for name in KEPT if name not in (*TIMES, *FLAGS, "BETRIEBSTAG")],
        *[(name, pa.timestamp("ms")) for name in TIMES],
        *[(name, pa.bool_()) for name in FLAGS],
    ]
)


def download(month: str) -> Path:
    path = RAW / f"ist-daten-{month}.zip"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        partial = path.with_suffix(".zip.part")
        urllib.request.urlretrieve(ARCHIVE_URL.format(year=month[:4], month=month), partial)
        partial.replace(path)
    return path


def clean_chunk(chunk: pd.DataFrame) -> pd.DataFrame:
    """Train stops only. Times stay in local Swiss time, as published; delays are computed later."""
    trains = chunk[chunk["PRODUKT_ID"] == "Zug"][KEPT].copy()
    for column, fmt in TIMES.items():
        trains[column] = pd.to_datetime(trains[column], format=fmt, errors="coerce")
    for column in FLAGS:
        trains[column] = trains[column].str.lower().eq("true")
    trains["BETRIEBSTAG"] = pd.to_datetime(trains["BETRIEBSTAG"], format="%d.%m.%Y", errors="coerce")
    return trains


DEFLATE64 = 9  # not readable by zipfile; streamed through 7-Zip instead (used in January 2025)


@contextlib.contextmanager
def open_member(archive: zipfile.ZipFile, name: str):
    """A CSV member as a stream, without extracting it to disk."""
    if archive.getinfo(name).compress_type != DEFLATE64:
        with archive.open(name) as raw:
            yield raw
        return
    seven = shutil.which("7z") or shutil.which("7za")
    if seven is None:
        raise RuntimeError(f"{name} uses Deflate64: install 7-Zip to read it")
    proc = subprocess.Popen([seven, "e", "-so", archive.filename, name], stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        yield proc.stdout
    finally:
        proc.stdout.close()
        if proc.wait() not in (0, None):
            raise RuntimeError(f"7-Zip failed on {name}")


def is_day(name: str) -> bool:
    """A daily CSV, not a macOS resource file (__MACOSX/._name, found in November 2024)."""
    base = name.rsplit("/", 1)[-1]
    return name.lower().endswith(".csv") and "__MACOSX" not in name and not base.startswith("._")


def filter_day(archive: zipfile.ZipFile, name: str, target: Path) -> dict:
    start = time.perf_counter()
    read = kept = 0
    partial = target.with_suffix(".parquet.part")
    writer = pq.ParquetWriter(partial, SCHEMA, compression="zstd")
    try:
        with open_member(archive, name) as raw:
            reader = pd.read_csv(raw, sep=";", dtype=str, chunksize=CHUNK_ROWS, encoding="utf-8")
            for chunk in reader:
                read += len(chunk)
                trains = clean_chunk(chunk)
                kept += len(trains)
                writer.write_table(pa.Table.from_pandas(trains[SCHEMA.names], schema=SCHEMA, preserve_index=False))
        writer.close()
    except BaseException:
        writer.close()
        partial.unlink(missing_ok=True)
        raise
    partial.replace(target)
    return {"day": name[:10], "rows": read, "train_rows": kept, "seconds": round(time.perf_counter() - start, 1)}


def ingest(month: str, days: int | None = None) -> list[dict]:
    archive_path = download(month)
    folder = STOPS / month
    folder.mkdir(parents=True, exist_ok=True)
    report = []
    with zipfile.ZipFile(archive_path) as archive:
        names = sorted(n for n in archive.namelist() if is_day(n))[:days]
        for name in names:
            target = folder / f"{name[:10]}.parquet"
            if target.exists():
                continue
            stats = filter_day(archive, name, target)
            stats["megabytes"] = round(target.stat().st_size / 1e6, 1)
            report.append(stats)
            print(stats, flush=True)
    return report


def load_month(month: str) -> pd.DataFrame:
    """Finished days only: an interrupted day leaves a .part file, which is never read."""
    paths = sorted((STOPS / month).glob("????-??-??.parquet"))
    return pd.concat([pd.read_parquet(path) for path in paths], ignore_index=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("month", help="YYYY-MM")
    parser.add_argument("--days", type=int, default=None)
    args = parser.parse_args()
    ingest(args.month, args.days)


if __name__ == "__main__":
    main()
