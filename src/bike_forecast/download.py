"""Obtain and verify the unchanged UCI archive, hourly CSV and attribution."""

import argparse
import hashlib
from io import BytesIO
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile


SOURCE_URL = "https://archive.ics.uci.edu/static/public/275/bike%2Bsharing%2Bdataset.zip"
ARCHIVE_SHA256 = "b70182d0d0508e9abbb79306ce5c0cec34869000f8220175ac83d11dbe845401"
HOUR_SHA256 = "e03de4ee4ef4dc376ac6e04bf829673c6269e8eba5c60fa121640fa2f829504f"


def download_data(destination=Path("data/raw")) -> Path:
    """Verify before writing; never overwrite a differing existing source file."""
    destination = Path(destination)
    archive_path = destination / "bike-sharing.zip"
    if archive_path.exists():
        archive = archive_path.read_bytes()
    else:
        with urlopen(SOURCE_URL, timeout=60) as response:
            archive = response.read()
    if hashlib.sha256(archive).hexdigest() != ARCHIVE_SHA256:
        raise ValueError("UCI archive checksum differs from the documented source; inspect it before use.")
    with ZipFile(BytesIO(archive)) as source:
        # Read named members only; archive paths are never extracted to disk.
        files = {name: source.read(name) for name in ("hour.csv", "Readme.txt")}
    if hashlib.sha256(files["hour.csv"]).hexdigest() != HOUR_SHA256:
        raise ValueError("hour.csv checksum differs from the documented source.")
    files["bike-sharing.zip"] = archive
    for name, content in files.items():
        existing = destination / name
        if existing.exists() and existing.read_bytes() != content:
            raise FileExistsError(f"Refusing to overwrite modified source file: {existing}")
    destination.mkdir(parents=True, exist_ok=True)
    for name, content in files.items():
        path = destination / name
        if not path.exists():
            path.write_bytes(content)
    return destination / "hour.csv"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination", type=Path, default=Path("data/raw"))
    args = parser.parse_args()
    print(f"Verified hourly source: {download_data(args.destination)}")


if __name__ == "__main__":
    main()
