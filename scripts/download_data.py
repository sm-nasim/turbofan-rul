"""Download the NASA C-MAPSS turbofan degradation dataset.

The data is a U.S. Government work published by NASA (public access, no
copyright in the U.S.). It is NOT stored in this repository; this script fetches
it from NASA's open-data portal. Please cite:

    A. Saxena and K. Goebel (2008). "Turbofan Engine Degradation Simulation
    Data Set", NASA Ames Prognostics Data Repository, NASA Ames Research
    Center, Moffett Field, CA.

Usage:
    python scripts/download_data.py [--out data/CMAPSS]
"""

from __future__ import annotations

import argparse
import io
import urllib.request
import zipfile
from pathlib import Path

URL = "https://data.nasa.gov/docs/legacy/CMAPSSData.zip"
EXPECTED = [f"{kind}_FD00{i}.txt" for kind in ("train", "test", "RUL") for i in range(1, 5)]


def download(out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    if all((out_dir / name).exists() for name in EXPECTED):
        print(f"Data already present in {out_dir}")
        return

    print(f"Downloading {URL} ...")
    with urllib.request.urlopen(URL, timeout=120) as resp:
        payload = resp.read()
    print(f"Downloaded {len(payload) / 1e6:.1f} MB")

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        for member in zf.namelist():
            name = Path(member).name
            # Only extract the expected plain-text files (guards against odd paths in the archive).
            if name in EXPECTED or name == "readme.txt":
                (out_dir / name).write_bytes(zf.read(member))

    missing = [n for n in EXPECTED if not (out_dir / n).exists()]
    if missing:
        raise RuntimeError(f"Archive did not contain: {missing}")
    print(f"Extracted {len(EXPECTED)} files to {out_dir}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=Path("data/CMAPSS"))
    download(parser.parse_args().out)
