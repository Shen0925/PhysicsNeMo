"""Verify the supplied CSV. Download only if missing and --download was supplied."""
from pathlib import Path
import argparse
import csv
import hashlib
import io
import re
from urllib.request import urlopen

SOURCE = Path(__file__).resolve().parent / "source"
DATA = SOURCE/"heat_sink_Pr5_clipped2.csv"
EXPECTED = "382dc0f3869e506535fe72b61d4b4834fc790d53985fdb54a65642117a2163c7"


def check(content):
    if hashlib.sha256(content).hexdigest() != EXPECTED:
        raise ValueError("CSV differs from the original dataset. Restore the original file from the archive.")
    reader = csv.DictReader(io.StringIO(content.decode("utf-8-sig")))
    rows = [(r["Points:0"], r["Points:1"]) for r in reader]
    if (len(rows),len(set(rows))) != (13200,6600):
        raise ValueError("Unexpected number of points")
    print("PASS  CSV: SHA-256, 13,200 rows, 6,600 distinct (x,y) locations")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download", action="store_true")
    args=parser.parse_args()
    if DATA.is_file():
        check(DATA.read_bytes())
    elif args.download:
        config=(SOURCE/"config.yaml").read_text(encoding="utf-8-sig")
        url=re.search(r'csv_url:\s*"(https://api\.ngc\.nvidia\.com/[^"]+)"',config).group(1)
        with urlopen(url,timeout=90) as response:
            payload=response.read(2_000_000)
        check(payload)
        with DATA.open("xb") as f:
            f.write(payload)
    else:
        parser.error("Data missing. Run python prepare_data.py --download or restore source/ from the ZIP.")
