"""Download NASA C-MAPSS FD001/FD003 from a pinned mirror, with checksums."""
from __future__ import annotations

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

BASE = (
    "https://raw.githubusercontent.com/hankroark/"
    "Turbofan-Engine-Degradation/master/CMAPSSData"
)
FILES = {
    "train_FD001.txt": "963b5e22825b34d8b21c69e1aeb4af3e647050eb672ee8834ba4b5d91d2de0f8",
    "test_FD001.txt": "3cda7109ce17bafb5443f2ac926cfcf88154b941b8c4cf95eb55d1ddd6f52851",
    "RUL_FD001.txt": "a19c8ec94931949d0485bdc35118206e9c81c4547b422efb9cf86f4ceddbceca",
    "train_FD003.txt": "2abbe9968cc5e8eb091980f51b20f62bb4127336d3482cb52071d53bf23329e2",
    "test_FD003.txt": "299babd63c8d987cef079c4a425429f33b3a34797d803bbe2ad48c29dbd0d790",
    "RUL_FD003.txt": "df1e0566306b174a2de41c67a3e7a51877889598b78643fc3e5685259091b7cb",
}
ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download(target: Path, force: bool = False) -> None:
    target.mkdir(parents=True, exist_ok=True)
    for name, expected in FILES.items():
        dest = target / name
        if dest.exists() and not force:
            actual = sha256(dest)
            if actual == expected:
                print(f"ok       {name}")
                continue
            print(f"checksum mismatch, re-downloading {name}", file=sys.stderr)
        url = f"{BASE}/{name}"
        print(f"download {url}")
        request = urllib.request.Request(url, headers={"User-Agent": "rul-conformal/1.0"})
        with urllib.request.urlopen(request, timeout=120) as response:
            data = response.read()
        dest.write_bytes(data)
        actual = sha256(dest)
        if actual != expected:
            raise RuntimeError(
                f"{name}: checksum {actual} != expected {expected}"
            )
        print(f"ok       {name} ({len(data)} bytes)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dest", default=str(ROOT / "data" / "raw"), help="output directory"
    )
    parser.add_argument("--force", action="store_true", help="re-download everything")
    args = parser.parse_args()
    download(Path(args.dest), force=args.force)
    print("\nNASA PCoE page: https://www.nasa.gov/.../pcoe-data-set-repository/")
    print("Note: the official S3 archive currently returns 403; this script uses")
    print("a public GitHub mirror of the original NASA files and pins SHA-256.")


if __name__ == "__main__":
    main()
