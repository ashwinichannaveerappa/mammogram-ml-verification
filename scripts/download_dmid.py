"""Download DMID from figshare (CC BY 4.0), check the MD5 of each file, then unzip.

Source: https://doi.org/10.6084/m9.figshare.24522883 (version 2)
Usage: python scripts/download_dmid.py [--dest DIR]
"""
import argparse
import hashlib
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

# name: (figshare file id, size in bytes, md5). Taken from the figshare API for version 2.
FILES = {
    "Metadata.xlsx": (43078363, 40_570, "e7345aca5a118754c37cb4810d8c5011"),
    "Reports.zip": (43077244, 162_988, "024ab983aeafdc1e9cb56444afa2e253"),
    "ROI Masks.zip": (43077142, 6_507_236, "72e15cfd00608b95f952ef5f5d90dec7"),
    "TIFF Images.zip": (43082470, 4_639_200_663, "8340cdaff5e8276fe6242e56755c21b7"),
}
URL = "https://ndownloader.figshare.com/files/{}"


def md5(path: Path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(name: str, file_id: int, size: int, checksum: str, dest: Path) -> Path:
    path = dest / name
    if path.exists() and path.stat().st_size == size and md5(path) == checksum:
        print(f"{name}: present and verified")
        return path
    print(f"{name}: downloading {size / 1e6:,.0f} MB")
    part = path.with_name(path.name + ".part")
    urllib.request.urlretrieve(URL.format(file_id), part)
    if part.stat().st_size != size or md5(part) != checksum:
        part.unlink()
        sys.exit(f"{name}: size or checksum mismatch, download discarded")
    part.rename(path)
    print(f"{name}: verified")
    return path


def safe_unzip(archive: Path, target: Path) -> None:
    """Unzip, refusing any entry that would land outside the target folder."""
    target = target.resolve()
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            out = (target / member.filename).resolve()
            if not out.is_relative_to(target):
                sys.exit(f"Unsafe path in {archive.name}: {member.filename}")
        z.extractall(target)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dest", default=str(ROOT / "data" / "raw"))
    dest = Path(parser.parse_args().dest)
    dest.mkdir(parents=True, exist_ok=True)
    for name, (file_id, size, checksum) in FILES.items():
        path = fetch(name, file_id, size, checksum, dest)
        if path.suffix == ".zip":
            marker = dest / f".{path.stem}.unzipped"
            if not marker.exists():
                print(f"{name}: unzipping")
                safe_unzip(path, dest)
                marker.touch()
    print(f"Done. Files are in {dest}")


if __name__ == "__main__":
    main()
