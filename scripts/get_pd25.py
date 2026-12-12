"""Fetch selected files of the MNI PD25 atlas (NIfTI, version 20170213).

The benchmark (Hussain et al. 2025) registers every scan non-linearly to the
"MNI PD25-T1-MPRAGE-1 mm brain atlas". The official archive is ~2 GB because it
holds every contrast at 0.3, 0.5 and 1 mm, so this script reads the zip's
central directory over HTTP range requests and downloads only the members we need.

Source  : https://nist.mni.mcgill.ca/multi-contrast-pd25-atlas/
License : CC BY-NC-SA 3.0 (Yiming Xiao, McConnell Brain Imaging Centre, MNI, McGill)

Usage:
    python scripts/get_pd25.py --list
    python scripts/get_pd25.py atlas/PD25
"""
from __future__ import annotations

import argparse
import hashlib
import io
import shutil
import urllib.request
import zipfile
from pathlib import Path

URL = "https://packages.bic.mni.mcgill.ca/mni-models/PD25/mni_PD25_20170213_nifti.zip"
WANTED = (
    "PD25-T1MPRAGE-template-1mm",  # registration target used in the paper
    "PD25-atlas-mask-1mm",  # brain mask for the template
    "PD25-subcortical-1mm",  # subcortical labels (substantia nigra, red nucleus, ...)
    "PD25-subcortical-labels",  # label names for the segmentation
)
DOCS = ("LICENSE", "COPYING", "README")  # licence terms travel with the atlas


class HTTPRangeFile(io.RawIOBase):
    """Read-only, seekable view of a remote file using HTTP Range requests."""

    def __init__(self, url: str):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=60) as r:
            self.size = int(r.headers["Content-Length"])

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def readinto(self, buf) -> int:
        if self.pos >= self.size:
            return 0
        end = min(self.pos + len(buf), self.size) - 1
        req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{end}"})
        with urllib.request.urlopen(req, timeout=120) as r:
            if r.status != 206:
                raise OSError(f"server ignored the Range header (HTTP {r.status})")
            data = r.read()
        buf[: len(data)] = data
        self.pos += len(data)
        return len(data)


def open_remote_zip(url: str) -> zipfile.ZipFile:
    return zipfile.ZipFile(io.BufferedReader(HTTPRangeFile(url), buffer_size=4 << 20))


def is_wanted(name: str) -> bool:
    base = name.rsplit("/", 1)[-1]
    return base in DOCS or any(base.startswith(w + ".") for w in WANTED)


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("out_dir", nargs="?", type=Path, help="where to save the files (e.g. atlas/PD25)")
    ap.add_argument("--list", action="store_true", help="only list the archive contents")
    args = ap.parse_args()

    with open_remote_zip(URL) as zf:
        members = [i for i in zf.infolist() if not i.is_dir()]
        if args.list or args.out_dir is None:
            for i in members:
                print(f"{i.file_size / 1e6:9.1f} MB  {i.filename}")
            return

        picked = [i for i in members if is_wanted(i.filename)]
        missing = [w for w in WANTED if not any(is_wanted(i.filename) and w in i.filename for i in picked)]
        if missing:
            raise SystemExit(f"not found in archive: {missing}")

        args.out_dir.mkdir(parents=True, exist_ok=True)
        lines = []
        for i in picked:
            dest = args.out_dir / i.filename.rsplit("/", 1)[-1]  # basename only
            print(f"downloading {i.filename} ({i.compress_size / 1e6:.1f} MB compressed)")
            with zf.open(i) as src, dest.open("wb") as dst:  # zipfile checks the CRC on read
                shutil.copyfileobj(src, dst, 1 << 20)
            lines.append(f"{sha256(dest)}  {dest.name}")
        (args.out_dir / "SHA256SUMS").write_text("\n".join(sorted(lines, key=lambda s: s[66:])) + "\n")
        print(f"saved {len(picked)} files to {args.out_dir}")


if __name__ == "__main__":
    main()
