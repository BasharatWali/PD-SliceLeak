"""DICOM -> NIfTI-1 conversion with dcm2niix.

IDA (PPMI) downloads are laid out as
    <root>/PPMI/<subject>/<series description>/<acquisition date>/I<image id>/*.dcm
Two cases occur in this cohort:
- "series": one 2D slice per DICOM file (180-384 files per scan); dcm2niix reads the folder.
- "single": one enhanced (multi-frame) DICOM file holding the whole 3D volume;
  dcm2niix converts that file alone (-s y).
The output is one NIfTI-1 file per scan, sub-<subject>_I<image id>.nii.gz, plus the
dcm2niix BIDS sidecar (.json, anonymised) with scanner make, model and field strength.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import nibabel as nib
import numpy as np

from .nifti_io import load_nifti1, nifti_info

IMAGE_DIR = re.compile(r"^I(\d+)$")


@dataclass(frozen=True)
class DicomSeries:
    subject: str
    image_id: str
    description: str
    acq_date: str
    path: Path
    n_files: int

    @property
    def mode(self) -> str:
        return "single" if self.n_files == 1 else "series"

    @property
    def name(self) -> str:
        return f"sub-{self.subject}_I{self.image_id}"

    def dicom_files(self) -> list[Path]:
        return sorted(p for p in self.path.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")

    def __str__(self) -> str:
        return self.name


def find_series(dicom_root: str | Path) -> list[DicomSeries]:
    """Find every I<image id> folder that holds .dcm files under `dicom_root`."""
    root = Path(dicom_root)
    found = []
    for d in sorted(root.rglob("I*")):
        m = IMAGE_DIR.match(d.name)
        if not (m and d.is_dir()):
            continue
        n = sum(1 for p in d.iterdir() if p.is_file() and p.suffix.lower() == ".dcm")
        if n == 0:
            continue
        subject, description, acq_date = d.parts[-4], d.parts[-3], d.parts[-2]
        found.append(DicomSeries(subject, m.group(1), description, acq_date, d, n))
    return found


def dcm2niix_exe() -> str:
    """Path to the dcm2niix binary (PATH first, then the active environment's bin/)."""
    exe = shutil.which("dcm2niix") or shutil.which("dcm2niix", path=str(Path(sys.executable).parent))
    if exe is None:
        raise FileNotFoundError("dcm2niix not found; install it with `pip install dcm2niix`")
    return exe


def dcm2niix_command(series: DicomSeries, out_dir: Path) -> list[str]:
    """dcm2niix call for one scan: gzip output, anonymised BIDS sidecar, fixed file name."""
    cmd = [dcm2niix_exe(), "-z", "y", "-b", "y", "-ba", "y", "-f", series.name, "-o", str(out_dir)]
    if series.mode == "single":
        return cmd + ["-s", "y", str(series.dicom_files()[0])]
    return cmd + [str(series.path)]


def convert_series(series: DicomSeries, out_dir: str | Path, overwrite: bool = False, timeout: int = 900) -> dict:
    """Convert one scan to <out_dir>/sub-<subject>_I<image id>.nii.gz and return a log record.

    dcm2niix can write more than one file for a scan (e.g. a localiser or a second echo);
    the largest 3D volume is kept and the other names are logged.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{series.name}.nii.gz"
    record = {
        "subject": series.subject,
        "image_id": series.image_id,
        "mode": series.mode,
        "n_dicom": series.n_files,
        "nifti": str(out),
    }
    if out.exists() and not overwrite:
        return {**record, "status": "skipped", **nifti_info(out)}

    with tempfile.TemporaryDirectory(dir=out_dir, prefix=".tmp_") as tmp:
        tmp = Path(tmp)
        proc = subprocess.run(dcm2niix_command(series, tmp), capture_output=True, text=True, timeout=timeout)
        outputs = sorted(tmp.glob("*.nii.gz"))
        if not outputs:
            msg = (proc.stderr or proc.stdout).strip()[-400:]
            raise RuntimeError(f"dcm2niix produced no NIfTI (exit {proc.returncode}): {msg}")
        main = max(outputs, key=lambda p: int(np.prod(nib.load(str(p)).shape)))
        img = load_nifti1(main)  # 3D NIfTI-1, singleton 4th dimension dropped
        final = tmp / "final.nii.gz"
        nib.save(img, str(final))
        os.replace(final, out)  # same folder tree: atomic, no half-written outputs
        sidecar = main.with_name(main.name.replace(".nii.gz", ".json"))
        if sidecar.exists():
            shutil.move(str(sidecar), str(out_dir / f"{series.name}.json"))
        extra = [p.name for p in outputs if p != main]

    return {**record, "status": "ok", "n_outputs": len(outputs), "extra_outputs": ";".join(extra), **nifti_info(out)}
