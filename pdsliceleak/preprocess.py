"""Preprocessing of one 3D FLAIR scan.

Steps (each is its own function; `preprocess_scan` chains them):
1. read_image            NIfTI-1 -> ANTsImage (see nifti_io)
2. n4_bias_correct       ANTsPy N4 bias field correction inside a head mask
3. brain_extract         optional ROBEX brain extraction (pyrobex)
4. register_to_template  ANTsPy affine + SyN registration to the MNI PD25 T1-MPRAGE 1 mm template
5. write_image           ANTsImage -> NIfTI-1 on the template grid (193 x 229 x 193, 1 mm)

The benchmark (Hussain et al. 2025) registers non-linearly to the PD25 T1-MPRAGE 1 mm atlas
and then runs N4 (ANTs 2.3.1). It describes no brain extraction, and its Fig. 7 shows
whole-head slices, so `skull_strip=False` reproduces the paper. Two deliberate choices:
- N4 runs before registration, in the scan's own space, where the smooth bias field it
  models lives; registration then works on the corrected image.
- FLAIR is registered to a T1 template, so both stages use Mattes mutual information.
"""
from __future__ import annotations

import os
import re
import shutil
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import ants
import numpy as np

from .nifti_io import from_robex_output, read_image, to_robex_input, write_image

ATLAS_DIR = Path(__file__).resolve().parents[1] / "atlas" / "PD25"
TEMPLATE = "PD25-T1MPRAGE-template-1mm.nii.gz"
TEMPLATE_MASK = "PD25-atlas-mask-1mm.nii.gz"
SCAN_NAME = re.compile(r"sub-(?P<subject>[^_]+)_I(?P<image_id>\d+)")


@lru_cache(maxsize=4)
def load_template(atlas_dir: str = str(ATLAS_DIR), brain_only: bool = False):
    """PD25 T1-MPRAGE 1 mm template (whole head, or multiplied by the brain mask)."""
    template = read_image(Path(atlas_dir) / TEMPLATE)
    return template * load_template_mask(atlas_dir) if brain_only else template


@lru_cache(maxsize=4)
def load_template_mask(atlas_dir: str = str(ATLAS_DIR)):
    """PD25 brain mask (1 inside the brain, 0 outside)."""
    return ants.threshold_image(read_image(Path(atlas_dir) / TEMPLATE_MASK), 0.5, 1e9, 1, 0)


def head_mask(img):
    """Foreground (head) mask: intensities above the image mean, morphologically cleaned."""
    return ants.get_mask(img, cleanup=2)


def n4_bias_correct(img, mask=None, shrink_factor: int = 4, iterations=(50, 50, 50, 50), tol: float = 1e-7):
    """N4 bias field correction (ANTsPy). Uses a head mask when none is given."""
    data = img.numpy()
    if data.min() < 0:  # N4 needs non-negative intensities
        img = img.new_image_like(np.clip(data, 0, None))
    mask = head_mask(img) if mask is None else mask
    return ants.n4_bias_field_correction(
        img, mask=mask, shrink_factor=shrink_factor, convergence={"iters": list(iterations), "tol": tol}
    )


def brain_extract(img, seed: int = 0):
    """ROBEX brain extraction through pyrobex. Returns (brain, mask) as ANTsImages on the input grid.

    ROBEX was trained on T1-weighted scans; check its masks on FLAIR before relying on them.
    """
    from pyrobex.robex import robex

    _, mask = robex(to_robex_input(img), seed=seed)
    mask = from_robex_output(mask, img, is_mask=True)
    return img * mask, mask


def register_to_template(
    moving,
    fixed,
    transform: str = "SyN",
    reg_iterations=(40, 20, 0),
    seed: int = 42,
    keep_dir: str | Path | None = None,
):
    """Register `moving` to `fixed` (affine + SyN, Mattes MI) and return (warped, transform files).

    Transform files are written to a temporary folder (the SyN warp is ~100 MB) and deleted,
    unless `keep_dir` is given. The seed fixes ANTs' metric sampling; with several ITK threads
    results can still differ in the last decimals between runs.
    """
    ants.config._random_seed = seed  # passed to antsRegistration as --random-seed
    kept = []
    with tempfile.TemporaryDirectory(prefix="pdsl_reg_") as tmp:
        reg = ants.registration(
            fixed=fixed,
            moving=moving,
            type_of_transform=transform,
            reg_iterations=tuple(reg_iterations),
            aff_metric="mattes",
            syn_metric="mattes",
            outprefix=str(Path(tmp) / "reg_"),
        )
        if keep_dir is not None:
            keep_dir = Path(keep_dir)
            keep_dir.mkdir(parents=True, exist_ok=True)
            for f in reg["fwdtransforms"]:
                kept.append(str(shutil.copy(f, keep_dir / Path(f).name)))
    return reg["warpedmovout"], kept


def mutual_information(a, b) -> float:
    """ANTs Mattes mutual information metric (more negative = better aligned)."""
    return float(ants.image_mutual_information(a, b))


def save_qc_png(img, path: str | Path, mask=None, title: str = "") -> Path:
    """Three orthogonal slices through the substantia nigra with the template brain outline."""
    from matplotlib.figure import Figure  # no pyplot: does not change the notebook backend

    from .slices import sn_centroid

    arr = img.numpy()
    m = mask.numpy() > 0 if mask is not None else None
    x, y, z = sn_centroid()
    views = [
        ("axial", lambda a: np.rot90(a[:, :, z])),
        ("coronal", lambda a: np.rot90(a[:, y, :])),
        ("sagittal", lambda a: np.rot90(a[x, :, :])),
    ]
    vmax = np.percentile(arr[arr > 0], 99.5) if (arr > 0).any() else 1
    fig = Figure(figsize=(9, 3.4), dpi=100)
    for i, (name, view) in enumerate(views):
        ax = fig.add_subplot(1, 3, i + 1)
        ax.imshow(view(arr), cmap="gray", vmin=0, vmax=vmax)
        if m is not None:
            ax.contour(view(m), levels=[0.5], colors="r", linewidths=0.6)
        ax.set_title(name, fontsize=9)
        ax.axis("off")
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)
    return path


def preprocess_scan(
    nifti_path: str | Path,
    out_dir: str | Path,
    atlas_dir: str | Path = ATLAS_DIR,
    skull_strip: bool = False,
    transform: str = "SyN",
    reg_iterations=(40, 20, 0),
    seed: int = 42,
    qc_dir: str | Path | None = None,
    keep_transforms: bool = False,
    overwrite: bool = False,
) -> dict:
    """N4 -> (optional ROBEX) -> registration to PD25 for one scan; returns a log record.

    Output: <out_dir>/<scan name>_pd25.nii.gz, float32 N4-corrected intensities on the PD25 grid.
    Existing outputs are skipped unless `overwrite` is set.
    """
    nifti_path, out_dir = Path(nifti_path), Path(out_dir)
    stem = nifti_path.name.removesuffix(".gz").removesuffix(".nii")
    match = SCAN_NAME.search(stem)
    out = out_dir / f"{stem}_pd25.nii.gz"
    record = {
        "subject": match["subject"] if match else "",
        "image_id": match["image_id"] if match else "",
        "input": str(nifti_path),
        "output": str(out),
        "skull_strip": skull_strip,
    }
    if out.exists() and not overwrite:
        return {**record, "status": "skipped"}

    t0 = time.time()
    img = read_image(nifti_path)
    corrected = n4_bias_correct(img)
    t_n4 = time.time()

    moving = corrected
    if skull_strip:
        moving, brain_mask = brain_extract(corrected, seed=seed)
        record["brain_ml"] = round(float(brain_mask.sum()) * float(np.prod(brain_mask.spacing)) / 1000, 1)
    t_bet = time.time()

    fixed = load_template(str(atlas_dir), brain_only=skull_strip)
    keep = out_dir / "transforms" / stem if keep_transforms else None
    warped, _ = register_to_template(moving, fixed, transform, reg_iterations, seed, keep)
    t_reg = time.time()

    tmp = out.with_name(f".{out.name}")  # write, then rename: no half-written outputs
    write_image(warped, tmp, dtype=np.float32, space="mni")
    os.replace(tmp, out)

    if qc_dir is not None:
        save_qc_png(warped, Path(qc_dir) / f"{stem}.png", mask=load_template_mask(str(atlas_dir)), title=stem)

    return {
        **record,
        "status": "ok",
        "input_shape": "x".join(map(str, img.shape)),
        "input_voxel_mm": "x".join(f"{s:.2f}" for s in img.spacing),
        "mattes_mi": round(mutual_information(fixed, warped), 4),
        "n4_s": round(t_n4 - t0, 1),
        "skull_strip_s": round(t_bet - t_n4, 1),
        "registration_s": round(t_reg - t_bet, 1),
    }
