"""2D slice extraction from scans registered to the PD25 template.

The paper takes the median slice and two slices on each side (5 per subject) because the
substantia nigra lies in the middle of the brain; its Fig. 7 shows whole-head slices. Here
all scans share the PD25 grid, so the 5 slices are centred on the centroid of the PD25
substantia nigra labels (axial z = 66 for the 1 mm template), and every slice is cut with
the same square box around the template's head.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

ATLAS_DIR = Path(__file__).resolve().parents[1] / "atlas" / "PD25"
TEMPLATE = "PD25-T1MPRAGE-template-1mm.nii.gz"
SUBCORTICAL = "PD25-subcortical-1mm.nii.gz"
SN_LABELS = (3, 4)  # left and right substantia nigra (PD25-subcortical-labels.csv)
PLANES = {"sagittal": 0, "coronal": 1, "axial": 2}


@lru_cache(maxsize=4)
def sn_centroid(atlas_dir: str = str(ATLAS_DIR)) -> tuple[int, int, int]:
    """Voxel (x, y, z) of the substantia nigra centroid on the PD25 1 mm grid."""
    labels = np.rint(np.asanyarray(nib.load(str(Path(atlas_dir) / SUBCORTICAL)).dataobj)).astype(int)
    idx = np.argwhere(np.isin(labels, SN_LABELS)).mean(axis=0)
    return tuple(int(round(v)) for v in idx)


def slice_indices(center: int, n: int = 5) -> list[int]:
    """`n` consecutive slice indices centred on `center` (n odd)."""
    if n < 1 or n % 2 == 0:
        raise ValueError("n must be a positive odd number")
    return list(range(center - n // 2, center + n // 2 + 1))


def take_slices(volume: np.ndarray, indices, axis: int = 2) -> np.ndarray:
    """Stack of 2D slices (n, H, W), rotated so anterior (axial) or superior is at the top."""
    if min(indices) < 0 or max(indices) >= volume.shape[axis]:
        raise IndexError(f"slices {indices} outside axis {axis} of size {volume.shape[axis]}")
    return np.stack([np.rot90(np.take(volume, i, axis=axis)) for i in indices])


def normalize_volume(volume: np.ndarray, lower: float = 0.5, upper: float = 99.5) -> np.ndarray:
    """Scale to [0, 1] between the lower/upper percentiles of non-zero voxels, then clip."""
    vals = volume[volume > 0]
    if vals.size == 0:
        return np.zeros_like(volume, dtype=np.float32)
    lo, hi = np.percentile(vals, [lower, upper])
    return np.clip((volume - lo) / max(hi - lo, 1e-6), 0, 1).astype(np.float32)


def square_box(mask2d: np.ndarray, margin: int = 2) -> tuple[int, int, int, int]:
    """Square (row0, row1, col0, col1) around the True pixels, centred, with a margin."""
    rows, cols = np.nonzero(mask2d)
    r0, r1, c0, c1 = rows.min(), rows.max() + 1, cols.min(), cols.max() + 1
    side = max(r1 - r0, c1 - c0) + 2 * margin
    rc, cc = (r0 + r1) // 2, (c0 + c1) // 2
    return rc - side // 2, rc - side // 2 + side, cc - side // 2, cc - side // 2 + side


def crop_square(stack: np.ndarray, box: tuple[int, int, int, int]) -> np.ndarray:
    """Crop (..., H, W) to `box`, zero-padding where the box leaves the image."""
    r0, r1, c0, c1 = box
    h, w = stack.shape[-2:]
    pad = [(0, 0)] * (stack.ndim - 2) + [(max(0, -r0), max(0, r1 - h)), (max(0, -c0), max(0, c1 - w))]
    padded = np.pad(stack, pad)
    r0, c0 = r0 + pad[-2][0], c0 + pad[-1][0]
    return padded[..., r0 : r0 + (r1 - box[0]), c0 : c0 + (c1 - box[2])]


def head_box(indices, axis: int = 2, atlas_dir: str | Path = ATLAS_DIR, frac: float = 0.05, margin: int = 2):
    """Square crop box around the template's head on the chosen slices."""
    template = nib.load(str(Path(atlas_dir) / TEMPLATE)).get_fdata(dtype=np.float32)
    stack = take_slices(template, indices, axis)
    return tuple(int(v) for v in square_box((stack > frac * stack.max()).any(axis=0), margin))


def build_slice_dataset(
    cohort: pd.DataFrame,
    registered_dir: str | Path,
    out_dir: str | Path,
    atlas_dir: str | Path = ATLAS_DIR,
    plane: str = "axial",
    n: int = 5,
    center: int | None = None,
    name: str | None = None,
) -> tuple[np.ndarray, pd.DataFrame]:
    """Cut `n` slices per registered scan and save <name>.npz (images) + <name>.csv (one row per slice).

    `cohort` needs the IDA columns Subject ID, Image ID, Research Group, Sex, Age and `label`
    (PD = 1). Images are float16 in [0, 1] at the template resolution (1 mm).
    """
    axis = PLANES[plane]
    center = sn_centroid(str(atlas_dir))[axis] if center is None else center
    indices = slice_indices(center, n)
    box = head_box(indices, axis, atlas_dir)
    name = name or f"slices_{plane}{n}"

    images, rows, missing = [], [], []
    for _, r in cohort.iterrows():
        subject, image_id = str(r["Subject ID"]), str(r["Image ID"])
        path = Path(registered_dir) / f"sub-{subject}_I{image_id}_pd25.nii.gz"
        if not path.exists():
            missing.append(path.name)
            continue
        volume = normalize_volume(nib.load(str(path)).get_fdata(dtype=np.float32))
        stack = crop_square(take_slices(volume, indices, axis), box)
        for i, img in zip(indices, stack):
            images.append(img)
            rows.append(
                {
                    "subject": subject,
                    "image_id": image_id,
                    "group": r["Research Group"],
                    "sex": r["Sex"],
                    "age": r["Age"],
                    "label": int(r["label"]),
                    "slice_index": i,
                    "offset": i - center,
                }
            )
    if not images:
        raise FileNotFoundError(f"no registered scans found in {registered_dir}")

    images = np.stack(images).astype(np.float16)
    meta = pd.DataFrame(rows)
    meta.insert(0, "slice_id", np.arange(len(meta)))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / f"{name}.npz", images=images)
    meta.to_csv(out_dir / f"{name}.csv", index=False)
    info = {"plane": plane, "axis": axis, "center": center, "indices": indices, "crop_box": box,
            "shape": list(images.shape), "n_scans": len(cohort) - len(missing), "missing": missing}
    (out_dir / f"{name}.json").write_text(json.dumps(info, indent=2))
    return images, meta


def load_slice_dataset(out_dir: str | Path, name: str = "slices_axial5") -> tuple[np.ndarray, pd.DataFrame]:
    """Load the images (float32, (N, H, W)) and per-slice table written by build_slice_dataset."""
    out_dir = Path(out_dir)
    images = np.load(out_dir / f"{name}.npz")["images"].astype(np.float32)
    meta = pd.read_csv(out_dir / f"{name}.csv", dtype={"subject": str, "image_id": str})
    if len(meta) != len(images):
        raise ValueError(f"{name}: {len(images)} images but {len(meta)} rows")
    return images, meta
