"""NIfTI-1 <-> ANTsPy <-> pyrobex adapters.

What each tool reads and writes (checked on this dataset):
- dcm2niix writes NIfTI-1 (.nii.gz): int16, units mm, qform = sform (code 1), RAS axes.
- The PD25 atlas files are NIfTI-1 float32 with units 'unknown', qform_code 0, sform_code 1.
- ANTsPy works on ANTsImage objects (ITK, LPS+ physical space). Its own converter,
  ants.from_nibabel_nifti, rewrites headers with unknown units and raises on the Philips
  0.5 mm scans (spacing 0.5000061 from the affine vs 0.5 in the header), so it is not used.
- pyrobex saves its input with `.to_filename()`, runs the ROBEX binary on an
  uncompressed .nii and returns pyrobex.io.NiftiImage wrappers (float64 data + affine),
  or ANTsImages when the environment variable USE_ANTSPY=true.

Inside the pipeline every image is an ANTsImage. Files on disk are NIfTI-1 written by
nibabel with an explicit dtype, units (mm) and qform/sform codes.
"""
from __future__ import annotations

from pathlib import Path

import nibabel as nib
import numpy as np

RAS_LPS = np.diag([-1.0, -1.0, 1.0])  # flips x and y; RAS <-> LPS
XFORM_CODES = {"unknown": 0, "scanner": 1, "aligned": 2, "talairach": 3, "mni": 4}


def nifti_info(path: str | Path) -> dict:
    """Header summary of a NIfTI file (no voxel data is read)."""
    img = nib.load(str(path))
    hdr = img.header
    return {
        "nifti_version": 2 if isinstance(img, nib.Nifti2Image) else 1,
        "shape": tuple(int(s) for s in img.shape),
        "dtype": str(hdr.get_data_dtype()),
        "voxel_mm": tuple(round(float(z), 4) for z in hdr.get_zooms()[:3]),
        "units": hdr.get_xyzt_units()[0],
        "qform_code": int(hdr["qform_code"]),
        "sform_code": int(hdr["sform_code"]),
        "axcodes": "".join(nib.aff2axcodes(img.affine)),
    }


def load_nifti1(path: str | Path) -> nib.Nifti1Image:
    """Load a 3D NIfTI file as a nibabel Nifti1Image.

    NIfTI-2 files are converted to NIfTI-1 and a trailing singleton 4th dimension
    (dcm2niix writes 256x256x192x1 for some scans) is dropped.
    """
    img = nib.load(str(path))
    if img.ndim == 4 and img.shape[3] == 1:
        img = img.slicer[..., 0]
    if img.ndim != 3:
        raise ValueError(f"{path}: expected a 3D image, got shape {img.shape}")
    if not isinstance(img, nib.Nifti1Image):
        img = nib.Nifti1Image(np.asanyarray(img.dataobj), img.affine, dtype=img.get_data_dtype())
    return img


def affine_to_ants_geometry(affine: np.ndarray, max_shear_deg: float = 0.5):
    """Split a RAS+ voxel-to-world affine into ITK (LPS+) origin, spacing and direction.

    A small shear (from rounding in the DICOM geometry) is removed by taking the
    closest orthonormal direction matrix; a shear above `max_shear_deg` raises.
    """
    m = RAS_LPS @ np.asarray(affine, dtype=np.float64)[:3, :3]
    spacing = np.linalg.norm(m, axis=0)
    direction = m / spacing
    u, _, vt = np.linalg.svd(direction)
    ortho = u @ vt
    cos = np.clip(np.sum(direction * ortho, axis=0), -1.0, 1.0)
    shear = float(np.degrees(np.arccos(cos)).max())
    if shear > max_shear_deg:
        raise ValueError(f"affine shear {shear:.2f} deg exceeds {max_shear_deg} deg")
    origin = RAS_LPS @ np.asarray(affine, dtype=np.float64)[:3, 3]
    return origin, spacing, ortho


def ants_affine(img) -> np.ndarray:
    """RAS+ voxel-to-world affine of an ANTsImage."""
    direction = np.asarray(img.direction, dtype=np.float64)
    affine = np.eye(4)
    affine[:3, :3] = RAS_LPS @ direction @ np.diag(img.spacing)
    affine[:3, 3] = RAS_LPS @ np.asarray(img.origin, dtype=np.float64)
    return affine


def nifti1_to_ants(img: nib.Nifti1Image):
    """nibabel image -> float32 ANTsImage with the same voxel grid and world position."""
    import ants

    data = np.ascontiguousarray(img.get_fdata(dtype=np.float32))
    origin, spacing, direction = affine_to_ants_geometry(img.affine)
    return ants.from_numpy(data, origin=origin.tolist(), spacing=spacing.tolist(), direction=direction)


def ants_to_nifti1(img, dtype=np.float32, space: str = "scanner") -> nib.Nifti1Image:
    """ANTsImage -> nibabel Nifti1Image with units mm and qform = sform (code from `space`)."""
    affine = ants_affine(img)
    data = img.numpy()
    if np.issubdtype(np.dtype(dtype), np.integer):
        data = np.rint(data)
    out = nib.Nifti1Image(data.astype(dtype), affine)
    out.header.set_xyzt_units("mm", "sec")
    out.set_qform(affine, code=XFORM_CODES[space])
    out.set_sform(affine, code=XFORM_CODES[space])
    return out


def read_image(path: str | Path):
    """Read a NIfTI file into a float32 ANTsImage (geometry taken from nibabel's affine)."""
    return nifti1_to_ants(load_nifti1(path))


def write_image(img, path: str | Path, dtype=np.float32, space: str = "scanner") -> Path:
    """Write an ANTsImage as NIfTI-1 (.nii or .nii.gz) through nibabel."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(ants_to_nifti1(img, dtype=dtype, space=space), str(path))
    return path


def same_grid(a, b, atol: float = 1e-3) -> bool:
    """True when two ANTsImages share shape, spacing, origin and direction."""
    return (
        tuple(a.shape) == tuple(b.shape)
        and np.allclose(a.spacing, b.spacing, atol=atol)
        and np.allclose(a.origin, b.origin, atol=atol)
        and np.allclose(a.direction, b.direction, atol=atol)
    )


def to_robex_input(img) -> nib.Nifti1Image:
    """ANTsImage -> Nifti1Image that pyrobex can save with `.to_filename()`."""
    return ants_to_nifti1(img, dtype=np.float32)


def from_robex_output(obj, reference, is_mask: bool = False):
    """Convert a pyrobex result (pyrobex NiftiImage, nibabel image or ANTsImage) to an
    ANTsImage on the grid of `reference`, resampling if ROBEX changed the grid."""
    import ants

    if isinstance(obj, ants.ANTsImage):
        out = obj.clone("float")
    else:
        if hasattr(obj, "to_nibabel"):  # pyrobex.io.NiftiImage
            obj = nib.Nifti1Image(np.asarray(obj.data, dtype=np.float32), obj.affine)
        out = nifti1_to_ants(obj)
    if not same_grid(out, reference):
        out = ants.resample_image_to_target(out, reference, interp_type="nearestNeighbor" if is_mask else "linear")
    if is_mask:
        out = ants.threshold_image(out, 0.5, 1e9, 1, 0)
    return out
