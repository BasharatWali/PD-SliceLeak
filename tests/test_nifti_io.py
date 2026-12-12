import nibabel as nib
import numpy as np
import pytest

ants = pytest.importorskip("ants")
from pdsliceleak import nifti_io  # noqa: E402


def oblique_affine(spacing=(0.5000061, 1.0, 1.0), angle_deg=7.0):
    """Sagittal-ish acquisition with a rotation and float noise in the spacing (as on Philips scans)."""
    a = np.radians(angle_deg)
    rot = np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]])
    affine = np.eye(4)
    affine[:3, :3] = rot @ np.diag(spacing)
    affine[:3, 3] = [-95.2, -130.7, -110.1]
    return affine


def test_nifti_ants_round_trip_keeps_geometry(tmp_path):
    data = np.random.rand(20, 24, 18).astype(np.float32)
    img = nib.Nifti1Image(data, oblique_affine())
    img.header.set_xyzt_units("mm", "sec")
    a = nifti_io.nifti1_to_ants(img)
    assert a.shape == data.shape
    assert np.allclose(a.numpy(), data)
    assert np.allclose(nifti_io.ants_affine(a), img.affine, atol=1e-4)
    # same geometry as ITK's own reader
    nib.save(img, tmp_path / "x.nii.gz")
    itk = ants.image_read(str(tmp_path / "x.nii.gz"))
    assert nifti_io.same_grid(a, itk, atol=1e-3)


def test_write_image_is_nifti1_with_mm_units(tmp_path):
    a = nifti_io.nifti1_to_ants(nib.Nifti1Image(np.random.rand(8, 9, 10).astype(np.float32), oblique_affine()))
    p = nifti_io.write_image(a, tmp_path / "out.nii.gz", space="mni")
    info = nifti_io.nifti_info(p)
    assert info["nifti_version"] == 1 and info["units"] == "mm"
    assert info["qform_code"] == info["sform_code"] == 4
    assert np.allclose(nib.load(p).affine, nifti_io.ants_affine(a), atol=1e-4)


def test_mask_written_as_uint8(tmp_path):
    a = nifti_io.nifti1_to_ants(nib.Nifti1Image((np.random.rand(6, 6, 6) > 0.5).astype(np.float32), np.eye(4)))
    p = nifti_io.write_image(a, tmp_path / "mask.nii.gz", dtype=np.uint8)
    assert nib.load(p).get_data_dtype() == np.uint8


def test_unknown_units_and_singleton_4d(tmp_path):
    """PD25 has units 'unknown'; dcm2niix sometimes writes a trailing 1-length dimension."""
    img = nib.Nifti1Image(np.random.rand(7, 8, 9, 1).astype(np.float32), np.eye(4))
    nib.save(img, tmp_path / "x4d.nii.gz")
    a = nifti_io.read_image(tmp_path / "x4d.nii.gz")
    assert a.dimension == 3 and a.shape == (7, 8, 9)


def test_large_shear_is_rejected():
    affine = np.eye(4)
    affine[0, 1] = 0.2  # ~11 degrees of shear
    with pytest.raises(ValueError):
        nifti_io.affine_to_ants_geometry(affine)


def test_robex_output_adapter_handles_pyrobex_wrapper():
    ref = nifti_io.nifti1_to_ants(nib.Nifti1Image(np.random.rand(10, 10, 10).astype(np.float32), oblique_affine((1, 1, 1))))

    class FakeRobexImage:  # mimics pyrobex.io.NiftiImage
        def __init__(self, data, affine):
            self.data, self.affine = data, affine

        def to_nibabel(self):
            raise AssertionError("not used")

    mask = (np.random.rand(10, 10, 10) > 0.5).astype(np.float64)
    out = nifti_io.from_robex_output(FakeRobexImage(mask, nifti_io.ants_affine(ref)), ref, is_mask=True)
    assert nifti_io.same_grid(out, ref)
    assert set(np.unique(out.numpy())) <= {0.0, 1.0}
    assert np.array_equal(out.numpy(), mask.astype(np.float32))
