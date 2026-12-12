import nibabel as nib
import numpy as np
import pandas as pd
import pytest

from pdsliceleak import slices


def test_slice_indices():
    assert slices.slice_indices(66, 5) == [64, 65, 66, 67, 68]
    with pytest.raises(ValueError):
        slices.slice_indices(66, 4)


def test_take_slices_shape_and_bounds():
    vol = np.random.rand(193, 229, 193).astype(np.float32)
    stack = slices.take_slices(vol, [64, 65, 66, 67, 68], axis=2)
    assert stack.shape == (5, 229, 193)  # rot90: rows = y (anterior at top), cols = x
    assert np.array_equal(stack[2], np.rot90(vol[:, :, 66]))
    with pytest.raises(IndexError):
        slices.take_slices(vol, [191, 192, 193], axis=2)


def test_crop_square_pads_outside_image():
    stack = np.ones((5, 10, 8))
    out = slices.crop_square(stack, (-2, 10, -3, 9))
    assert out.shape == (5, 12, 12)
    assert out[:, :2].sum() == 0 and out[:, :, :3].sum() == 0


def test_square_box_is_square():
    mask = np.zeros((50, 40), bool)
    mask[10:30, 5:15] = True
    r0, r1, c0, c1 = slices.square_box(mask, margin=2)
    assert r1 - r0 == c1 - c0 == 24


def test_normalize_volume_range():
    vol = np.random.rand(20, 20, 20).astype(np.float32) * 1000
    out = slices.normalize_volume(vol)
    assert out.dtype == np.float32 and out.min() >= 0 and out.max() <= 1


def test_build_slice_dataset(tmp_path):
    """Synthetic 'registered' scans on a small grid with a fake atlas."""
    atlas, reg, out = tmp_path / "atlas", tmp_path / "registered", tmp_path / "slices"
    atlas.mkdir(), reg.mkdir()
    shape, affine = (30, 36, 32), np.eye(4)
    template = np.zeros(shape, np.float32)
    template[5:25, 4:32, 3:29] = 1
    labels = np.zeros(shape, np.int16)
    labels[12:14, 16:18, 14:17] = 3
    labels[17:19, 16:18, 14:17] = 4
    nib.save(nib.Nifti1Image(template, affine), atlas / slices.TEMPLATE)
    nib.save(nib.Nifti1Image(labels, affine), atlas / slices.SUBCORTICAL)
    cohort = pd.DataFrame({"Subject ID": ["101", "102", "103"], "Image ID": ["11", "12", "13"],
                           "Research Group": ["PD", "Control", "PD"], "Sex": ["M", "F", "F"],
                           "Age": [60, 61, 62], "label": [1, 0, 1]})
    for s, i in zip(cohort["Subject ID"][:2], cohort["Image ID"][:2]):  # scan 103 left out on purpose
        nib.save(nib.Nifti1Image(np.random.rand(*shape).astype(np.float32) * template, affine),
                 reg / f"sub-{s}_I{i}_pd25.nii.gz")

    images, meta = slices.build_slice_dataset(cohort, reg, out, atlas_dir=atlas, n=5)
    assert slices.sn_centroid(str(atlas)) == (15, 16, 15)
    assert images.shape[0] == len(meta) == 10 and images.shape[1] == images.shape[2]
    assert meta.groupby("subject").size().tolist() == [5, 5]
    assert meta["slice_index"].tolist()[:5] == [13, 14, 15, 16, 17]
    loaded, meta2 = slices.load_slice_dataset(out, "slices_axial5")
    assert loaded.shape == images.shape and meta2["subject"].tolist() == meta["subject"].tolist()
