"""PD-SliceLeak: slice-level leakage and sex shortcuts in 2D MRI classification of Parkinson's disease.

Modules (imported on demand so the training side does not need ANTs or pyrobex):
    convert     DICOM -> NIfTI-1 with dcm2niix
    nifti_io    NIfTI-1 <-> ANTsPy <-> pyrobex adapters
    preprocess  N4, optional brain extraction, registration to PD25
    batch       batched parallel processing of many scans
    slices      2D slice extraction on the PD25 grid
    splits      slice-level and subject-level splits
    model       TransPD-Net
    train       training, metrics and multi-seed runs
"""

__version__ = "0.1.0"
