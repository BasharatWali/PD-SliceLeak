# PD-SliceLeak

**Slice-level leakage and sex shortcuts in 2D MRI classification of Parkinson's disease**

This project reproduces and extends Hussain et al., "A swin transformer and CNN fusion framework for accurate Parkinson disease classification in MRI", *Scientific Reports* 15, 15117 (2025). [doi:10.1038/s41598-025-93671-5](https://doi.org/10.1038/s41598-025-93671-5)

The paper reports 96% accuracy with a slice-level data split. This project first reproduces that result. It then checks how much of the accuracy survives a subject-level split, and whether the remaining accuracy beats a sex-only baseline, on PPMI 3D T2-FLAIR MRI (231 subjects: 124 PD, 107 controls).

- Proposal: [PROPOSAL.md](PROPOSAL.md) (PDF: [docs/proposal/PROPOSAL.pdf](docs/proposal/PROPOSAL.pdf))
- Status: Table 6 reproduced with the slice-level split (accuracy 96.0 ± 1.5% over 5 seeds; paper 96%; results in [`results/table6`](results/table6)); subject-level extension ready to run
- Data: [PPMI](https://www.ppmi-info.org) (access by application). Under the PPMI data use agreement, no MRI data, derived images or notebook outputs showing scans are stored in this repository.

## Setup

Preprocessing needs Python 3.10–3.13 (ANTsPy 0.6.3 has no wheels for 3.14):

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only laptop
.venv/bin/pip install -e ".[preprocess,train,dev]"
python scripts/get_pd25.py atlas/PD25   # MNI PD25 atlas files (CC BY-NC-SA 3.0)
```

## Pipeline

| Step | Where | Code |
|---|---|---|
| Cohort selection from the IDA search export | laptop | `scripts/select_cohort.py` |
| DICOM → NIfTI-1 (dcm2niix; multi-file series and single-file enhanced DICOM) | laptop | `pdsliceleak/convert.py` |
| N4 bias correction, registration to PD25 T1-MPRAGE 1 mm (ANTsPy), optional ROBEX brain extraction | laptop | `pdsliceleak/preprocess.py`, `pdsliceleak/nifti_io.py` |
| Batched parallel processing with a resumable log | laptop | `pdsliceleak/batch.py` |
| 5 axial slices per subject at the substantia nigra | laptop | `pdsliceleak/slices.py` |
| Slice-level (paper) and subject-level splits | Colab | `pdsliceleak/splits.py` |
| TransPD-Net, training, metrics | Colab | `pdsliceleak/model.py`, `pdsliceleak/train.py` |
| Subject-level CV, random-label control, sex-only baseline, sex probe, per-sex metrics | Colab | `pdsliceleak/experiments.py` |

Notebooks: [`01_preprocessing`](notebooks/01_preprocessing.ipynb) (laptop), [`02_reproduce_table6`](notebooks/02_reproduce_table6.ipynb) (Colab) and [`03_subject_split_extension`](notebooks/03_subject_split_extension.ipynb) (Colab).

## Tests

```bash
python -m pytest -q
```

Tests cover model output and feature shapes, that no subject appears in two splits (subject-level split and every cross-validation fold), the random-label control, the sex-only baseline and probe, slice extraction and NIfTI conversions between nibabel and ANTsPy. They use synthetic data only.

Author: Basharat Ali · Advanced Python Capstone (Track A), NUST
