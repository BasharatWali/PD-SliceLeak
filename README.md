# PD-SliceLeak

**Slice-level leakage and sex shortcuts in 2D MRI classification of Parkinson's disease**

This project reproduces and extends Hussain et al., "A swin transformer and CNN fusion framework for accurate Parkinson disease classification in MRI", *Scientific Reports* 15, 15117 (2025). [doi:10.1038/s41598-025-93671-5](https://doi.org/10.1038/s41598-025-93671-5)

The paper reports 96% accuracy with a slice-level data split. This project first reproduces that result. It then checks how much of the accuracy survives a subject-level split, and whether the remaining accuracy beats a sex-only baseline, on PPMI 3D T2-FLAIR MRI (231 subjects: 124 PD, 107 controls).

- Proposal: [PROPOSAL.md](PROPOSAL.md) (PDF: [docs/proposal/PROPOSAL.pdf](docs/proposal/PROPOSAL.pdf))
- Status: complete. Table 6 reproduced with the paper's slice-level split; subject-level extension run (results below and in [`results/`](results))
- Python skills profile: [Kaggle (basharatwali)](https://www.kaggle.com/basharatwali), public notebooks with write-ups
- Data: [PPMI](https://www.ppmi-info.org) (access by application). Under the PPMI data use agreement, no MRI data, derived images or notebook outputs showing scans are stored in this repository.

## Results

All numbers are mean ± SD over runs on the test sets (slice level). Five seeds for the slice-level split; stratified group 5-fold cross-validation repeated 5 times (25 runs) for the subject-level split.

| Model | Labels | Split | Accuracy | Sensitivity | Specificity | AUC |
|---|---|---|---|---|---|---|
| Paper (Table 6) | true | slice | 0.96 | 0.97 | 0.95 | 0.96 |
| TransPD-Net (reproduction) | true | slice | 0.960 ± 0.015 | 0.968 ± 0.014 | 0.951 ± 0.031 | 0.989 ± 0.011 |
| TransPD-Net | random | slice | 0.943 ± 0.037 | 0.935 ± 0.047 | 0.951 ± 0.031 | 0.983 ± 0.018 |
| **TransPD-Net (extension)** | true | **subject** | **0.581 ± 0.058** | 0.818 ± 0.170 | 0.306 ± 0.238 | 0.589 ± 0.065 |
| TransPD-Net | random | subject | 0.549 ± 0.029 | 0.719 ± 0.240 | 0.348 ± 0.320 | 0.586 ± 0.053 |
| Sex only, P(PD \| sex) | true | subject | 0.597 ± 0.080 | 0.671 ± 0.086 | 0.511 ± 0.105 | 0.591 ± 0.083 |
| Majority class (PD) | true | – | 0.537 | 1.000 | 0.000 | 0.500 |

![Test accuracy by split and labels](results/accuracy.png)

- **Leakage:** with the slice-level split, on average 156.4 of 157 test subjects also had slices in training. The same split gives 94% accuracy with shuffled diagnoses, so it rewards recognising subjects, not disease.
- **Subject-level split:** accuracy drops by 37.9 percentage points to 0.581. That is no better than the sex-only rule on the same 25 folds (difference −0.016 ± 0.106, corrected resampled t-test p = 0.78; better in 12 of 25 folds).
- **Sex in the features:** a linear probe recovers sex from the frozen 768-d features with AUC 0.733 ± 0.046 after training and 0.739 ± 0.046 before training. Subject-split accuracy is 0.614 for men and 0.543 for women.

Per-run results, training histories and the summary table: [`results/table6`](results/table6) and [`results/extension`](results/extension). `python scripts/summarize_results.py` recomputes the main test results and the t-tests from these files. Per-subject predictions are not published (PPMI data use agreement).

## Setup

Preprocessing needs Python 3.10–3.13 (ANTsPy 0.6.3 has no wheels for 3.14):

```bash
python3.12 -m venv .venv
.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only laptop
.venv/bin/pip install -e ".[preprocess,train,dev]"   # or, with the tested versions: pip install -r requirements.txt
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

## Project structure

```
PD-SliceLeak/
├── pdsliceleak/                  # Python package
│   ├── convert.py                # DICOM → NIfTI-1 (dcm2niix)
│   ├── nifti_io.py               # nibabel ↔ ANTsPy conversions
│   ├── preprocess.py             # N4 bias correction, registration to PD25
│   ├── batch.py                  # parallel, resumable preprocessing
│   ├── slices.py                 # 5 axial slices at the substantia nigra
│   ├── splits.py                 # slice-level and subject-level splits
│   ├── model.py                  # TransPD-Net (Swin + CNN fusion)
│   ├── train.py                  # training loop and metrics
│   └── experiments.py            # subject CV, random labels, sex baseline and probe, t-test
├── notebooks/
│   ├── 01_preprocessing.ipynb    # laptop
│   ├── 02_reproduce_table6.ipynb # Colab
│   └── 03_subject_split_extension.ipynb  # Colab
├── scripts/
│   ├── select_cohort.py          # cohort from the PPMI IDA search export
│   ├── get_pd25.py               # download the MNI PD25 atlas
│   └── summarize_results.py      # recompute the main results and t-tests
├── tests/                        # pytest suite (synthetic data only)
├── results/                      # aggregate results only, no per-subject data
│   ├── accuracy.png
│   ├── table6/                   # reproduction: 5 seeds, slice-level split
│   └── extension/                # subject CV, random labels, sex-only baseline
├── atlas/PD25/                   # atlas licence, labels and checksums (images downloaded by script)
├── docs/proposal/PROPOSAL.pdf
├── PROPOSAL.md
└── pyproject.toml
```

PPMI data (`Dataset/`), preprocessed volumes and slices, model weights and per-subject predictions stay local and are git-ignored.

## Tests

```bash
python -m pytest -q
```

Tests cover model output and feature shapes, that no subject appears in two splits (subject-level split and every cross-validation fold), the random-label control, the sex-only baseline and probe, the corrected t-test, slice extraction and NIfTI conversions between nibabel and ANTsPy. They use synthetic data only.

Author: Basharat Ali · Advanced Python Capstone (Track A), NUST · [Kaggle](https://www.kaggle.com/basharatwali)
