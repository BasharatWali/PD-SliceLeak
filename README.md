# PD-SliceLeak

**Slice-level leakage and sex shortcuts in 2D MRI classification of Parkinson's disease**

This project reproduces and extends Hussain et al., "A swin transformer and CNN fusion framework for accurate Parkinson disease classification in MRI", *Scientific Reports* 15, 15117 (2025). [doi:10.1038/s41598-025-93671-5](https://doi.org/10.1038/s41598-025-93671-5)

The paper reports 96% accuracy with a slice-level data split. This project first reproduces that result. It then checks how much of the accuracy survives a subject-level split, and whether the remaining accuracy beats a sex-only baseline on T1 MRI from [OpenNeuro ds005892](https://openneuro.org/datasets/ds005892).

- Proposal: [PROPOSAL.md](PROPOSAL.md) (PDF: [docs/proposal/PROPOSAL.pdf](docs/proposal/PROPOSAL.pdf))
- Status: proposal stage
- Data: download from OpenNeuro. MRI data are not stored in this repository.

Author: Basharat Ali · Advanced Python Capstone (Track A), NUST
