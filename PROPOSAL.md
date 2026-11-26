# Slice-Level Leakage and Sex Shortcuts in 2D MRI Classification of Parkinson's Disease

**Basharat Ali** · Registration No. 452373 · Advanced Python Capstone, NUST · 27 November 2026\
**Track:** A\
Repository: https://github.com/BasharatWali/PD-SliceLeak · PDF version: [docs/proposal/PROPOSAL.pdf](docs/proposal/PROPOSAL.pdf)

### 1. Benchmark paper
S. S. Hussain, P. M. Shah, H. Dawood, X. Degang, A. Alshamayleh, M. A. Khan, and T. M. Ghazal, "A swin transformer and CNN fusion framework for accurate Parkinson disease classification in MRI," *Scientific Reports*, vol. 15, Art. no. 15117, 2025. https://doi.org/10.1038/s41598-025-93671-5
- **Venue and rank:** *Scientific Reports*, Scimago Q1 (Multidisciplinary). 70 citations (OpenAlex, 27 Nov 2026). Open access.
- **Code and data:** no code was released, so I will re-implement the model (TransPD-Net) from the paper. The paper uses PPMI T2-weighted MRI (https://www.ppmi-info.org, access by application).

### 2. Result to reproduce
**Table 6**, TransPD-Net test performance: **accuracy 96%**, sensitivity 97%, specificity 95%, AUC 96 (the abstract gives 95). The model was trained on 2,490 mid-brain slices from 498 subjects (267 PD, 231 HC). The slices were split **at slice level** into 70/10/20 train/validation/test sets, giving 499 test slices (Table 2). The primary metric is accuracy. On 40 unseen scans from another dataset, the same model reached only 67% accuracy and AUC 0.65 (Fig. 8). This suggests the slice-level test set overestimates performance.

### 3. Research question
On OpenNeuro ds005892, by how many percentage points does TransPD-Net's test accuracy drop when the 70/10/20 split is made by subject instead of by slice, and does the subject-level model beat the 67.3% accuracy of a sex-only baseline?

*Why:* neighbouring slices of one person are near-duplicates, so a slice-level split puts the same subjects in both training and test sets. This inflated accuracy by 48% on PPMI [1]. PD classifiers also encode sex [2], and in ds005892 sex is confounded with diagnosis.

### 4. Data and compute
- **Data:** OpenNeuro ds005892 [3] (CC0): T1w MPRAGE at 1 mm from 55 subjects on one 3T Siemens Trio. The cohort has 22 HC (7 M / 15 F) and 33 PD (22 M / 11 F). Taking five axial mid-brain slices per subject gives 275 slices. Known deviations from the paper: T1w instead of T2w, 55 instead of 498 subjects, and one site.
- **Pipeline:** ANTsPy N4 bias correction and non-linear registration to the MNI PD25 atlas, as in the paper. Then slice extraction, then TransPD-Net in PyTorch: Swin stages 2-2-6-2 with cosine attention, a 4-layer CNN branch and stage-wise fusion. Training uses the paper's settings (Adam, learning rate 3×10⁻⁴, dropout 0.3, early stopping). Metrics are computed with scikit-learn.
- **Compute:** preprocessing runs on a laptop CPU and training on Google Colab (T4 GPU). The data are small, so each run should take minutes. All steps run on Colab.

### 5. Plan
- **By 4 December (checkpoint):**
  - preprocessing and slice extraction finished;
  - TransPD-Net implemented, with pytest tests for output shapes and for no subject appearing in two splits;
  - **reproduction** of Table 6 with the paper's slice-level split (5 seeds).
- **By 18 December (final):**
  - **extension:** the same model and slices with a subject-level split (stratified group 5-fold × 5 repeats);
  - a random-label control;
  - a sex-only baseline, a sex probe on frozen features [2], and accuracy within each sex;
  - a results table comparing the paper, my reproduction and my extension;
  - a 4–6 page IEEE paper and a live demo.
- **Fallback:** if TransPD-Net cannot be reproduced faithfully, or is unstable on 275 slices, I will use the paper's own Trans-Block-only ablation (Table 7) or an ImageNet ResNet-18. The slice-level vs subject-level comparison does not depend on the architecture [1], so the research question can still be answered.

### References

[1] E. Yagis et al., "Effect of data leakage in brain MRI classification using 2D convolutional neural networks," *Sci. Rep.* 11, 22544 (2021). https://doi.org/10.1038/s41598-021-01681-w

[2] R. Souza et al., "Identifying biases in a multicenter MRI database for Parkinson's disease classification: Is the disease classifier a secret site classifier?" *IEEE J. Biomed. Health Inform.* 28(4), 2047–2054 (2024). https://doi.org/10.1109/JBHI.2024.3352513

[3] A. S. Kemp et al., OpenNeuro dataset ds005892, v1.0.0 (2025). https://doi.org/10.18112/openneuro.ds005892.v1.0.0

*LLM use: Claude (Anthropic) assisted with the literature search and the editing of this proposal.*
