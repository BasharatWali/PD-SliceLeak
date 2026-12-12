# Slice-Level Leakage and Sex Shortcuts in 2D MRI Classification of Parkinson's Disease

**Basharat Ali** · Registration No. 452373 · Advanced Python Capstone, NUST · 27 November 2026, updated 12 December 2026\
**Track:** A\
Repository: https://github.com/BasharatWali/PD-SliceLeak · Original PDF (27 November, before the dataset change): [docs/proposal/PROPOSAL.pdf](docs/proposal/PROPOSAL.pdf)

*Change since the submitted proposal:* once PPMI access was granted, the dataset changed from OpenNeuro ds005892 (T1w, 55 subjects) to PPMI 3D T2-FLAIR (231 subjects), the database the benchmark itself uses. The research question, method and evaluation are unchanged.

### 1. Benchmark paper
S. S. Hussain, P. M. Shah, H. Dawood, X. Degang, A. Alshamayleh, M. A. Khan, and T. M. Ghazal, "A swin transformer and CNN fusion framework for accurate Parkinson disease classification in MRI," *Scientific Reports*, vol. 15, Art. no. 15117, 2025. https://doi.org/10.1038/s41598-025-93671-5
- **Venue and rank:** *Scientific Reports*, Scimago Q1 (Multidisciplinary). 70 citations (OpenAlex, 27 Nov 2026). Open access.
- **Code and data:** no code was released, so I re-implemented the model (TransPD-Net) from the paper. The paper uses PPMI T2-weighted MRI [3]; this project uses the same database (access by application).

### 2. Result to reproduce
**Table 6**, TransPD-Net test performance: **accuracy 96%**, sensitivity 97%, specificity 95%, AUC 96 (the abstract gives 95). The model was trained on 2,490 mid-brain slices from 498 subjects (267 PD, 231 HC). The slices were split **at slice level** into 70/10/20 train/validation/test sets, giving 499 test slices (Table 2). The primary metric is accuracy. On 40 unseen scans from another dataset, the same model reached only 67% accuracy and AUC 0.65 (Fig. 8). This suggests the slice-level test set overestimates performance.

### 3. Research question
On a PPMI 3D T2-FLAIR cohort of 231 subjects, by how many percentage points does TransPD-Net's test accuracy drop when the 70/10/20 split is made by subject instead of by slice, and does the subject-level model beat the 59.7% accuracy of a sex-only baseline?

*Why:* neighbouring slices of one person are near-duplicates, so a slice-level split puts the same subjects in both training and test sets. This inflated accuracy by 48% on PPMI [1]. PD classifiers also encode sex [2], and in this cohort sex is confounded with diagnosis: 67% of PD subjects but 49% of controls are male.

### 4. Data and compute
- **Data:** PPMI [3], downloaded from LONI IDA under the PPMI data use agreement (no images or per-subject data are published). Inclusion: 3D T2-FLAIR, 1.0 mm slices, 3 T, Screening or Baseline visit, one scan per subject. Only 107 controls have such a scan, so all of them are used, with 124 PD subjects sampled at the paper's PD:HC ratio (267:231) with a fixed seed: **231 subjects** (PD 83 M / 41 F; HC 52 M / 55 F). Five axial slices per subject give **1,155 slices**. Majority class: 53.7%; sex-only rule (male → PD): 59.7%.
- **Known deviations:** 231 instead of 498 subjects. The paper says "T2-weighted", but its example images (Fig. 7) show FLAIR contrast. N4 runs before registration rather than after.
- **Pipeline:** dcm2niix (multi-file series and single-file enhanced DICOM) → ANTsPy N4 bias correction → affine + SyN registration (Mattes mutual information) to the MNI PD25 T1-MPRAGE 1 mm template [4], as in the paper → five whole-head axial slices centred on the PD25 substantia nigra (no skull stripping, matching the paper's Fig. 7), resized to 64 × 64 → TransPD-Net in PyTorch: Swin stages 2-2-6-2 with cosine attention, a 4-layer CNN branch and stage-wise fusion (40.5 M parameters). Training uses the paper's settings (Adam, learning rate 3×10⁻⁴, batch 256, dropout 0.3, up to 500 epochs with early stopping, patience 50). Metrics are computed with scikit-learn.
- **Compute:** conversion and registration ran on a laptop CPU in parallel batches (about 15 h of per-scan processing in total). Training runs on Google Colab (T4 GPU) at 2–3 minutes per run (the extension needs 35 runs).

### 5. Plan
- **Checkpoint (4 December): done.**
  - Preprocessing and slice extraction: 231/231 scans converted and registered, with visual QC.
  - TransPD-Net implemented, with pytest tests for output shapes and for no subject appearing in two splits (47 tests in total).
  - **Reproduction** of Table 6 with the paper's slice-level split (5 seeds): accuracy **96.0 ± 1.5%** (paper 96%), sensitivity 96.8 ± 1.4% (97%), specificity 95.1 ± 3.1% (95%), AUC 0.989 ± 0.011 (0.96). In every seed, 228–231 of the 231 test slices came from subjects who also had slices in the training set.
- **By 18 December (final):**
  - **extension:** the same model and slices with a subject-level split (stratified group 5-fold × 5 repeats, with validation subjects split off each training fold);
  - a random-label control (diagnoses shuffled across subjects), under both splits;
  - a sex-only baseline on the same folds, a sex probe on frozen features of the trained and the untrained network [2], and accuracy within each sex;
  - a results table comparing the paper, my reproduction and my extension;
  - a 4–6 page IEEE paper and a live demo.
- **Fallback:** if TransPD-Net is unstable under the subject-level split, I will use the paper's own Trans-Block-only ablation (Table 7) or an ImageNet ResNet-18. The slice-level vs subject-level comparison does not depend on the architecture [1], so the research question can still be answered.

### References

[1] E. Yagis et al., "Effect of data leakage in brain MRI classification using 2D convolutional neural networks," *Sci. Rep.* 11, 22544 (2021). https://doi.org/10.1038/s41598-021-01681-w

[2] R. Souza et al., "Identifying biases in a multicenter MRI database for Parkinson's disease classification: Is the disease classifier a secret site classifier?" *IEEE J. Biomed. Health Inform.* 28(4), 2047–2054 (2024). https://doi.org/10.1109/JBHI.2024.3352513

[3] K. Marek et al., "The Parkinson Progression Marker Initiative (PPMI)," *Prog. Neurobiol.* 95(4), 629–635 (2011). https://doi.org/10.1016/j.pneurobio.2011.09.005

[4] Y. Xiao et al., "A dataset of multi-contrast population-averaged brain MRI atlases of a Parkinson's disease cohort," *Data Brief* 12, 370–379 (2017). https://doi.org/10.1016/j.dib.2017.04.013

*LLM use: Claude (Anthropic) assisted with the literature search, the implementation and the editing of this proposal.*
