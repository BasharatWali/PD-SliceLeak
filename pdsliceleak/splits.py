"""Train/validation/test splits of a slice table.

- slice_level_split: the benchmark's split. Slices are shuffled and divided 70/10/20 within
  each class, ignoring which subject a slice came from, so the 5 near-identical slices of
  one subject usually land in more than one split (leakage).
- subject_level_split: the same ratios, but whole subjects are assigned to one split
  (stratified by diagnosis), so no subject appears in two splits.
- stratified_group_kfold: repeated subject-level k-fold for the final extension.
"""
from __future__ import annotations

from itertools import combinations

import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, train_test_split

SPLITS = ("train", "val", "test")
PAPER_RATIOS = (0.7, 0.1, 0.2)


def _three_way(strata: np.ndarray, ratios, seed: int) -> dict[str, np.ndarray]:
    """Stratified train/val/test indices into `strata` (one entry per unit being split)."""
    train_frac, val_frac, test_frac = (r / sum(ratios) for r in ratios)
    idx = np.arange(len(strata))
    rest, test = train_test_split(idx, test_size=test_frac, stratify=strata, random_state=seed)
    train, val = train_test_split(
        rest, test_size=val_frac / (train_frac + val_frac), stratify=strata[rest], random_state=seed
    )
    return {"train": train, "val": val, "test": test}


def slice_level_split(labels, ratios=PAPER_RATIOS, seed: int = 0) -> np.ndarray:
    """Paper's split: one split name per slice, stratified by class, subjects ignored."""
    labels = np.asarray(labels)
    parts = _three_way(labels, ratios, seed)
    out = np.empty(len(labels), dtype=object)
    for name, idx in parts.items():
        out[idx] = name
    return out


def subject_level_split(subjects, labels, ratios=PAPER_RATIOS, seed: int = 0) -> np.ndarray:
    """One split name per slice; all slices of a subject share a split (stratified by class)."""
    subjects, labels = np.asarray(subjects).astype(str), np.asarray(labels)
    uniq, first = np.unique(subjects, return_index=True)
    subj_labels = labels[first]
    for s, lab in zip(uniq, subj_labels):
        if np.any(labels[subjects == s] != lab):
            raise ValueError(f"subject {s} has slices with different labels")
    parts = _three_way(subj_labels, ratios, seed)
    subject_split = {}
    for name, idx in parts.items():
        subject_split.update({s: name for s in uniq[idx]})
    return np.array([subject_split[s] for s in subjects], dtype=object)


def subject_overlap(subjects, splits) -> dict[str, int]:
    """Number of subjects shared by each pair of splits (all zero = no leakage)."""
    subjects, splits = np.asarray(subjects).astype(str), np.asarray(splits)
    sets = {name: set(subjects[splits == name]) for name in SPLITS}
    return {f"{a}-{b}": len(sets[a] & sets[b]) for a, b in combinations(SPLITS, 2)}


def stratified_group_kfold(subjects, labels, n_splits: int = 5, n_repeats: int = 5, seed: int = 0):
    """Yield (repeat, fold, train_idx, test_idx) for repeated subject-level stratified k-fold."""
    subjects, labels = np.asarray(subjects).astype(str), np.asarray(labels)
    for repeat in range(n_repeats):
        cv = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed + repeat)
        for fold, (train_idx, test_idx) in enumerate(cv.split(np.zeros(len(labels)), labels, subjects)):
            yield repeat, fold, train_idx, test_idx
