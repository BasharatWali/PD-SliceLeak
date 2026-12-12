import numpy as np
import pytest

from pdsliceleak.splits import (
    SPLITS,
    slice_level_split,
    stratified_group_kfold,
    subject_level_split,
    subject_overlap,
)


def make_cohort(n_pd=124, n_hc=107, per_subject=5):
    """Slice table shaped like ours: 5 slices per subject, label constant within subject."""
    subj_labels = np.array([1] * n_pd + [0] * n_hc)
    subjects = np.repeat([f"S{i:04d}" for i in range(len(subj_labels))], per_subject)
    labels = np.repeat(subj_labels, per_subject)
    return subjects, labels


@pytest.mark.parametrize("seed", range(5))
def test_no_subject_in_two_splits(seed):
    subjects, labels = make_cohort()
    splits = subject_level_split(subjects, labels, seed=seed)
    assert set(splits) == set(SPLITS)
    assert subject_overlap(subjects, splits) == {"train-val": 0, "train-test": 0, "val-test": 0}
    for s in np.unique(subjects):  # every subject's slices sit in exactly one split
        assert len(set(splits[subjects == s])) == 1


def test_subject_split_ratios_and_strata():
    subjects, labels = make_cohort()
    splits = subject_level_split(subjects, labels, seed=0)
    frac = {k: np.mean(splits == k) for k in SPLITS}
    assert frac["train"] == pytest.approx(0.7, abs=0.03)
    assert frac["val"] == pytest.approx(0.1, abs=0.03)
    assert frac["test"] == pytest.approx(0.2, abs=0.03)
    for k in SPLITS:  # PD share close to the cohort's
        assert labels[splits == k].mean() == pytest.approx(labels.mean(), abs=0.06)


def test_subject_split_rejects_mixed_labels():
    subjects, labels = make_cohort(4, 4)
    labels[0] = 1 - labels[0]
    with pytest.raises(ValueError):
        subject_level_split(subjects, labels)


def test_slice_level_split_matches_paper_ratios_and_leaks():
    subjects, labels = make_cohort()
    splits = slice_level_split(labels, seed=0)
    n = {k: int(np.sum(splits == k)) for k in SPLITS}
    assert sum(n.values()) == len(labels)
    assert n["test"] == round(0.2 * len(labels))
    assert n["val"] == pytest.approx(0.1 * len(labels), abs=2)
    # The paper's split ignores subjects: most test subjects also have slices in training.
    assert subject_overlap(subjects, splits)["train-test"] > 0.5 * len(set(subjects[splits == "test"]))


def test_splits_are_reproducible():
    subjects, labels = make_cohort()
    assert (subject_level_split(subjects, labels, seed=3) == subject_level_split(subjects, labels, seed=3)).all()
    assert (slice_level_split(labels, seed=3) == slice_level_split(labels, seed=3)).all()


def test_stratified_group_kfold_keeps_subjects_together():
    subjects, labels = make_cohort()
    folds = list(stratified_group_kfold(subjects, labels, n_splits=5, n_repeats=2))
    assert len(folds) == 10
    for _, _, train_idx, test_idx in folds:
        assert not set(subjects[train_idx]) & set(subjects[test_idx])
