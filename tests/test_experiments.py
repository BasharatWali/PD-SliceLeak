import numpy as np
import pandas as pd
import pytest

from pdsliceleak import experiments as ex
from pdsliceleak.splits import subject_overlap
from pdsliceleak.train import TrainConfig


def make_meta(n_pd=30, n_hc=26, per_subject=5, seed=0):
    rng = np.random.default_rng(seed)
    subj_labels = np.array([1] * n_pd + [0] * n_hc)
    subj_sex = np.where(rng.random(len(subj_labels)) < np.where(subj_labels == 1, 0.67, 0.49), "M", "F")
    return pd.DataFrame({
        "slice_id": np.arange(len(subj_labels) * per_subject),
        "subject": np.repeat([f"S{i:03d}" for i in range(len(subj_labels))], per_subject),
        "label": np.repeat(subj_labels, per_subject),
        "sex": np.repeat(subj_sex, per_subject),
    })


def test_permuted_labels_keep_counts_and_subjects():
    meta = make_meta()
    new = ex.permute_subject_labels(meta, seed=1)
    per_subject = pd.Series(new).groupby(meta["subject"]).nunique()
    assert (per_subject == 1).all()  # one label per subject
    assert new.sum() == meta["label"].sum()  # class counts unchanged
    assert not np.array_equal(new, meta["label"].to_numpy())
    assert np.array_equal(new, ex.permute_subject_labels(meta, seed=1))


@pytest.mark.parametrize("n_repeats", [1, 2])
def test_cv_folds_have_no_subject_in_two_splits(n_repeats):
    meta = make_meta()
    labels = meta["label"].to_numpy()
    folds = ex.cv_folds(meta, labels, n_splits=5, n_repeats=n_repeats)
    assert len(folds) == 5 * n_repeats
    for f in folds:
        names = ex._split_names(len(meta), f)
        assert set(names) == {"train", "val", "test"}  # every slice assigned once
        assert subject_overlap(meta["subject"], names) == {"train-val": 0, "train-test": 0, "val-test": 0}
    for r in range(n_repeats):  # within a repeat, the test folds cover every subject exactly once
        tests = np.concatenate([f["test"] for f in folds if f["run"].startswith(f"r{r}f")])
        assert sorted(tests) == list(range(len(meta)))


def test_cv_validation_is_about_ten_percent():
    meta = make_meta(124, 107)
    folds = ex.cv_folds(meta, meta["label"].to_numpy(), n_repeats=1)
    for f in folds:
        n = len(meta)
        assert len(f["val"]) / n == pytest.approx(0.1, abs=0.03)
        assert len(f["test"]) / n == pytest.approx(0.2, abs=0.03)


def test_slice_folds_leak_subjects():
    meta = make_meta(124, 107)
    folds = ex.slice_folds(meta["label"].to_numpy(), seeds=(0,))
    assert subject_overlap(meta["subject"], ex._split_names(len(meta), folds[0]))["train-test"] > 0


def test_sex_rule_uses_training_subjects_only():
    meta = pd.DataFrame({"subject": ["a", "a", "b", "c", "d"], "sex": ["M", "M", "M", "F", "F"], "label": [1, 1, 0, 0, 1]})
    labels = meta["label"].to_numpy()
    p = ex.sex_rule_proba(meta, labels, train_idx=[0, 1, 2, 3], test_idx=[4])
    assert p.tolist() == [0.0]  # only training female (c) is HC
    p = ex.sex_rule_proba(meta, labels, train_idx=[0, 1, 2, 3], test_idx=[0])
    assert p.tolist() == [0.5]  # training males: a (PD) and b (HC), counted once per subject


def test_sex_probe_detects_encoded_sex():
    rng = np.random.default_rng(0)
    sex = np.where(rng.random(200) < 0.5, "M", "F")
    feats = rng.normal(size=(200, 16))
    feats[:, 0] += (sex == "M") * 3
    res = ex.sex_probe(feats, sex, np.arange(150), np.arange(150, 200))
    assert res["auc"] > 0.9
    noise = ex.sex_probe(rng.normal(size=(200, 16)), sex, np.arange(150), np.arange(150, 200))
    assert noise["auc"] < 0.8


def test_subject_level_and_per_sex_metrics():
    pred = pd.DataFrame({"subject": ["a", "a", "b", "b", "c", "c"], "sex": ["M", "M", "F", "F", "M", "M"],
                         "label": [1, 1, 0, 0, 0, 0], "p_pd": [0.9, 0.3, 0.2, 0.4, 0.6, 0.7]})
    subj = ex.subject_level(pred)
    assert subj.set_index("subject")["p_pd"].round(2).to_dict() == {"a": 0.6, "b": 0.3, "c": 0.65}
    m = ex._main_metrics(pred)
    assert m["n_test"] == 6 and m["n_test_subjects"] == 3
    assert m["subj_accuracy"] == pytest.approx(2 / 3)
    s = ex.per_sex_metrics(pred)
    assert s["M_n"] == 4 and s["F_n"] == 2 and s["F_accuracy"] == 1.0


def test_run_experiment_is_resumable(tmp_path):
    meta = make_meta(10, 10)
    images = np.random.rand(len(meta), 40, 40).astype(np.float32)
    folds = ex.cv_folds(meta, meta["label"].to_numpy(), n_splits=5, n_repeats=1)[:2]
    cfg = TrainConfig(batch_size=32, max_epochs=1, patience=1, log_every=0, device="cpu")
    res = ex.run_experiment(images, meta, folds, tmp_path, "subject_cv", cfg)
    assert list(res["run"]) == ["r0f0", "r0f1"]
    assert (res["shared_train-test"] == 0).all()
    for col in ("accuracy", "subj_accuracy", "sex_probe_auc", "sex_probe_auc_untrained", "M_accuracy"):
        assert col in res
    assert (tmp_path / "test_predictions_subject_cv_r0f1.csv").exists()
    again = ex.run_experiment(images, meta, folds, tmp_path, "subject_cv", cfg)  # nothing left to run
    assert len(again) == 2
    assert set(ex.comparison_table({"cv": again}).columns) == {"paper (Table 6)", "cv"}
    assert ex.metrics_from_predictions(tmp_path.glob("test_predictions_*.csv"))["run"].tolist() == ["subject_cv_r0f0", "subject_cv_r0f1"]
    assert list(ex.per_sex_table(again).columns) == ["M", "F"]


def test_sex_baseline_on_folds():
    meta = make_meta(40, 40)
    folds = ex.cv_folds(meta, meta["label"].to_numpy(), n_repeats=1)
    res = ex.sex_baseline(meta, folds)
    assert len(res) == 5 and res["accuracy"].between(0, 1).all()
    assert np.allclose(res["accuracy"], res["subj_accuracy"])  # same prediction for all slices of a subject


def test_corrected_ttest_is_more_conservative():
    from scipy import stats
    rng = np.random.default_rng(0)
    d = rng.normal(0.03, 0.05, 25)
    res = ex.corrected_ttest(d)
    plain = stats.ttest_1samp(d, 0.0)
    assert res["n"] == 25 and res["mean"] == pytest.approx(d.mean())
    assert abs(res["t"]) < abs(plain.statistic) and res["p"] > plain.pvalue
    assert ex.corrected_ttest(d, test_train_ratio=0.0)["p"] == pytest.approx(plain.pvalue)
