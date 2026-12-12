import numpy as np
import pandas as pd
import pytest
import torch

from pdsliceleak import train
from pdsliceleak.model import TransPDNet


def test_binary_metrics_known_values():
    y = np.array([1, 1, 1, 1, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.2, 0.1, 0.3, 0.6, 0.4])
    m = train.binary_metrics(y, p)
    assert (m["tp"], m["fn"], m["tn"], m["fp"]) == (3, 1, 3, 1)
    assert m["accuracy"] == 0.75 and m["sensitivity"] == 0.75 and m["specificity"] == 0.75
    assert m["auc"] == pytest.approx(13 / 16)  # 13 of 16 PD/HC pairs ranked correctly


def test_to_tensor_shape():
    x = train.to_tensor(np.random.rand(7, 182, 182).astype(np.float16), img_size=64)
    assert x.shape == (7, 3, 64, 64) and x.dtype == torch.float32
    assert torch.equal(x[:, 0], x[:, 2])


def test_fit_and_early_stopping():
    torch.manual_seed(0)
    x, y = torch.rand(24, 3, 64, 64), np.array([0, 1] * 12)
    cfg = train.TrainConfig(batch_size=8, max_epochs=4, patience=2, log_every=0, device="cpu")
    model, hist = train.fit(TransPDNet(), x[:16], y[:16], x[16:], y[16:], cfg)
    assert 1 <= len(hist) <= 4 and 1 <= hist.attrs["best_epoch"] <= len(hist)
    assert train.predict_proba(model, x[16:]).shape == (8,)


def test_run_seeds_writes_results(tmp_path):
    n_subj = 20
    meta = pd.DataFrame({
        "slice_id": range(n_subj * 5),
        "subject": np.repeat([f"S{i}" for i in range(n_subj)], 5),
        "label": np.repeat([1, 0] * (n_subj // 2), 5),
        "sex": np.repeat(["M", "F"] * (n_subj // 2), 5),
    })
    images = np.random.rand(len(meta), 70, 70).astype(np.float32)
    cfg = train.TrainConfig(batch_size=32, max_epochs=1, patience=1, log_every=0, device="cpu")
    res = train.run_seeds(images, meta, split="subject", seeds=(0, 1), cfg=cfg, out_dir=tmp_path)
    assert list(res["seed"]) == [0, 1]
    assert (res["shared_train-test"] == 0).all()  # subject-level split: no shared subjects
    assert (tmp_path / "results_subject.csv").exists() and (tmp_path / "transpdnet_subject_seed1.pt").exists()
    assert set(train.summarize(res).index) == set(train.PAPER_TABLE6)
