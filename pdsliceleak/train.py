"""Training and evaluation of TransPD-Net on the 2D slice dataset.

Paper settings (Table 5): Adam, learning rate 3e-4, batch size 256, dropout 0.3, up to
500 epochs with early stopping (patience 50). Inputs are 3 x 64 x 64 (the grey slice is
repeated over 3 channels). Metrics (Table 6) treat PD as the positive class.
"""
from __future__ import annotations

import copy
import json
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import confusion_matrix, roc_auc_score

from .model import TransPDNet
from .splits import SPLITS, slice_level_split, subject_level_split, subject_overlap

PAPER_TABLE6 = {"accuracy": 0.96, "sensitivity": 0.97, "specificity": 0.95, "auc": 0.96}


@dataclass
class TrainConfig:
    lr: float = 3e-4
    batch_size: int = 256
    max_epochs: int = 500
    patience: int = 50
    dropout: float = 0.3
    img_size: int = 64
    monitor: str = "val_loss"  # or "val_acc"
    device: str = "auto"
    log_every: int = 25  # print every n epochs (0 = silent)


def set_seed(seed: int, deterministic: bool = True) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def resolve_device(device: str = "auto") -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def to_tensor(images: np.ndarray, img_size: int = 64, channels: int = 3) -> torch.Tensor:
    """(N, H, W) array in [0, 1] -> (N, channels, img_size, img_size) float tensor."""
    x = torch.as_tensor(np.asarray(images, dtype=np.float32)).unsqueeze(1)
    if x.shape[-1] != img_size or x.shape[-2] != img_size:
        x = F.interpolate(x, size=(img_size, img_size), mode="bilinear", antialias=True, align_corners=False)
    return x.repeat(1, channels, 1, 1).contiguous()


@torch.no_grad()
def predict_proba(model: torch.nn.Module, x: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    """Probability of PD (class 1) for every input."""
    model.eval()
    device = next(model.parameters()).device
    out = [torch.softmax(model(x[i : i + batch_size].to(device)), dim=1)[:, 1].cpu() for i in range(0, len(x), batch_size)]
    return torch.cat(out).numpy()


def binary_metrics(y_true, p_pd, threshold: float = 0.5) -> dict:
    """Accuracy, sensitivity (PD recall), specificity (HC recall) and ROC AUC."""
    y_true = np.asarray(y_true).astype(int)
    y_pred = (np.asarray(p_pd) >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    return {
        "accuracy": (tp + tn) / len(y_true),
        "sensitivity": tp / (tp + fn) if tp + fn else float("nan"),
        "specificity": tn / (tn + fp) if tn + fp else float("nan"),
        "auc": roc_auc_score(y_true, p_pd) if len(np.unique(y_true)) == 2 else float("nan"),
        "tp": int(tp), "tn": int(tn), "fp": int(fp), "fn": int(fn), "n": int(len(y_true)),
    }


def fit(model, x_train, y_train, x_val, y_val, cfg: TrainConfig, seed: int = 0):
    """Train with Adam and early stopping on `cfg.monitor`; returns (model with best weights, history)."""
    device = resolve_device(cfg.device)
    model = model.to(device)
    x_train, y_train = x_train.to(device), torch.as_tensor(y_train, dtype=torch.long, device=device)
    x_val, y_val = x_val.to(device), torch.as_tensor(y_val, dtype=torch.long, device=device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.lr)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    best, best_state, best_epoch, history = None, None, 0, []
    t0 = time.time()

    for epoch in range(1, cfg.max_epochs + 1):
        model.train()
        order = torch.randperm(len(x_train), generator=gen).to(device)
        total, correct, loss_sum = 0, 0, 0.0
        for i in range(0, len(order), cfg.batch_size):
            idx = order[i : i + cfg.batch_size]
            logits = model(x_train[idx])
            loss = F.cross_entropy(logits, y_train[idx])
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            loss_sum += loss.item() * len(idx)
            correct += (logits.argmax(1) == y_train[idx]).sum().item()
            total += len(idx)

        model.eval()
        with torch.no_grad():
            logits = torch.cat([model(x_val[i : i + 512]) for i in range(0, len(x_val), 512)])
            val_loss = F.cross_entropy(logits, y_val).item()
            val_acc = (logits.argmax(1) == y_val).float().mean().item()
        history.append({"epoch": epoch, "train_loss": loss_sum / total, "train_acc": correct / total,
                        "val_loss": val_loss, "val_acc": val_acc})

        score = val_loss if cfg.monitor == "val_loss" else -val_acc
        if best is None or score < best:
            best, best_epoch = score, epoch
            best_state = copy.deepcopy({k: v.detach().cpu() for k, v in model.state_dict().items()})
        if cfg.log_every and (epoch % cfg.log_every == 0 or epoch == 1):
            print(f"  epoch {epoch:3d} | train loss {loss_sum / total:.4f} acc {correct / total:.3f} | "
                  f"val loss {val_loss:.4f} acc {val_acc:.3f} | best epoch {best_epoch} | {time.time() - t0:.0f}s", flush=True)
        if epoch - best_epoch >= cfg.patience:
            break

    model.load_state_dict(best_state)
    hist = pd.DataFrame(history)
    hist.attrs["best_epoch"] = best_epoch
    return model, hist


def make_splits(meta: pd.DataFrame, split: str, seed: int) -> np.ndarray:
    if split == "slice":
        return slice_level_split(meta["label"].values, seed=seed)
    if split == "subject":
        return subject_level_split(meta["subject"].values, meta["label"].values, seed=seed)
    raise ValueError("split must be 'slice' or 'subject'")


def run_seeds(images: np.ndarray, meta: pd.DataFrame, split: str = "slice", seeds=(0, 1, 2, 3, 4),
              cfg: TrainConfig | None = None, out_dir: str | Path | None = None, model_kwargs: dict | None = None) -> pd.DataFrame:
    """Train and test one model per seed (the seed sets both the split and the initialisation).

    Writes per seed: history CSV, test predictions CSV and the best weights (.pt), plus
    results.csv and config.json in `out_dir`. Returns one row of test metrics per seed.
    """
    cfg = cfg or TrainConfig()
    model_kwargs = {"dropout": cfg.dropout, "img_size": cfg.img_size, **(model_kwargs or {})}
    out_dir = Path(out_dir) if out_dir else None
    if out_dir:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "config.json").write_text(json.dumps({"split": split, "seeds": list(seeds), "train": asdict(cfg),
                                                         "model": model_kwargs}, indent=2))
    x_all = to_tensor(images, cfg.img_size)
    y_all = meta["label"].values.astype(int)
    rows = []
    for seed in seeds:
        splits = make_splits(meta, split, seed)
        idx = {name: np.flatnonzero(splits == name) for name in SPLITS}
        overlap = subject_overlap(meta["subject"].values, splits)
        print(f"seed {seed} | {split}-level split | slices " + ", ".join(f"{k} {len(v)}" for k, v in idx.items())
              + f" | subjects shared train-test: {overlap['train-test']}", flush=True)
        set_seed(seed)
        model = TransPDNet(**model_kwargs)
        t0 = time.time()
        model, hist = fit(model, x_all[idx["train"]], y_all[idx["train"]], x_all[idx["val"]], y_all[idx["val"]], cfg, seed)
        p_test = predict_proba(model, x_all[idx["test"]])
        metrics = binary_metrics(y_all[idx["test"]], p_test)
        rows.append({"seed": seed, "split": split, **metrics, "best_epoch": hist.attrs["best_epoch"],
                     "epochs_run": len(hist), "minutes": round((time.time() - t0) / 60, 2),
                     "n_train": len(idx["train"]), "n_val": len(idx["val"]), "n_test": len(idx["test"]),
                     **{f"shared_{k}": v for k, v in overlap.items()}})
        print(f"seed {seed} | test acc {metrics['accuracy']:.3f} sens {metrics['sensitivity']:.3f} "
              f"spec {metrics['specificity']:.3f} auc {metrics['auc']:.3f} | best epoch {hist.attrs['best_epoch']}", flush=True)
        if out_dir:
            hist.to_csv(out_dir / f"history_{split}_seed{seed}.csv", index=False)
            pred = meta.iloc[idx["test"]][["slice_id", "subject", "label", "sex"]].assign(p_pd=p_test)
            pred.to_csv(out_dir / f"test_predictions_{split}_seed{seed}.csv", index=False)
            torch.save(model.state_dict(), out_dir / f"transpdnet_{split}_seed{seed}.pt")
            pd.DataFrame(rows).to_csv(out_dir / f"results_{split}.csv", index=False)
    return pd.DataFrame(rows)


def summarize(results: pd.DataFrame, paper: dict = PAPER_TABLE6) -> pd.DataFrame:
    """Mean and SD over seeds next to the paper's Table 6 values."""
    cols = list(paper)
    return pd.DataFrame({
        "paper": pd.Series(paper),
        "mean": results[cols].mean(),
        "sd": results[cols].std(ddof=1),
        "min": results[cols].min(),
        "max": results[cols].max(),
    }).round(3)
