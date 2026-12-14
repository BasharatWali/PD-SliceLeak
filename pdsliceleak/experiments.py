"""Extension experiments (final milestone).

- Subject-level cross-validation: stratified group 5-fold x 5 repeats; inside each training
  fold, 1/8 of the subjects (10 % of all) form the validation set for early stopping, so the
  overall proportions match the paper's 70/10/20.
- Random-label control: diagnoses shuffled across subjects (class counts kept, all slices of
  a subject share the new label). With a slice-level split the model can still score above
  chance by recognising subjects; with a subject-level split it should not.
- Sex-only baseline: per training fold, P(PD | sex) among training subjects.
- Sex probe: logistic regression predicting sex from the frozen 768-d fused features of the
  trained model, and of the same network before training as a reference.
- Subject-level and per-sex metrics from the saved test predictions.

Every run appends one row to <out_dir>/results_<name>.csv and writes its history and test
predictions; runs already in the results file are skipped, so a disconnected Colab session
can simply be restarted.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .model import TransPDNet
from .splits import slice_level_split, stratified_group_kfold, subject_overlap
from .train import PAPER_TABLE6, TrainConfig, binary_metrics, fit, predict_proba, set_seed, to_tensor

METRICS = ("accuracy", "sensitivity", "specificity", "auc")


# ------------------------------------------------------------------ labels and folds
def permute_subject_labels(meta: pd.DataFrame, seed: int = 0) -> np.ndarray:
    """Random-label control: shuffle diagnoses across subjects; every slice keeps its subject's new label."""
    subj = meta.drop_duplicates("subject")
    new = dict(zip(subj["subject"], np.random.default_rng(seed).permutation(subj["label"].to_numpy())))
    return meta["subject"].map(new).to_numpy().astype(int)


def train_val_by_subject(meta: pd.DataFrame, idx: np.ndarray, labels: np.ndarray, val_frac: float = 0.125,
                         seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Split training-fold slices into train/val by subject, stratified by label."""
    idx = np.asarray(idx)
    sub = pd.DataFrame({"subject": meta["subject"].to_numpy()[idx], "label": labels[idx]})
    subj = sub.drop_duplicates("subject")
    _, val_subj = train_test_split(subj["subject"].to_numpy(), test_size=val_frac, stratify=subj["label"].to_numpy(),
                                   random_state=seed)
    in_val = sub["subject"].isin(set(val_subj)).to_numpy()
    return idx[~in_val], idx[in_val]


def cv_folds(meta: pd.DataFrame, labels: np.ndarray, n_splits: int = 5, n_repeats: int = 5, seed: int = 0,
             val_frac: float = 0.125) -> list[dict]:
    """Subject-level stratified group k-fold (repeated), each with a subject-level validation split."""
    folds = []
    for repeat, fold, tr, te in stratified_group_kfold(meta["subject"].to_numpy(), labels, n_splits, n_repeats, seed):
        run_seed = seed + 100 * repeat + fold
        tr, va = train_val_by_subject(meta, tr, labels, val_frac, seed=run_seed)
        folds.append({"run": f"r{repeat}f{fold}", "seed": run_seed, "train": tr, "val": va, "test": te})
    return folds


def slice_folds(labels: np.ndarray, seeds=(0, 1, 2, 3, 4)) -> list[dict]:
    """The paper's slice-level 70/10/20 split, one per seed."""
    folds = []
    for s in seeds:
        split = slice_level_split(labels, seed=s)
        folds.append({"run": f"seed{s}", "seed": s, **{k: np.flatnonzero(split == k) for k in ("train", "val", "test")}})
    return folds


# ------------------------------------------------------------------ baselines and probes
def sex_rule_proba(meta: pd.DataFrame, labels: np.ndarray, train_idx, test_idx) -> np.ndarray:
    """Sex-only baseline: P(PD) for a test slice = share of PD among training subjects of the same sex."""
    tr = pd.DataFrame({"subject": meta["subject"].to_numpy()[train_idx], "sex": meta["sex"].to_numpy()[train_idx],
                       "label": labels[train_idx]}).drop_duplicates("subject")
    p_by_sex = tr.groupby("sex")["label"].mean()
    return meta["sex"].iloc[test_idx].map(p_by_sex).fillna(tr["label"].mean()).to_numpy(dtype=float)


def sex_baseline(meta: pd.DataFrame, folds: list[dict], labels: np.ndarray | None = None) -> pd.DataFrame:
    """Sex-only baseline evaluated on the same test folds as the networks (no training needed)."""
    labels = meta["label"].to_numpy() if labels is None else labels
    rows = []
    for f in folds:
        p = sex_rule_proba(meta, labels, f["train"], f["test"])
        pred = meta.iloc[f["test"]][["subject", "sex"]].assign(label=labels[f["test"]], p_pd=p)
        rows.append({"run": f["run"], **_main_metrics(pred)})
    return pd.DataFrame(rows)


@torch.no_grad()
def extract_features(model: TransPDNet, x: torch.Tensor, batch_size: int = 512) -> np.ndarray:
    """Fused 768-d features (input of the Dense-Block) for every slice."""
    model.eval()
    device = next(model.parameters()).device
    return torch.cat([model.features(x[i : i + batch_size].to(device)).cpu() for i in range(0, len(x), batch_size)]).numpy()


def sex_probe(features: np.ndarray, sex: np.ndarray, train_idx, test_idx) -> dict:
    """Linear probe for sex (male = 1) trained on training-fold slices, scored on test-fold slices."""
    y = (np.asarray(sex) == "M").astype(int)
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000))
    clf.fit(features[train_idx], y[train_idx])
    p = clf.predict_proba(features[test_idx])[:, 1]
    return {"auc": roc_auc_score(y[test_idx], p), "bacc": balanced_accuracy_score(y[test_idx], (p >= 0.5).astype(int))}


# ------------------------------------------------------------------ metrics on predictions
def subject_level(pred: pd.DataFrame) -> pd.DataFrame:
    """Average the slice probabilities of each subject (one row per subject)."""
    return pred.groupby("subject", as_index=False).agg(label=("label", "first"), sex=("sex", "first"), p_pd=("p_pd", "mean"))


def _main_metrics(pred: pd.DataFrame) -> dict:
    """Slice-level metrics plus subject-level ones (prefix subj_)."""
    m = binary_metrics(pred["label"], pred["p_pd"])
    subj = subject_level(pred)
    s = binary_metrics(subj["label"], subj["p_pd"])
    return {**{k: m[k] for k in METRICS}, **{f"subj_{k}": s[k] for k in METRICS}, "n_test": m["n"], "n_test_subjects": s["n"]}


def per_sex_metrics(pred: pd.DataFrame) -> dict:
    """Accuracy, sensitivity, specificity and AUC within male and within female test subjects (slice level)."""
    out = {}
    for sex, part in pred.groupby("sex"):
        m = binary_metrics(part["label"], part["p_pd"])
        out.update({f"{sex}_{k}": m[k] for k in METRICS})
        out[f"{sex}_n"] = m["n"]
    return out


# ------------------------------------------------------------------ runner
def run_experiment(images: np.ndarray, meta: pd.DataFrame, folds: list[dict], out_dir: str | Path, name: str,
                   cfg: TrainConfig | None = None, labels: np.ndarray | None = None, probe: bool = True,
                   model_kwargs: dict | None = None) -> pd.DataFrame:
    """Train and test TransPD-Net on every fold; resumable. Returns all rows of results_<name>.csv."""
    cfg = cfg or TrainConfig()
    labels = meta["label"].to_numpy().astype(int) if labels is None else np.asarray(labels).astype(int)
    model_kwargs = {"dropout": cfg.dropout, "img_size": cfg.img_size, **(model_kwargs or {})}
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    results_path = out_dir / f"results_{name}.csv"
    done = set(pd.read_csv(results_path)["run"].astype(str)) if results_path.exists() else set()
    x_all = to_tensor(images, cfg.img_size)
    sex = meta["sex"].to_numpy()

    for i, f in enumerate(folds, 1):
        if f["run"] in done:
            continue
        t0 = time.time()
        set_seed(f["seed"])
        model = TransPDNet(**model_kwargs)
        row = {"run": f["run"], "seed": f["seed"]}
        if probe:  # same network before training: how much sex is linearly readable from untrained features
            pr = sex_probe(extract_features(model, x_all), sex, f["train"], f["test"])
            row.update({"sex_probe_auc_untrained": pr["auc"], "sex_probe_bacc_untrained": pr["bacc"]})
        model, hist = fit(model, x_all[f["train"]], labels[f["train"]], x_all[f["val"]], labels[f["val"]], cfg, f["seed"])
        pred = meta.iloc[f["test"]][["slice_id", "subject", "sex"]].assign(label=labels[f["test"]])
        pred["p_pd"] = predict_proba(model, x_all[f["test"]])
        row.update(_main_metrics(pred))
        row.update(per_sex_metrics(pred))
        if probe:
            pr = sex_probe(extract_features(model, x_all), sex, f["train"], f["test"])
            row.update({"sex_probe_auc": pr["auc"], "sex_probe_bacc": pr["bacc"]})
        overlap = subject_overlap(meta["subject"].to_numpy(), _split_names(len(meta), f))
        row.update({"best_epoch": hist.attrs["best_epoch"], "epochs_run": len(hist), "minutes": round((time.time() - t0) / 60, 2),
                    "n_train": len(f["train"]), "n_val": len(f["val"]), **{f"shared_{k}": v for k, v in overlap.items()}})

        hist.to_csv(out_dir / f"history_{name}_{f['run']}.csv", index=False)
        pred.to_csv(out_dir / f"test_predictions_{name}_{f['run']}.csv", index=False)
        pd.concat([pd.read_csv(results_path) if results_path.exists() else None, pd.DataFrame([row])]).to_csv(results_path, index=False)
        print(f"[{name}] {i}/{len(folds)} {f['run']}: acc {row['accuracy']:.3f} auc {row['auc']:.3f} | "
              f"subject acc {row['subj_accuracy']:.3f} | shared train-test subjects {overlap['train-test']} | "
              f"best epoch {row['best_epoch']} | {row['minutes']:.1f} min", flush=True)
    return pd.read_csv(results_path)


def _split_names(n: int, fold: dict) -> np.ndarray:
    names = np.full(n, "", dtype=object)
    for k in ("train", "val", "test"):
        names[fold[k]] = k
    return names


# ------------------------------------------------------------------ summary
def corrected_ttest(values, ref: float = 0.0, test_train_ratio: float = 0.25) -> dict:
    """Corrected resampled t-test (Nadeau & Bengio 2003) for k-fold x r results that share training data.

    `values` are per-run scores or paired differences; tests whether their mean differs from `ref`.
    The variance is inflated by (1/n + n_test/n_train) instead of 1/n.
    """
    x = np.asarray(values, dtype=float)
    n = len(x)
    t = (x.mean() - ref) / np.sqrt((1 / n + test_train_ratio) * x.var(ddof=1))
    return {"mean": x.mean() - ref, "t": t, "p": 2 * stats.t.sf(abs(t), n - 1), "n": n}


def mean_sd(df: pd.DataFrame, cols=METRICS) -> pd.Series:
    """'mean ± sd' strings over runs for the given columns."""
    return pd.Series({c: f"{df[c].mean():.3f} ± {df[c].std(ddof=1):.3f}" for c in cols if c in df})


def metrics_from_predictions(paths) -> pd.DataFrame:
    """Slice- and subject-level metrics recomputed from saved test_predictions_*.csv files (one row per file)."""
    rows = []
    for p in sorted(map(Path, paths)):
        pred = pd.read_csv(p, dtype={"subject": str})
        rows.append({"run": p.stem.removeprefix("test_predictions_"), **_main_metrics(pred), **per_sex_metrics(pred)})
    return pd.DataFrame(rows)


def per_sex_table(results: pd.DataFrame) -> pd.DataFrame:
    """Metrics within male (M) and female (F) test subjects, mean ± sd over runs."""
    return pd.DataFrame({
        sex: pd.Series({m: f"{results[f'{sex}_{m}'].mean():.3f} ± {results[f'{sex}_{m}'].std(ddof=1):.3f}" for m in METRICS})
        for sex in ("M", "F") if f"{sex}_accuracy" in results
    })


def comparison_table(experiments: dict[str, pd.DataFrame], paper: dict = PAPER_TABLE6) -> pd.DataFrame:
    """Rows = metrics (slice level, then subject level); columns = paper + each experiment (mean ± sd over runs)."""
    cols = list(METRICS) + [f"subj_{m}" for m in METRICS]
    table = {"paper (Table 6)": pd.Series({m: f"{v:.2f}" for m, v in paper.items()})}
    for name, df in experiments.items():
        table[name] = mean_sd(df, cols)
    return pd.DataFrame(table).reindex(cols).fillna("")
