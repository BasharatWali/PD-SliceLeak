"""Print the main test results and t-tests from the aggregate result files (no PPMI data needed).

Usage: python scripts/summarize_results.py
"""
from pathlib import Path
import sys

import pandas as pd

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from pdsliceleak.experiments import METRICS, corrected_ttest  # noqa: E402

RES = REPO / "results"
runs = {
    "reproduction (slice split, true labels)": pd.read_csv(RES / "table6" / "results_slice.csv"),
    "random labels (slice split)": pd.read_csv(RES / "extension" / "results_random_slice.csv"),
    "extension (subject split, true labels)": pd.read_csv(RES / "extension" / "results_subject_cv.csv"),
    "random labels (subject split)": pd.read_csv(RES / "extension" / "results_random_subject.csv"),
    "sex only (subject split)": pd.read_csv(RES / "extension" / "results_sex_only.csv"),
}
cols = [*METRICS, *(f"subj_{m}" for m in METRICS), "M_accuracy", "F_accuracy", "M_auc", "F_auc",
        "sex_probe_auc", "sex_probe_auc_untrained", "shared_train-test", "n_test_subjects", "best_epoch", "minutes"]
for name, df in runs.items():
    print(f"\n{name} ({len(df)} runs)")
    for c in cols:
        if c in df:
            print(f"  {c:26s} {df[c].mean():.3f} ± {df[c].std(ddof=1):.3f}  [{df[c].min():.3f}, {df[c].max():.3f}]")

cv, sex = runs["extension (subject split, true labels)"].set_index("run"), runs["sex only (subject split)"].set_index("run")
print("\nCorrected resampled t-tests over the 25 subject-level folds (Nadeau & Bengio 2003)")
for label, values, ref in [
    ("accuracy: TransPD-Net - sex only", cv["accuracy"] - sex["accuracy"].reindex(cv.index), 0.0),
    ("AUC: TransPD-Net - sex only", cv["auc"] - sex["auc"].reindex(cv.index), 0.0),
    ("AUC vs 0.5", cv["auc"], 0.5),
    ("accuracy vs majority 124/231", cv["accuracy"], 124 / 231),
]:
    r = corrected_ttest(values, ref)
    print(f"  {label:32s} diff {r['mean']:+.3f}  t = {r['t']:.2f}  p = {r['p']:.3f}")
wins = (cv["accuracy"] > sex["accuracy"].reindex(cv.index)).sum()
drop = 100 * (runs["reproduction (slice split, true labels)"]["accuracy"].mean() - cv["accuracy"].mean())
print(f"  TransPD-Net better than sex only in {wins}/{len(cv)} folds; slice -> subject drop {drop:.1f} points")
