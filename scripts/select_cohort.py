"""Select one 3D T2-FLAIR series per subject from an IDA (PPMI) search export.

Rules
1. Keep series that are 3D, T2-weighted, 1.0 mm slices, 3 T, with "FLAIR" in the
   description; drop reformats (MPR).
2. Per subject, drop "_ND" (not distortion-corrected) series when a corrected one exists.
3. If several remain, prefer Baseline over Screening, then the highest Image ID
   (same-day rescans have consecutive IDs).
4. Keep all controls and randomly sample PD subjects (fixed seed) at the
   benchmark's PD:HC ratio of 267:231.

Usage:
    python scripts/select_cohort.py Dataset/PPMI/idaSearch_12_09_2026.csv Dataset/PPMI
"""

from __future__ import annotations

import argparse
import csv
import random
import statistics
from collections import Counter, defaultdict
from pathlib import Path

PAPER_PD, PAPER_HC = 267, 231
VISIT_RANK = {"Baseline": 0, "Screening": 1}


def parse_protocol(text: str) -> dict[str, str]:
    """Turn 'Acquisition Plane=SAGITTAL;Slice Thickness=1.0;...' into a dict."""
    return dict(item.split("=", 1) for item in text.split(";") if "=" in item)


def is_eligible(row: dict[str, str]) -> bool:
    """Rule 1: 3D T2 FLAIR, 1.0 mm, 3 T, not a reformat."""
    p = parse_protocol(row["Imaging Protocol"])
    desc = row["Description"].upper()
    return (
        p.get("Acquisition Type") == "3D"
        and p.get("Weighting") == "T2"
        and float(p.get("Slice Thickness", "nan")) == 1.0
        and float(p.get("Field Strength", "nan")) == 3.0
        and "FLAIR" in desc
        and "MPR" not in desc
    )


def pick_series(series: list[dict[str, str]]) -> dict[str, str]:
    """Rules 2-3: one series per subject."""
    corrected = [s for s in series if not s["Description"].upper().endswith("_ND")]
    pool = corrected or series
    return min(pool, key=lambda s: (VISIT_RANK.get(s["Visit"], 9), -int(s["Image ID"])))


def one_per_subject(rows: list[dict[str, str]]) -> dict[str, dict[str, str]]:
    """Rules 1-3: map each subject to its single chosen series."""
    by_subject: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if is_eligible(row):
            by_subject[row["Subject ID"]].append(row)
    return {sid: pick_series(series) for sid, series in by_subject.items()}


def select_cohort(rows: list[dict[str, str]], seed: int = 42) -> list[dict[str, str]]:
    """Apply all rules and return one row per selected subject."""
    chosen = one_per_subject(rows)
    controls = sorted(s for s, r in chosen.items() if r["Research Group"] == "Control")
    pd_all = sorted(s for s, r in chosen.items() if r["Research Group"] == "PD")
    n_pd = min(len(pd_all), round(len(controls) * PAPER_PD / PAPER_HC))
    pd_sampled = random.Random(seed).sample(pd_all, n_pd)
    return [chosen[s] for s in sorted(controls + pd_sampled, key=int)]


def describe(name: str, cohort: list[dict[str, str]]) -> None:
    """Print group sizes, sex split and age per group."""
    print(f"{name}: {len(cohort)} subjects")
    for group in ("PD", "Control"):
        g = [r for r in cohort if r["Research Group"] == group]
        if not g:
            continue
        sex = Counter(r["Sex"] for r in g)
        ages = [float(r["Age"]) for r in g]
        print(
            f"  {group:7s} n={len(g):3d}  M/F={sex['M']}/{sex['F']} ({100 * sex['M'] / len(g):.0f}% M)"
            f"  age {statistics.mean(ages):.1f} ± {statistics.stdev(ages):.1f}"
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("ida_csv", type=Path)
    parser.add_argument("out_dir", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rows = list(csv.DictReader(args.ida_csv.open(newline="")))
    cohort = select_cohort(rows, args.seed)

    describe("Eligible (one series each)", list(one_per_subject(rows).values()))
    describe("Selected cohort", cohort)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["Subject ID", "Research Group", "Sex", "Age", "Visit", "Study Date", "Description", "Image ID"]
    with (args.out_dir / "cohort.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields + ["label"])
        writer.writeheader()
        for r in cohort:
            writer.writerow({k: r[k] for k in fields} | {"label": int(r["Research Group"] == "PD")})
    (args.out_dir / "image_ids.txt").write_text(",".join(r["Image ID"] for r in cohort) + "\n")
    print(f"Wrote {args.out_dir / 'cohort.csv'} and {args.out_dir / 'image_ids.txt'}")


if __name__ == "__main__":
    main()
