"""Check that notebook outputs kept in git contain no participant-level PPMI data.

Applies the same nbstripout filter git uses, then scans what is left. Prints only the
cell number and the rule that fired, never the matched text. Exit code 1 on any finding;
kept images are listed for a manual look.

    python scripts/check_notebook_outputs.py notebooks/*.ipynb
"""

import json
import re
import subprocess
import sys

RULES = {
    "stderr": lambda o: o.get("name") == "stderr",
    "error traceback": lambda o: o.get("output_type") == "error",
}
PATTERNS = {
    "BIDS subject name (sub-...)": r"sub-[A-Za-z0-9]+",
    "PPMI image ID (I + 5+ digits)": r"\bI\d{5,}\b",
    "subject/image ID column": r"(?i)<th>\s*(subject|image[ _]?id|patno)\s*</th>|\b(image[ _]id|patno|subject_id)\b",
    "data path": r"Dataset/|/PPMI/|\.nii(\.gz)?\b|\.dcm\b",
    "date": r"\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{4}-\d{2}-\d{2}\b",
}


def text_of(output: dict) -> str:
    parts = [output.get("text", "")]
    for key, val in output.get("data", {}).items():
        if key.startswith("text/"):
            parts.append(val if isinstance(val, str) else "".join(val))
    return "".join(p if isinstance(p, str) else "".join(p) for p in parts)


def check(path: str) -> int:
    stripped = subprocess.run([sys.executable, "-m", "nbstripout", "-t", path],
                              capture_output=True, text=True, check=True).stdout
    nb = json.loads(stripped)
    findings = 0
    for i, cell in enumerate(nb["cells"]):
        for out in cell.get("outputs", []):
            hits = [name for name, rule in RULES.items() if rule(out)]
            text = text_of(out)
            hits += [name for name, pat in PATTERNS.items() if re.search(pat, text)]
            for name in hits:
                print(f"{path}: cell {i}: {name}")
                findings += 1
            if any(k.startswith("image/") for k in out.get("data", {})):
                print(f"{path}: cell {i}: image kept, check by eye (plots of aggregate results are fine, scans are not)")
    kept = sum(bool(c.get("outputs")) for c in nb["cells"])
    print(f"{path}: {kept} cells keep outputs, {findings} findings")
    return findings


if __name__ == "__main__":
    total = sum(check(p) for p in sys.argv[1:])
    sys.exit(1 if total else 0)
