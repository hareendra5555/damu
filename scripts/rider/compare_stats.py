"""Paired statistics for the RIDER evaluation: Damu against the oncologist's own repeat outline.

Usage: python scripts/rider/compare_stats.py [real_results.json]
For each metric (DSC, HD95, MDA, COME, VR) the per-patient values of the two methods are compared with the
Wilcoxon signed-rank test (two-sided), and the p-values are Holm-corrected across the metrics. With three or more
methods in the file a Friedman test would come first; with two, the signed-rank test is the paired test to use.
"""
import json
import sys
from pathlib import Path

import numpy as np
from scipy import stats

METRICS = [("dice", "DSC"), ("hd95_mm", "HD95 (mm)"), ("mda_mm", "MDA (mm)"), ("centroid_error_mm", "COME (mm)"),
           ("volume_ratio", "VR")]


def holm(p: list[float]) -> list[float]:
    order = np.argsort(p)
    out, running = [0.0] * len(p), 0.0
    for rank, i in enumerate(order):
        running = max(running, (len(p) - rank) * p[i])
        out[i] = min(1.0, running)
    return out


def main() -> None:
    rows = json.loads(Path(sys.argv[1] if len(sys.argv) > 1 else "real_results.json").read_text())
    rows = [r for r in rows if r.get("damu") and r.get("doctor_vs_doctor")]
    table, pvals = [], []
    for key, label in METRICS:
        a = np.array([r["damu"][key] for r in rows], float)
        b = np.array([r["doctor_vs_doctor"][key] for r in rows], float)
        p = float(stats.wilcoxon(a, b).pvalue) if np.any(a != b) else 1.0
        table.append((label, a, b))
        pvals.append(p)
    adj = holm(pvals)
    print(f"n = {len(rows)} patients; Wilcoxon signed-rank, Holm-corrected over {len(METRICS)} metrics")
    print(f"{'metric':<11}{'Damu mean':>10}{'median':>8}{'MD-MD mean':>12}{'median':>8}{'p':>8}{'p (Holm)':>10}")
    for (label, a, b), p, q in zip(table, pvals, adj, strict=True):
        print(f"{label:<11}{a.mean():>10.3f}{np.median(a):>8.3f}{b.mean():>12.3f}{np.median(b):>8.3f}{p:>8.3f}{q:>10.3f}")


if __name__ == "__main__":
    main()
