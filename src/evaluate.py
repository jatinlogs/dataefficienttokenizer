"""Aggregate cross-validation metrics and run paired statistical tests."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from scipy import stats

METRICS = ("acc", "macro_f1", "macro_auroc", "min_class_recall", "ece")


def _normalize_stem(row: pd.Series) -> str:
    return str(row["stem"]) if str(row["model"]).lower() == "vit_tiny" else "na"


def compute_summary_stats(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate mean, std, and count across folds by (dataset, budget, model, stem)."""
    work = df.copy()
    work["stem"] = work.apply(_normalize_stem, axis=1)
    work["budget"] = work["budget"].astype(float)
    present_metrics = [m for m in METRICS if m in work.columns]

    rows: List[Dict] = []
    group_cols = ["dataset", "budget", "model", "stem"]
    for keys, grp in work.groupby(group_cols, sort=True):
        dataset, budget, model, stem = keys
        rec: Dict = {
            "dataset": dataset,
            "budget": budget,
            "model": model,
            "stem": stem,
            "n_folds": int(len(grp)),
        }
        for m in present_metrics:
            vals = pd.to_numeric(grp[m], errors="coerce").dropna().to_numpy(dtype=np.float64)
            rec[f"{m}_mean"] = float(np.mean(vals)) if len(vals) > 0 else float("nan")
            rec[f"{m}_std"] = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
        rows.append(rec)
    return pd.DataFrame(rows)


def _paired_stat_row(
    diffs: np.ndarray,
) -> Dict[str, float]:
    n = int(len(diffs))
    if n == 0:
        return {
            "n": 0,
            "mean_diff": float("nan"),
            "std_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "t_stat": float("nan"),
            "t_pvalue": float("nan"),
            "wilcoxon_p": float("nan"),
        }

    mean_d = float(np.mean(diffs))
    if n == 1:
        return {
            "n": 1,
            "mean_diff": mean_d,
            "std_diff": float("nan"),
            "ci95_low": float("nan"),
            "ci95_high": float("nan"),
            "t_stat": float("nan"),
            "t_pvalue": float("nan"),
            "wilcoxon_p": float("nan"),
        }

    std_d = float(np.std(diffs, ddof=1))
    if np.allclose(diffs, 0.0):
        return {
            "n": n,
            "mean_diff": 0.0,
            "std_diff": 0.0,
            "ci95_low": 0.0,
            "ci95_high": 0.0,
            "t_stat": 0.0,
            "t_pvalue": 1.0,
            "wilcoxon_p": 1.0,
        }

    se = std_d / np.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    ci_lo = mean_d - t_crit * se
    ci_hi = mean_d + t_crit * se

    if se == 0.0:
        t_stat = float("inf") if mean_d > 0 else float("-inf")
        t_p = 0.0
    else:
        t_stat = mean_d / se
        t_p = float(2.0 * stats.t.sf(abs(t_stat), df=n - 1))

    nonzero = diffs[diffs != 0.0]
    if len(nonzero) == 0:
        wilcoxon_p = 1.0
    else:
        try:
            wilcoxon_p = float(stats.wilcoxon(nonzero, zero_method="wilcox").pvalue)
        except ValueError:
            wilcoxon_p = float("nan")

    return {
        "n": n,
        "mean_diff": mean_d,
        "std_diff": std_d,
        "ci95_low": ci_lo,
        "ci95_high": ci_hi,
        "t_stat": float(t_stat),
        "t_pvalue": t_p,
        "wilcoxon_p": wilcoxon_p,
    }


def compute_paired_tests(df: pd.DataFrame) -> pd.DataFrame:
    """Compute paired differences: vit_tiny(repwave) minus each baseline matched on fold."""
    work = df.copy()
    work["stem"] = work.apply(_normalize_stem, axis=1)
    work["budget"] = work["budget"].astype(float)
    work["fold"] = work["fold"].astype(int)
    present_metrics = [m for m in METRICS if m in work.columns]

    rows: List[Dict] = []
    for (dataset, budget), sub in work.groupby(["dataset", "budget"], sort=True):
        ref = sub[(sub["model"] == "vit_tiny") & (sub["stem"] == "repwave")]
        if ref.empty:
            continue
        ref_dedup = ref.sort_values("fold").drop_duplicates(subset=["fold"], keep="last")

        for (model, stem), cand in sub.groupby(["model", "stem"], sort=True):
            if model == "vit_tiny" and stem == "repwave":
                continue
            cand_dedup = cand.sort_values("fold").drop_duplicates(subset=["fold"], keep="last")
            merged = ref_dedup.merge(cand_dedup, on="fold", suffixes=("_ref", "_base"))
            if merged.empty:
                continue

            for m in present_metrics:
                vals_ref = pd.to_numeric(merged[f"{m}_ref"], errors="coerce")
                vals_base = pd.to_numeric(merged[f"{m}_base"], errors="coerce")
                valid = vals_ref.notna() & vals_base.notna()
                diffs = (vals_ref[valid] - vals_base[valid]).to_numpy(dtype=np.float64)
                stat_rec = _paired_stat_row(diffs)
                rows.append(
                    {
                        "dataset": dataset,
                        "budget": budget,
                        "reference": "vit_tiny(repwave)",
                        "baseline": f"{model}({stem})" if model == "vit_tiny" else model,
                        "metric": m,
                        **stat_rec,
                    }
                )
    return pd.DataFrame(rows)


def evaluate_runs(runs_csv: str | Path, out_dir: str | Path) -> tuple[Path, Path]:
    """Load runs_csv and write summary_stats.csv and paired_tests.csv to out_dir."""
    src = Path(runs_csv)
    if not src.is_file():
        raise FileNotFoundError(f"runs.csv not found: {src}")

    df = pd.read_csv(src)
    required = {"dataset", "budget", "model", "stem", "fold"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"runs.csv is missing required columns: {sorted(missing)}")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary_path = out_path / "summary_stats.csv"
    paired_path = out_path / "paired_tests.csv"

    summary_df = compute_summary_stats(df)
    paired_df = compute_paired_tests(df)
    summary_df.to_csv(summary_path, index=False)
    paired_df.to_csv(paired_path, index=False)
    return summary_path, paired_path


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Aggregate CV runs and compute paired tests.")
    parser.add_argument("--runs_csv", default="results/runs.csv")
    parser.add_argument("--out_dir", default="results")
    return parser.parse_args()


def main() -> None:
    args = _parse_args()
    summary_path, paired_path = evaluate_runs(args.runs_csv, args.out_dir)
    print(f"Saved {summary_path} and {paired_path}")


if __name__ == "__main__":
    main()
