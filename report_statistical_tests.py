"""Reproduce ATTR distributional summaries and paired significance tests.

This script compares the full D3-REC model (F1 in the paper) with the
DDG+SDPR component ablation (C2). It reports per-entry absolute-count-error
quartiles, per-pair count-gap-error quartiles, and two-sided paired Wilcoxon
signed-rank tests.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--full_dir",
        type=Path,
        default=Path(
            "exp/cvpr/full_model_ddg_adm_sdpr_from_sdpr_tuned/"
            "attr_eval_results"
        ),
        help="Directory containing full-model ATTR entry and pair CSV files.",
    )
    parser.add_argument(
        "--ablation_dir",
        type=Path,
        default=Path("exp/cvpr/sdpr_only_fixed/attr_eval_results"),
        help="Directory containing C2-ablation ATTR entry and pair CSV files.",
    )
    return parser.parse_args()


def load_and_align(full_dir: Path, ablation_dir: Path, filename: str, keys):
    full = pd.read_csv(full_dir / filename)
    ablation = pd.read_csv(ablation_dir / filename)
    merged = full.merge(
        ablation,
        on=list(keys),
        suffixes=("_full", "_ablation"),
        validate="one_to_one",
    )
    if len(merged) != len(full) or len(merged) != len(ablation):
        raise ValueError(f"Sample mismatch while aligning {filename}")
    return merged


def summarize(values):
    q1, median, q3, p90 = np.percentile(values, [25, 50, 75, 90])
    return q1, median, q3, p90


def main():
    args = parse_args()
    entries = load_and_align(
        args.full_dir,
        args.ablation_dir,
        "eval_results_entries.csv",
        ("image_id", "caption"),
    )
    pairs = load_and_align(
        args.full_dir,
        args.ablation_dir,
        "eval_results_pairs.csv",
        ("image_id", "caption_a", "caption_b"),
    )

    entry_q = summarize(entries["ae_full"].to_numpy())
    pair_q = summarize(pairs["cd_err_full"].to_numpy())
    entry_test = wilcoxon(
        entries["ae_full"],
        entries["ae_ablation"],
        alternative="two-sided",
        zero_method="wilcox",
    )
    pair_test = wilcoxon(
        pairs["cd_err_full"],
        pairs["cd_err_ablation"],
        alternative="two-sided",
        zero_method="wilcox",
    )

    print(
        "Full-model entry AE: "
        f"Q1={entry_q[0]:.2f}, median={entry_q[1]:.2f}, "
        f"Q3={entry_q[2]:.2f}, P90={entry_q[3]:.2f}"
    )
    print(
        "Full-model pair gap error: "
        f"Q1={pair_q[0]:.2f}, median={pair_q[1]:.2f}, "
        f"Q3={pair_q[2]:.2f}, P90={pair_q[3]:.2f}"
    )
    print(
        "F1 vs C2 entry AE Wilcoxon: "
        f"W={entry_test.statistic:.1f}, p={entry_test.pvalue:.6g}"
    )
    print(
        "F1 vs C2 pair gap-error Wilcoxon: "
        f"W={pair_test.statistic:.1f}, p={pair_test.pvalue:.6g}"
    )


if __name__ == "__main__":
    main()
