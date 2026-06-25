import argparse
import glob
import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from extract_coherence import SEGMENTS
from mixed_effects_coherence_by_stimulus import CONTRASTS, DATASET


def parse_args():
    parser = argparse.ArgumentParser(
        description="Merge successful BFGS retries into stimulus models."
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        required=True,
    )
    parser.add_argument(
        "--band",
        choices=["delta", "theta", "alpha", "beta", "gamma"],
        required=True,
    )
    return parser.parse_args()


def main():
    args = parse_args()

    result_path = os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
        args.segment,
        "stimulus_mixed_effects",
    )
    original_file = os.path.join(
        result_path,
        f"{args.band}_stimulus_mixed_effects.csv",
    )
    retry_files = sorted(
        glob.glob(
            os.path.join(
                result_path,
                "bfgs_retries",
                f"{args.band}_chunk-*.csv",
            )
        )
    )

    original = pd.read_csv(original_file)
    retries = pd.concat(
        [pd.read_csv(file) for file in retry_files],
        ignore_index=True,
    )
    successful_retries = retries[retries["converged"]].copy()

    result_columns = [
        column
        for column in successful_retries.columns
        if column not in ["optimizer"]
    ]
    successful_retries = successful_retries[result_columns]

    merged = original.set_index(["channel_1", "channel_2"])
    successful_retries = successful_retries.set_index(
        ["channel_1", "channel_2"]
    )
    merged.update(successful_retries)
    merged = merged.reset_index()

    for contrast_name in CONTRASTS:
        q_column = f"{contrast_name}_q"
        merged[q_column] = np.nan
        converged = merged["converged"]
        merged.loc[converged, q_column] = multipletests(
            merged.loc[converged, f"{contrast_name}_p"],
            method="fdr_bh",
        )[1]

    output_file = os.path.join(
        result_path,
        f"{args.band}_stimulus_mixed_effects_bfgs.csv",
    )
    merged.to_csv(output_file, index=False)

    print(f"Original converged: {original['converged'].sum()}")
    print(f"BFGS retries converged: {len(successful_retries)}")
    print(f"Merged converged: {merged['converged'].sum()}/{len(merged)}")
    print(f"Saved: {output_file}")


if __name__ == "__main__":
    main()
