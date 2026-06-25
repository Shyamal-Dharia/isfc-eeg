import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from mixed_effects_coherence_by_stimulus import CONTRASTS, DATASET


DURATIONS = [30, 60, 120, 180]
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
SEGMENTS = ["full"] + [
    f"middle_{duration}s"
    for duration in DURATIONS
]


def load_results(base_path, segment, band):
    return pd.read_csv(
        os.path.join(
            base_path,
            segment,
            "stimulus_mixed_effects",
            f"{band}_stimulus_mixed_effects_bfgs.csv",
        )
    )


def add_holm_correction(base_path, segment):
    results = {
        band: load_results(base_path, segment, band)
        for band in BANDS
    }

    for contrast_name in CONTRASTS:
        p_values = []
        locations = []

        for band, band_results in results.items():
            converged_indices = band_results.index[
                band_results["converged"]
            ]

            for row_index in converged_indices:
                p_values.append(
                    band_results.at[
                        row_index,
                        f"{contrast_name}_p",
                    ]
                )
                locations.append((band, row_index))

        adjusted = multipletests(p_values, method="holm")[1]

        for band_results in results.values():
            band_results[f"{contrast_name}_holm_p"] = np.nan

        for (band, row_index), adjusted_p in zip(locations, adjusted):
            results[band].at[
                row_index,
                f"{contrast_name}_holm_p",
            ] = adjusted_p

    for band, band_results in results.items():
        band_results.to_csv(
            os.path.join(
                base_path,
                segment,
                "stimulus_mixed_effects",
                f"{band}_stimulus_mixed_effects_bfgs.csv",
            ),
            index=False,
        )


def create_summary(base_path, corrected_column):
    full_results = {
        band: load_results(base_path, "full", band)
        for band in BANDS
    }
    summary_rows = []

    for duration in DURATIONS:
        segment = f"middle_{duration}s"

        for band in BANDS:
            full = full_results[band]
            duration_results = load_results(base_path, segment, band)
            merged = full.merge(
                duration_results,
                on=["channel_1", "channel_2"],
                suffixes=("_full", "_duration"),
            )
            joint = merged[
                merged["converged_full"]
                & merged["converged_duration"]
            ]

            for contrast_name in CONTRASTS:
                column = f"{contrast_name}_{corrected_column}"
                full_significant = joint[f"{column}_full"] < 0.05
                duration_significant = (
                    joint[f"{column}_duration"] < 0.05
                )
                overlap = (full_significant & duration_significant).sum()
                union = (full_significant | duration_significant).sum()
                significant = duration_results[column] < 0.05
                estimates = duration_results.loc[
                    duration_results["converged"],
                    f"{contrast_name}_estimate",
                ]

                summary_rows.append({
                    "duration_seconds": duration,
                    "band": band,
                    "contrast": contrast_name,
                    "correction": corrected_column,
                    "converged_edges": (
                        duration_results["converged"].sum()
                    ),
                    "significant_edges": significant.sum(),
                    "positive_significant_edges": (
                        significant
                        & (
                            duration_results[
                                f"{contrast_name}_estimate"
                            ] > 0
                        )
                    ).sum(),
                    "negative_significant_edges": (
                        significant
                        & (
                            duration_results[
                                f"{contrast_name}_estimate"
                            ] < 0
                        )
                    ).sum(),
                    "median_estimate": estimates.median(),
                    "joint_converged_edges": len(joint),
                    "estimate_correlation_with_full": joint[
                        f"{contrast_name}_estimate_full"
                    ].corr(
                        joint[f"{contrast_name}_estimate_duration"]
                    ),
                    "significant_overlap_with_full": overlap,
                    "significant_jaccard_with_full": (
                        overlap / union if union else float("nan")
                    ),
                })

    return pd.DataFrame(summary_rows)


def main():
    base_path = os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
    )
    for segment in SEGMENTS:
        add_holm_correction(base_path, segment)

    output_path = os.path.join(base_path, "duration_comparison")
    os.makedirs(output_path, exist_ok=True)

    fdr_summary = create_summary(base_path, "q")
    fdr_summary.to_csv(
        os.path.join(
            output_path,
            "stimulus_mixed_effects_fdr_summary.csv",
        ),
        index=False,
    )

    holm_summary = create_summary(base_path, "holm_p")
    holm_summary.to_csv(
        os.path.join(
            output_path,
            "stimulus_mixed_effects_holm_summary.csv",
        ),
        index=False,
    )
    holm_summary.to_csv(
        os.path.join(
            output_path,
            "stimulus_mixed_effects_summary.csv",
        ),
        index=False,
    )

    structure_rows = []
    for duration in DURATIONS:
        structure = pd.read_csv(
            os.path.join(
                base_path,
                f"middle_{duration}s",
                "structure_analysis",
                "structure_metrics.csv",
            )
        )
        structure["duration_seconds"] = duration
        structure_rows.append(structure)

    pd.concat(structure_rows, ignore_index=True).to_csv(
        os.path.join(output_path, "structure_summary.csv"),
        index=False,
    )

    print(f"Saved FDR and Holm comparisons to {output_path}")


if __name__ == "__main__":
    main()
