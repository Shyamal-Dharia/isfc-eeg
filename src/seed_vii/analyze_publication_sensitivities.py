import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from analyze_all_video_mixed_effects import (
    ALL_EMOTIONS,
    PRIMARY_FORMULA,
    PRIMARY_REDUCED_FORMULA,
    RANKING_FILE,
    fit_family,
    long_outcome_table,
    observation_table,
    plot_adjusted_scalar_means,
    plot_model_sensitivity,
    plot_posthoc,
    plot_region_omnibus,
    prepare_all_stimuli,
    prepare_neutral_stimuli,
)
from analyze_top3_emotion_differences import (
    load_subject_stimulus_matrices,
    regional_values,
    scalar_values,
)
from psd_config import DATASET, load_channel_order


ROOT = Path(__file__).resolve().parents[2]


def parse_args():
    parser = argparse.ArgumentParser(
        description="Run matched-observation and neutral-inclusive models."
    )
    parser.add_argument("--preprocessed-dataset", default="SEED_VII_v2")
    parser.add_argument("--ranking-file", type=Path, default=RANKING_FILE)
    parser.add_argument("--output-path", type=Path, required=True)
    return parser.parse_args()


def outcome_array(long_table, subjects, stimulus_ids, outcome_columns):
    observation_index = pd.MultiIndex.from_product(
        [subjects, stimulus_ids], names=["subject_id", "stimulus_id"]
    )
    outcomes = long_table[outcome_columns].drop_duplicates().to_dict("records")
    values = []
    for outcome in outcomes:
        rows = long_table
        for column, value in outcome.items():
            rows = rows[rows[column] == value]
        series = rows.set_index(["subject_id", "stimulus_id"])["value"]
        values.append(series.reindex(observation_index).to_numpy())
    shape = (len(subjects), len(stimulus_ids), len(outcomes))
    return np.stack(values, axis=-1).reshape(shape), outcomes


def save_family(path, prefix, omnibus, means, posthoc):
    omnibus.to_csv(path / f"{prefix}_omnibus.csv", index=False)
    means.to_csv(path / f"{prefix}_adjusted_means.csv", index=False)
    posthoc.to_csv(path / f"{prefix}_posthoc.csv", index=False)


def main():
    args = parse_args()
    full_path = args.output_path / "full"
    equal_path = args.output_path / "center_52s"
    matched_path = args.output_path / "sensitivities/matched_observations_full"
    neutral_path = args.output_path / "sensitivities/neutral_inclusive"
    figure_path = args.output_path / "figures"
    for path in (matched_path, neutral_path, figure_path):
        path.mkdir(parents=True, exist_ok=True)

    stimuli = prepare_all_stimuli(args.ranking_file)
    stimulus_ids = stimuli["stimulus_id"].to_numpy()
    stimulus_metadata = pd.read_csv(full_path / "stimulus_metadata.csv")
    scalar_long = pd.read_csv(full_path / "subject_stimulus_scalar.csv")
    region_long = pd.read_csv(full_path / "subject_stimulus_regions.csv")
    subjects = np.sort(scalar_long["subject_id"].unique())
    channels = np.asarray(load_channel_order(ROOT, DATASET), dtype=str)
    scalar, scalar_metadata = outcome_array(
        scalar_long, subjects, stimulus_ids, ["band", "metric"]
    )
    regions, region_metadata = outcome_array(
        region_long,
        subjects,
        stimulus_ids,
        ["band", "region_1", "region_2"],
    )
    base_table = observation_table(subjects, stimuli, stimulus_metadata)

    equal_exclusions = pd.read_csv(
        equal_path / "excluded_subject_stimuli.csv"
    )
    retained = np.ones((len(subjects), len(stimulus_ids)), dtype=bool)
    subject_index = {subject: index for index, subject in enumerate(subjects)}
    stimulus_index = {
        stimulus: index for index, stimulus in enumerate(stimulus_ids)
    }
    for row in equal_exclusions.itertuples(index=False):
        retained[
            subject_index[row.subject_id], stimulus_index[row.stimulus_id]
        ] = False
    matched_scalar = np.where(retained[..., None], scalar, np.nan)
    matched_regions = np.where(retained[..., None], regions, np.nan)
    assert np.isfinite(matched_scalar[..., 0]).sum() == 1415

    matched_scalar_results = fit_family(
        base_table,
        matched_scalar,
        scalar_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "matched-observation full-video scalar",
    )
    matched_region_results = fit_family(
        base_table,
        matched_regions,
        region_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "matched-observation full-video region",
    )
    save_family(matched_path, "scalar", *matched_scalar_results)
    save_family(matched_path, "region", *matched_region_results)
    equal_exclusions.to_csv(
        matched_path / "excluded_to_match_center_52s.csv", index=False
    )

    neutral_stimuli = prepare_neutral_stimuli(args.ranking_file)
    neutral_matrices, neutral_metadata, neutral_exclusions = (
        load_subject_stimulus_matrices(
            ROOT / "derivatives/preprocessed" / args.preprocessed_dataset,
            neutral_stimuli,
            subjects,
        )
    )
    neutral_z = np.moveaxis(
        np.arctanh(np.clip(neutral_matrices, -0.999999, 0.999999)), 1, 0
    )
    neutral_scalar, _ = scalar_values(neutral_z)
    neutral_regions, _ = regional_values(neutral_z, channels)
    all_stimuli = pd.concat([stimuli, neutral_stimuli], ignore_index=True)
    all_stimuli["emotion"] = all_stimuli["emotion"].astype(str)
    all_metadata = pd.concat(
        [stimulus_metadata, neutral_metadata], ignore_index=True
    )
    all_base = observation_table(subjects, all_stimuli, all_metadata)
    all_scalar = np.concatenate([scalar, neutral_scalar], axis=1)
    all_regions = np.concatenate([regions, neutral_regions], axis=1)

    neutral_scalar_results = fit_family(
        all_base,
        all_scalar,
        scalar_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "neutral-inclusive scalar",
        ALL_EMOTIONS,
    )
    neutral_region_results = fit_family(
        all_base,
        all_regions,
        region_metadata,
        PRIMARY_FORMULA,
        PRIMARY_REDUCED_FORMULA,
        "neutral-inclusive region",
        ALL_EMOTIONS,
    )
    save_family(neutral_path, "scalar", *neutral_scalar_results)
    save_family(neutral_path, "region", *neutral_region_results)
    all_stimuli.to_csv(neutral_path / "all_80_stimuli.csv", index=False)
    all_metadata.to_csv(neutral_path / "stimulus_metadata.csv", index=False)
    original_exclusions = pd.read_csv(
        full_path / "excluded_subject_stimuli.csv"
    )
    pd.concat([original_exclusions, neutral_exclusions], ignore_index=True).to_csv(
        neutral_path / "excluded_subject_stimuli.csv", index=False
    )
    long_outcome_table(all_base, all_scalar, scalar_metadata).to_csv(
        neutral_path / "subject_stimulus_scalar.csv", index=False
    )
    long_outcome_table(all_base, all_regions, region_metadata).to_csv(
        neutral_path / "subject_stimulus_regions.csv", index=False
    )

    neutral_scalar_omnibus, neutral_scalar_means, neutral_scalar_posthoc = (
        neutral_scalar_results
    )
    neutral_region_omnibus, _, neutral_region_posthoc = neutral_region_results
    plot_adjusted_scalar_means(
        figure_path,
        neutral_scalar_means,
        emotions=ALL_EMOTIONS,
        filename="neutral_inclusive_adjusted_scalar_means.png",
        title="All 80 videos: neutral-inclusive adjusted estimates",
    )
    plot_region_omnibus(
        figure_path,
        neutral_region_omnibus,
        filename="neutral_inclusive_region_omnibus.png",
        title="All 80 videos: neutral-inclusive regional emotion tests",
    )
    plot_posthoc(
        figure_path,
        neutral_scalar_posthoc,
        "neutral_inclusive_scalar",
        ["band", "metric"],
    )
    plot_posthoc(
        figure_path,
        neutral_region_posthoc,
        "neutral_inclusive_region",
        ["band", "region_1", "region_2"],
    )
    plot_model_sensitivity(
        figure_path,
        [
            ("full clips", pd.read_csv(full_path / "scalar_omnibus.csv")),
            ("full clips, matched observations", matched_scalar_results[0]),
            (
                "+ intensity",
                pd.read_csv(
                    args.output_path
                    / "sensitivities/intensity_adjusted_scalar_omnibus.csv"
                ),
            ),
            (
                "centered 52 s",
                pd.read_csv(equal_path / "scalar_omnibus.csv"),
            ),
        ],
    )
    print(f"Saved publication sensitivities to {args.output_path}")


if __name__ == "__main__":
    main()
