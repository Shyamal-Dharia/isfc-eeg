import argparse
import os

import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests

from psd_config import ANALYSIS_SEGMENT, DATASET, SEGMENTS


CONTRASTS = {
    "happy_vs_neutral": ("happy", "neutral"),
    "sad_vs_neutral": ("sad", "neutral"),
    "happy_vs_sad": ("happy", "sad"),
}
N_PERMUTATIONS = 10000
RANDOM_SEED = 42
CORRELATION_LIMIT = 0.999999


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Test group inter-subject log-relative PSD ISC and "
            "Wasserstein emotion contrasts by permuting emotion labels "
            "across stimuli."
        )
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
    )
    parser.add_argument(
        "--permutations",
        type=int,
        default=N_PERMUTATIONS,
    )
    parser.add_argument(
        "--session-id",
        type=int,
        default=None,
        help="Use session-specific templates from session_XX.",
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc",
    )
    return parser.parse_args()


def fisher_z(values):
    values = np.asarray(values, dtype=np.float64)
    clipped = np.clip(values, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    return np.arctanh(clipped)


def load_stimulus_features(input_path):
    with np.load(
        os.path.join(input_path, "templates", "stimulus_templates.npz"),
        allow_pickle=True,
    ) as data:
        matrices = data["log_relative_psd_isc"]
        wasserstein_matrices = data["log_relative_psd_wasserstein"]
        bands = data["bands"].astype(str)
        channels = data["channels"].astype(str)
        stimulus_metadata = pd.DataFrame({
            "trial": data["trials"],
            "emotion": data["emotions"].astype(str),
        })

    metadata_path = os.path.join(
        input_path,
        "templates",
        "stimulus_templates_metadata.csv",
    )
    if os.path.exists(metadata_path):
        metadata = pd.read_csv(metadata_path)
        if "sessions_averaged" in metadata.columns:
            stimulus_metadata = stimulus_metadata.merge(
                metadata[["trial", "sessions_averaged"]],
                on="trial",
                how="left",
            )

    upper_triangle = np.triu_indices(len(channels))
    stimulus_values = matrices[
        :,
        :,
        upper_triangle[0],
        upper_triangle[1],
    ]
    stimulus_wasserstein_values = wasserstein_matrices[
        :,
        :,
        upper_triangle[0],
        upper_triangle[1],
    ]

    return (
        stimulus_values,
        stimulus_wasserstein_values,
        stimulus_metadata,
        bands,
        channels,
        upper_triangle,
    )


def calculate_contrast(values, labels, positive, negative):
    return (
        values[labels == positive].mean(axis=0)
        - values[labels == negative].mean(axis=0)
    )


def calculate_r_scale_difference(values_z, labels, positive, negative):
    positive_mean = values_z[labels == positive].mean(axis=0)
    negative_mean = values_z[labels == negative].mean(axis=0)
    return np.tanh(positive_mean) - np.tanh(negative_mean)


def main():
    args = parse_args()

    project_path = os.getcwd()
    input_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        args.analysis_name,
        args.segment,
    )
    if args.session_id is not None:
        input_path = os.path.join(input_path, f"session_{args.session_id:02d}")
    output_path = os.path.join(input_path, "permutation_tests")
    os.makedirs(output_path, exist_ok=True)

    (
        stimulus_values,
        stimulus_wasserstein_values,
        stimulus_metadata,
        bands,
        channels,
        upper_triangle,
    ) = load_stimulus_features(input_path)
    stimulus_z_values = fisher_z(stimulus_values)

    labels = stimulus_metadata["emotion"].to_numpy()
    random = np.random.default_rng(RANDOM_SEED)

    observed = {
        name: calculate_contrast(
            stimulus_z_values,
            labels,
            positive,
            negative,
        )
        for name, (positive, negative) in CONTRASTS.items()
    }
    observed_r_scale = {
        name: calculate_r_scale_difference(
            stimulus_z_values,
            labels,
            positive,
            negative,
        )
        for name, (positive, negative) in CONTRASTS.items()
    }
    observed_wasserstein = {
        name: calculate_contrast(
            stimulus_wasserstein_values,
            labels,
            positive,
            negative,
        )
        for name, (positive, negative) in CONTRASTS.items()
    }
    exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed.items()
    }
    max_exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed.items()
    }
    wasserstein_exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed_wasserstein.items()
    }
    wasserstein_max_exceedances = {
        name: np.zeros_like(values, dtype=np.int32)
        for name, values in observed_wasserstein.items()
    }

    for permutation_index in range(args.permutations):
        permuted_labels = random.permutation(labels)

        for name, (positive, negative) in CONTRASTS.items():
            permuted = calculate_contrast(
                stimulus_z_values,
                permuted_labels,
                positive,
                negative,
            )
            absolute_permuted = np.abs(permuted)
            exceedances[name] += (
                absolute_permuted >= np.abs(observed[name])
            )
            max_exceedances[name] += (
                absolute_permuted.max() >= np.abs(observed[name])
            )
            permuted_wasserstein = calculate_contrast(
                stimulus_wasserstein_values,
                permuted_labels,
                positive,
                negative,
            )
            absolute_permuted_wasserstein = np.abs(permuted_wasserstein)
            wasserstein_exceedances[name] += (
                absolute_permuted_wasserstein
                >= np.abs(observed_wasserstein[name])
            )
            wasserstein_max_exceedances[name] += (
                absolute_permuted_wasserstein.max()
                >= np.abs(observed_wasserstein[name])
            )

        if (permutation_index + 1) % 1000 == 0:
            print(
                f"Completed {permutation_index + 1}/"
                f"{args.permutations} permutations"
            )

    rows = []

    for contrast_name in CONTRASTS:
        positive, negative = CONTRASTS[contrast_name]
        sessions_averaged = (
            stimulus_metadata.get(
                "sessions_averaged",
                pd.Series([np.nan] * len(stimulus_metadata)),
            )
            .dropna()
            .unique()
        )

        p_values = (
            exceedances[contrast_name] + 1
        ) / (
            args.permutations + 1
        )
        familywise_p = (
            max_exceedances[contrast_name] + 1
        ) / (
            args.permutations + 1
        )
        q_values = multipletests(
            p_values.reshape(-1),
            method="fdr_bh",
        )[1].reshape(p_values.shape)
        wasserstein_p_values = (
            wasserstein_exceedances[contrast_name] + 1
        ) / (
            args.permutations + 1
        )
        wasserstein_familywise_p = (
            wasserstein_max_exceedances[contrast_name] + 1
        ) / (
            args.permutations + 1
        )
        wasserstein_q_values = multipletests(
            wasserstein_p_values.reshape(-1),
            method="fdr_bh",
        )[1].reshape(wasserstein_p_values.shape)

        for band_index, band in enumerate(bands):
            for edge_index, (channel_1, channel_2) in enumerate(
                zip(*upper_triangle)
            ):
                rows.append({
                    "contrast": contrast_name,
                    "band": band,
                    "channel_1": channels[channel_1],
                    "channel_2": channels[channel_2],
                    "connection_type": (
                        "same_channel_psd_isc"
                        if channel_1 == channel_2
                        else "cross_channel_psd_isfc"
                    ),
                    "mean_log_relative_psd_isc_difference": (
                        observed_r_scale[contrast_name][
                            band_index,
                            edge_index,
                        ]
                    ),
                    "mean_log_relative_psd_isc_z_difference": (
                        observed[contrast_name][band_index, edge_index]
                    ),
                    "mean_log_relative_psd_wasserstein_difference": (
                        observed_wasserstein[contrast_name][
                            band_index,
                            edge_index,
                        ]
                    ),
                    "permutation_p": (
                        p_values[band_index, edge_index]
                    ),
                    "fdr_q": q_values[band_index, edge_index],
                    "max_statistic_fwer_p": (
                        familywise_p[band_index, edge_index]
                    ),
                    "wasserstein_permutation_p": (
                        wasserstein_p_values[band_index, edge_index]
                    ),
                    "wasserstein_fdr_q": (
                        wasserstein_q_values[band_index, edge_index]
                    ),
                    "wasserstein_max_statistic_fwer_p": (
                        wasserstein_familywise_p[band_index, edge_index]
                    ),
                    "n_stimuli_positive": int((labels == positive).sum()),
                    "n_stimuli_negative": int((labels == negative).sum()),
                    "sessions_averaged_per_stimulus": (
                        int(sessions_averaged[0])
                        if len(sessions_averaged) == 1
                        else np.nan
                    ),
                    "n_permutations": args.permutations,
                    "test_statistic": "fisher_z_mean_difference",
                    "wasserstein_test_statistic": (
                        "arithmetic_mean_difference"
                    ),
                })

    results = pd.DataFrame(rows)
    output_file = os.path.join(
        output_path,
        "emotion_contrasts.csv",
    )
    results.to_csv(output_file, index=False)

    print(f"Saved {len(results)} contrast tests to {output_file}")


if __name__ == "__main__":
    main()
