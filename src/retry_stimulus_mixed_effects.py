import argparse
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from extract_coherence import SEGMENTS
from mixed_effects_coherence_by_stimulus import (
    CONTRASTS,
    DATASET,
    FORMULA,
    calculate_contrast,
    load_trial_features,
)


OPTIMIZER = "bfgs"
MAX_ITERATIONS = 1000


def parse_args():
    parser = argparse.ArgumentParser(
        description="Retry failed stimulus mixed-effects models with BFGS."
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
    parser.add_argument("--chunk-index", type=int, required=True)
    parser.add_argument("--n-chunks", type=int, default=10)
    return parser.parse_args()


def main():
    args = parse_args()
    warnings.filterwarnings("ignore", category=ConvergenceWarning)

    project_path = os.getcwd()
    input_path = os.path.join(
        project_path,
        "derivatives",
        "connectivity",
        DATASET,
        "coherence",
        args.segment,
    )
    result_path = os.path.join(input_path, "stimulus_mixed_effects")
    retry_path = os.path.join(result_path, "bfgs_retries")
    os.makedirs(retry_path, exist_ok=True)

    original_results = pd.read_csv(
        os.path.join(
            result_path,
            f"{args.band}_stimulus_mixed_effects.csv",
        )
    )
    failed_results = original_results[
        ~original_results["converged"]
    ].reset_index(drop=True)
    failed_chunk = failed_results.iloc[
        args.chunk_index :: args.n_chunks
    ]

    metadata = pd.read_csv(os.path.join(input_path, "metadata.csv"))
    subject_metadata = (
        pd.read_csv(
            os.path.join(
                project_path,
                "derivatives",
                "preprocessed",
                DATASET,
                "metadata.csv",
            )
        )[["subject_id", "gender"]]
        .drop_duplicates()
    )
    metadata = metadata.merge(subject_metadata, on="subject_id")
    metadata["subject_session"] = (
        metadata["subject_id"].astype(str)
        + "_"
        + metadata["session_id"].astype(str)
    )
    metadata["stimulus"] = "trial_" + metadata["trial"].astype(str)
    metadata["all_observations"] = 1

    edge_values, channels, upper_triangle = load_trial_features(
        input_path,
        metadata,
        args.band,
    )
    edge_lookup = {
        (channels[channel_1], channels[channel_2]): edge_index
        for edge_index, (channel_1, channel_2) in enumerate(
            zip(upper_triangle[0], upper_triangle[1])
        )
    }

    retry_rows = []

    for retry_number, row in enumerate(
        failed_chunk.itertuples(index=False),
        start=1,
    ):
        edge_index = edge_lookup[(row.channel_1, row.channel_2)]
        model_data = metadata.copy()
        model_data["fc"] = edge_values[:, edge_index]

        model = smf.mixedlm(
            FORMULA,
            model_data,
            groups=model_data["all_observations"],
            re_formula="0",
            vc_formula={
                "subject": "0 + C(subject_id)",
                "subject_session": "0 + C(subject_session)",
                "stimulus": "0 + C(stimulus)",
            },
        )
        fitted = model.fit(
            reml=False,
            method=OPTIMIZER,
            maxiter=MAX_ITERATIONS,
            disp=False,
        )

        variance_components = dict(
            zip(model.exog_vc.names, fitted.vcomp)
        )
        retry_row = {
            "band": args.band,
            "channel_1": row.channel_1,
            "channel_2": row.channel_2,
            "optimizer": OPTIMIZER,
            "converged": fitted.converged,
            "subject_variance": variance_components["subject"],
            "subject_session_variance": (
                variance_components["subject_session"]
            ),
            "stimulus_variance": variance_components["stimulus"],
            "residual_variance": fitted.scale,
        }

        for contrast_name, weights in CONTRASTS.items():
            estimate, standard_error, z_value, p_value = (
                calculate_contrast(fitted, weights)
            )
            retry_row[f"{contrast_name}_estimate"] = estimate
            retry_row[f"{contrast_name}_se"] = standard_error
            retry_row[f"{contrast_name}_z"] = z_value
            retry_row[f"{contrast_name}_p"] = p_value

        retry_rows.append(retry_row)

        if retry_number % 10 == 0:
            print(
                f"{args.segment} {args.band} chunk "
                f"{args.chunk_index + 1}/{args.n_chunks}: "
                f"{retry_number}/{len(failed_chunk)}"
            )

    retry_results = pd.DataFrame(retry_rows)
    output_file = os.path.join(
        retry_path,
        f"{args.band}_chunk-{args.chunk_index:02d}.csv",
    )
    retry_results.to_csv(output_file, index=False)

    print(f"Saved {len(retry_results)} retries to {output_file}")
    print(
        f"Converged: "
        f"{retry_results['converged'].sum()}/{len(retry_results)}"
    )


if __name__ == "__main__":
    main()
