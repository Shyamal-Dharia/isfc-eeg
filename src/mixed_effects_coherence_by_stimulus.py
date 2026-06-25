import argparse
import os
import warnings

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

from extract_coherence import SEGMENTS


DATASET = "SEED"
MAX_ITERATIONS = 300

FORMULA = (
    "fc ~ C(emotion, Treatment(reference='neutral'))"
    " * C(gender, Treatment(reference='F'))"
    " + C(session_id, Treatment(reference=1))"
)

HAPPY = "C(emotion, Treatment(reference='neutral'))[T.happy]"
SAD = "C(emotion, Treatment(reference='neutral'))[T.sad]"
MALE = "C(gender, Treatment(reference='F'))[T.M]"
SESSION_2 = "C(session_id, Treatment(reference=1))[T.2]"
SESSION_3 = "C(session_id, Treatment(reference=1))[T.3]"
HAPPY_MALE = (
    "C(emotion, Treatment(reference='neutral'))[T.happy]"
    ":C(gender, Treatment(reference='F'))[T.M]"
)
SAD_MALE = (
    "C(emotion, Treatment(reference='neutral'))[T.sad]"
    ":C(gender, Treatment(reference='F'))[T.M]"
)

CONTRASTS = {
    "happy_vs_neutral": {
        HAPPY: 1,
        HAPPY_MALE: 0.5,
    },
    "sad_vs_neutral": {
        SAD: 1,
        SAD_MALE: 0.5,
    },
    "happy_vs_sad": {
        HAPPY: 1,
        SAD: -1,
        HAPPY_MALE: 0.5,
        SAD_MALE: -0.5,
    },
    "male_vs_female": {
        MALE: 1,
        HAPPY_MALE: 1 / 3,
        SAD_MALE: 1 / 3,
    },
    "happy_sex_interaction": {
        HAPPY_MALE: 1,
    },
    "sad_sex_interaction": {
        SAD_MALE: 1,
    },
    "session_2_vs_1": {
        SESSION_2: 1,
    },
    "session_3_vs_1": {
        SESSION_3: 1,
    },
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Fit trial-level coherence models with subject, "
            "subject-session, and stimulus random effects."
        )
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default="full",
    )
    parser.add_argument(
        "--band",
        choices=["delta", "theta", "alpha", "beta", "gamma"],
        required=True,
    )
    parser.add_argument(
        "--max-edges",
        type=int,
        default=None,
        help="Fit only the first edges for a quick test.",
    )
    return parser.parse_args()


def load_trial_features(input_path, metadata, band_name):
    edge_values = []
    channels = None
    band_index = None
    upper_triangle = None

    for file_name in metadata["coherence_file"]:
        with np.load(
            os.path.join(input_path, file_name),
            allow_pickle=True,
        ) as data:
            if channels is None:
                bands = data["bands"].astype(str)
                channels = data["channels"].astype(str)
                band_index = np.where(bands == band_name)[0][0]
                upper_triangle = np.triu_indices(len(channels), 1)

            coherence = data["coherence"][band_index]
            edge_values.append(
                coherence[upper_triangle[0], upper_triangle[1]]
            )

    return (
        np.asarray(edge_values, dtype=np.float32),
        channels,
        upper_triangle,
    )


def calculate_contrast(result, weights):
    fixed_names = result.fe_params.index.tolist()
    contrast = np.array([
        weights.get(name, 0)
        for name in fixed_names
    ])
    estimates = result.fe_params.to_numpy()
    covariance = (
        result.cov_params()
        .loc[fixed_names, fixed_names]
        .to_numpy()
    )

    estimate = contrast @ estimates
    standard_error = np.sqrt(contrast @ covariance @ contrast)
    z_value = estimate / standard_error
    p_value = 2 * norm.sf(abs(z_value))

    return estimate, standard_error, z_value, p_value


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
    output_path = os.path.join(input_path, "stimulus_mixed_effects")
    os.makedirs(output_path, exist_ok=True)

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

    if args.max_edges is not None:
        edge_values = edge_values[:, : args.max_edges]
        upper_triangle = (
            upper_triangle[0][: args.max_edges],
            upper_triangle[1][: args.max_edges],
        )

    results = []

    for edge_index in range(edge_values.shape[1]):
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
            method="lbfgs",
            maxiter=MAX_ITERATIONS,
            disp=False,
        )

        variance_components = dict(
            zip(model.exog_vc.names, fitted.vcomp)
        )

        row = {
            "band": args.band,
            "channel_1": channels[upper_triangle[0][edge_index]],
            "channel_2": channels[upper_triangle[1][edge_index]],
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
            row[f"{contrast_name}_estimate"] = estimate
            row[f"{contrast_name}_se"] = standard_error
            row[f"{contrast_name}_z"] = z_value
            row[f"{contrast_name}_p"] = p_value

        results.append(row)

        if (edge_index + 1) % 25 == 0:
            print(
                f"{args.segment} {args.band}: "
                f"{edge_index + 1}/{edge_values.shape[1]} edges"
            )

    results = pd.DataFrame(results)

    for contrast_name in CONTRASTS:
        q_column = f"{contrast_name}_q"
        results[q_column] = np.nan
        converged = results["converged"]
        results.loc[converged, q_column] = multipletests(
            results.loc[converged, f"{contrast_name}_p"],
            method="fdr_bh",
        )[1]

    output_name = f"{args.band}_stimulus_mixed_effects.csv"
    if args.max_edges is not None:
        output_name = f"{args.band}_stimulus_mixed_effects_test.csv"

    output_file = os.path.join(output_path, output_name)
    results.to_csv(output_file, index=False)

    print(f"Saved {len(results)} edge models to {output_file}")
    print(f"Converged: {results['converged'].sum()}/{len(results)}")


if __name__ == "__main__":
    main()
