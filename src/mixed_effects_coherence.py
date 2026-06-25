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
        description="Fit nested mixed-effects models to coherence edges."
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
        "mixed_effects",
    )

    metadata = pd.read_csv(
        os.path.join(input_path, "emotion_averages_metadata.csv")
    )
    with np.load(os.path.join(input_path, "emotion_averages.npz")) as data:
        coherence = data["coherence"]
        bands = data["bands"].astype(str)
        channels = data["channels"].astype(str)

    band_index = np.where(bands == args.band)[0][0]
    upper_triangle = np.triu_indices(len(channels), 1)
    edge_values = coherence[
        :,
        band_index,
        upper_triangle[0],
        upper_triangle[1],
    ]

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
            groups=model_data["subject_id"],
            re_formula="1",
            vc_formula={
                "subject_session": "0 + C(subject_session)",
            },
        )
        fitted = model.fit(
            reml=False,
            method="lbfgs",
            maxiter=MAX_ITERATIONS,
            disp=False,
        )

        channel_1 = channels[upper_triangle[0][edge_index]]
        channel_2 = channels[upper_triangle[1][edge_index]]
        row = {
            "band": args.band,
            "channel_1": channel_1,
            "channel_2": channel_2,
            "converged": fitted.converged,
            "subject_variance": fitted.cov_re.iloc[0, 0],
            "subject_session_variance": fitted.vcomp[0],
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

        if (edge_index + 1) % 50 == 0:
            print(
                f"{args.segment} {args.band}: "
                f"{edge_index + 1}/{edge_values.shape[1]} edges"
            )

    results = pd.DataFrame(results)

    for contrast_name in CONTRASTS:
        p_column = f"{contrast_name}_p"
        results[f"{contrast_name}_q"] = multipletests(
            results[p_column],
            method="fdr_bh",
        )[1]

    output_name = f"{args.band}_mixed_effects.csv"
    if args.max_edges is not None:
        output_name = f"{args.band}_mixed_effects_test.csv"

    output_file = os.path.join(input_path, output_name)
    results.to_csv(output_file, index=False)

    print(f"Saved {len(results)} edge models to {output_file}")
    print(f"Converged: {results['converged'].sum()}/{len(results)}")


if __name__ == "__main__":
    main()
