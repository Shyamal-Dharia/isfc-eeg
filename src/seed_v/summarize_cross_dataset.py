from pathlib import Path

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SEED_VII = ROOT / "derivatives/connectivity/SEED_VII/all_video_mixed_effects_preproc_v2"
SEED_IV = ROOT / "derivatives/connectivity/SEED_IV/all_video_replication_preproc_v2"
SEED_V = ROOT / "derivatives/connectivity/SEED_V/all_video_replication_preproc_v2"
OUTPUT = ROOT / "derivatives/connectivity/CROSS_DATASET_SEED_IV_V_VII"


def result_table():
    seed_vii_posthoc = pd.read_csv(SEED_VII / "full/scalar_posthoc.csv")
    seed_vii = seed_vii_posthoc.query(
        "band == 'beta' and metric == 'cross_channel_mean_abs_z' "
        "and emotion_1 == 'disgust' and emotion_2 == 'fear'"
    ).iloc[0]
    seed_vii_omnibus = pd.read_csv(SEED_VII / "full/scalar_omnibus.csv").query(
        "band == 'beta' and metric == 'cross_channel_mean_abs_z'"
    ).iloc[0]

    seed_iv = pd.read_csv(SEED_IV / "confirmatory_beta_fear_vs_sad.csv").iloc[0]
    seed_iv_omnibus = pd.read_csv(SEED_IV / "isfc_scalar_omnibus.csv").query(
        "band == 'beta' and metric == 'cross_channel_mean_abs_z'"
    ).iloc[0]

    seed_v = pd.read_csv(SEED_V / "locked_beta_fear_vs_disgust.csv").query(
        "analysis == 'full clips'"
    ).iloc[0]

    return pd.DataFrame([
        {
            "dataset": "SEED-VII",
            "contrast": "fear_minus_disgust",
            "estimate_z": -seed_vii.estimate_z,
            "ci_95_low_z": -seed_vii.ci_95_high_z,
            "ci_95_high_z": -seed_vii.ci_95_low_z,
            "targeted_p": seed_vii.p_value,
            "within_endpoint_holm_p": seed_vii.holm_p,
            "outcome_family_holm_p": seed_vii.omnibus_holm_p,
            "n_observations": int(seed_vii_omnibus.n_observations),
            "role": "discovery",
        },
        {
            "dataset": "SEED-V",
            "contrast": "fear_minus_disgust",
            "estimate_z": seed_v.estimate_z,
            "ci_95_low_z": seed_v.ci_95_low_z,
            "ci_95_high_z": seed_v.ci_95_high_z,
            "targeted_p": seed_v.targeted_two_sided_p,
            "within_endpoint_holm_p": seed_v.pairwise_holm_p,
            "outcome_family_holm_p": seed_v.ten_outcome_omnibus_holm_p,
            "n_observations": int(seed_v.n_observations),
            "role": "locked direct replication",
        },
        {
            "dataset": "SEED-IV",
            "contrast": "fear_minus_sad",
            "estimate_z": seed_iv.estimate_z,
            "ci_95_low_z": seed_iv.ci_95_low_z,
            "ci_95_high_z": seed_iv.ci_95_high_z,
            "targeted_p": seed_iv.confirmatory_two_sided_p,
            "within_endpoint_holm_p": seed_iv.three_contrast_holm_p,
            "outcome_family_holm_p": seed_iv.ten_outcome_omnibus_holm_p,
            "n_observations": int(seed_iv_omnibus.n_observations),
            "role": "complementary; different comparator",
        },
    ])


def plot_results(results):
    figure, axis = plt.subplots(figsize=(10, 4.2))
    positions = [2, 1, -0.2]
    colors = ["#2166ac", "#1b9e77", "#7570b3"]
    for row, position, color in zip(results.itertuples(), positions, colors):
        axis.errorbar(
            row.estimate_z,
            position,
            xerr=[
                [row.estimate_z - row.ci_95_low_z],
                [row.ci_95_high_z - row.estimate_z],
            ],
            fmt="o",
            color=color,
            capsize=4,
            linewidth=2,
        )
    axis.axvline(0, color="#969696", linewidth=1)
    axis.axhline(0.4, color="#d9d9d9", linewidth=1)
    labels = [
        f"{row.dataset}: {row.contrast.replace('_', ' ')}\n"
        f"{row.role}; n={row.n_observations}"
        for row in results.itertuples()
    ]
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    for row, position in zip(results.itertuples(), positions):
        axis.text(
            row.ci_95_high_z + 0.001,
            position,
            f"targeted p={row.targeted_p:.3g}; pairwise Holm={row.within_endpoint_holm_p:.3g}",
            va="center",
            fontsize=9,
        )
    axis.set_xlabel("adjusted beta mean |Fisher-z ISFC| contrast, 95% CI")
    axis.set_title(
        "Cross-dataset locked beta |ISFC| results\n"
        "SEED-IV is complementary because it tests fear−sadness, not fear−disgust"
    )
    figure.tight_layout()
    figure.savefig(OUTPUT / "locked_beta_isfc_cross_dataset.png", dpi=300, bbox_inches="tight")
    plt.close(figure)


def write_summary(results):
    vii, v, iv = [row for row in results.itertuples()]
    text = f"""# Cross-dataset beta |ISFC| result

## Harmonized method

All three analyses used the same v2 sequence and the same endpoint definition:
nonoverlapping 4-s log-relative-power windows, leave-one-subject-out ISFC,
Fisher transformation, and the mean absolute off-diagonal channel-pair value.
Each crossed mixed model included emotion, session, and clip duration, with
random intercepts for participant, participant-session, and clip. The direct
replication contrast was fixed before SEED-V outcomes were examined.

## Direct fear-versus-disgust result

SEED-VII showed fear greater than disgust by {vii.estimate_z:.4f} Fisher-z units
(95% CI [{vii.ci_95_low_z:.4f}, {vii.ci_95_high_z:.4f}]), targeted p=
{vii.targeted_p:.4g}, pairwise Holm p={vii.within_endpoint_holm_p:.4g}, and
10-outcome omnibus Holm p={vii.outcome_family_holm_p:.4g}.

SEED-V did not replicate that result: fear minus disgust={v.estimate_z:.4f}
(95% CI [{v.ci_95_low_z:.4f}, {v.ci_95_high_z:.4f}]), targeted p=
{v.targeted_p:.4g}, pairwise Holm p={v.within_endpoint_holm_p:.4g}, and
10-outcome omnibus Holm p={v.outcome_family_holm_p:.4g}. The centered-52-s and
neutral-inclusive SEED-V analyses were also null for this contrast.

## Complementary SEED-IV result

SEED-IV lacks disgust and therefore cannot test the direct replication contrast.
Its available fear-versus-sadness contrast was positive ({iv.estimate_z:.4f},
95% CI [{iv.ci_95_low_z:.4f}, {iv.ci_95_high_z:.4f}]), targeted p=
{iv.targeted_p:.4g}, and three-pair Holm p={iv.within_endpoint_holm_p:.4g};
however, its beta |ISFC| omnibus test did not survive the 10-outcome correction
(Holm p={iv.outcome_family_holm_p:.4g}).

## Final interpretation

The strict cross-dataset conclusion is negative: the SEED-VII beta fear-greater-
than-disgust effect did not replicate in SEED-V, so the manuscript should not
claim a dataset-general beta fear signature. SEED-IV provides contrast-level
support for fear versus sadness, but it is not a direct replication and does not
rescue the failed fear-versus-disgust test.

SEED-V also showed full-clip gamma emotion effects after correction, but these
disappeared in the centered-52-s analysis. They are an exploratory, dataset-
specific result rather than evidence for the original beta claim.
"""
    (OUTPUT / "RESULTS.md").write_text(text)


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    results = result_table()
    results.to_csv(OUTPUT / "locked_beta_isfc_cross_dataset.csv", index=False)
    plot_results(results)
    write_summary(results)


if __name__ == "__main__":
    main()
