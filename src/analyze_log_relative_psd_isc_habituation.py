import argparse
import os

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from psd_config import ANALYSIS_SEGMENT, BANDS, DATASET, SEGMENTS


CONNECTION_TYPES = [
    "balanced_channel_psd_isc_isfc",
    "balanced_channel_psd_wasserstein",
]
EMOTION_ORDER = ["happy", "neutral", "sad"]
EMOTION_COLORS = {
    "happy": "#2ca25f",
    "neutral": "#737373",
    "sad": "#d73027",
}
METRICS = {
    "mean_z": "mean Fisher-z ISC/ISFC",
    "mean_abs_z": "mean |Fisher-z ISC/ISFC|",
    "mean_distance": "mean Wasserstein distance",
}
CORRELATION_LIMIT = 0.999999


def parse_args():
    parser = argparse.ArgumentParser(
        description="Summarize log-relative PSD ISC/ISFC habituation by band."
    )
    parser.add_argument(
        "--dataset",
        default=DATASET,
    )
    parser.add_argument(
        "--segment",
        choices=SEGMENTS,
        default=ANALYSIS_SEGMENT,
    )
    parser.add_argument(
        "--analysis-name",
        default="inter_subject_log_relative_psd_isc_muscle_ica08",
    )
    parser.add_argument(
        "--bands",
        nargs="+",
        default=list(BANDS),
    )
    return parser.parse_args()


def fisher_z(values):
    values = np.asarray(values, dtype=np.float64)
    clipped = np.clip(values, -CORRELATION_LIMIT, CORRELATION_LIMIT)
    return np.arctanh(clipped)


def standard_error(values):
    values = values.dropna()
    if len(values) < 2:
        return np.nan
    return values.std(ddof=1) / np.sqrt(len(values))


def analysis_path(args):
    return os.path.join(
        os.getcwd(),
        "derivatives",
        "connectivity",
        args.dataset,
        args.analysis_name,
        args.segment,
    )


def balanced_matrix_mean(values):
    same_channel = np.eye(values.shape[-1], dtype=bool)
    cross_channel = ~same_channel
    return 0.5 * (
        values[same_channel].mean() + values[cross_channel].mean()
    )


def read_stimulus_rows(args):
    input_path = analysis_path(args)
    metadata = pd.read_csv(os.path.join(input_path, "metadata.csv"))
    rows = []

    for row in metadata.itertuples(index=False):
        with np.load(
            os.path.join(input_path, row.log_relative_psd_isc_file),
            allow_pickle=True,
        ) as data:
            isc = data["log_relative_psd_isc"]
            wasserstein = data["log_relative_psd_wasserstein"]
            bands = data["bands"].astype(str)

        for band_index, band in enumerate(bands):
            if band not in args.bands:
                continue

            isc_z = fisher_z(isc[band_index])
            base_row = {
                "dataset": args.dataset,
                "session_id": row.session_id,
                "trial": row.trial,
                "emotion": row.emotion,
                "band": band,
                "n_subjects": row.n_subjects,
                "n_subject_pairs": row.n_subject_pairs,
            }

            rows.extend([
                {
                    **base_row,
                    "connection_type": "balanced_channel_psd_isc_isfc",
                    "mean_z": balanced_matrix_mean(isc_z),
                    "mean_abs_z": balanced_matrix_mean(np.abs(isc_z)),
                    "mean_distance": np.nan,
                },
                {
                    **base_row,
                    "connection_type": "balanced_channel_psd_wasserstein",
                    "mean_z": np.nan,
                    "mean_abs_z": np.nan,
                    "mean_distance": balanced_matrix_mean(
                        wasserstein[band_index]
                    ),
                },
            ])

    return pd.DataFrame(rows)


def summarize_sessions(stimulus_rows):
    return (
        stimulus_rows
        .groupby(
            ["dataset", "session_id", "emotion", "band", "connection_type"],
            sort=True,
        )
        .agg(
            n_stimuli=("trial", "nunique"),
            n_subjects_min=("n_subjects", "min"),
            n_subjects_max=("n_subjects", "max"),
            n_subject_pairs_min=("n_subject_pairs", "min"),
            n_subject_pairs_max=("n_subject_pairs", "max"),
            mean_z=("mean_z", "mean"),
            se_z=("mean_z", standard_error),
            mean_abs_z=("mean_abs_z", "mean"),
            se_abs_z=("mean_abs_z", standard_error),
            mean_distance=("mean_distance", "mean"),
            se_distance=("mean_distance", standard_error),
        )
        .reset_index()
    )


def session_slope(session_summary):
    available = session_summary.dropna()
    if len(available) < 2:
        return np.nan
    return np.polyfit(
        available.index.to_numpy(dtype=float),
        available.to_numpy(dtype=float),
        1,
    )[0]


def summarize_change(stimulus_rows):
    rows = []
    group_columns = ["dataset", "emotion", "band", "connection_type"]

    for group_values, group in stimulus_rows.groupby(group_columns, sort=True):
        for metric in METRICS:
            if group[metric].dropna().empty:
                continue

            session_summary = (
                group
                .groupby("session_id", sort=True)[metric]
                .mean()
                .reindex([1, 2, 3])
            )
            paired = group.pivot_table(
                index="trial",
                columns="session_id",
                values=metric,
            ).reindex(columns=[1, 2, 3])

            rows.append({
                **dict(zip(group_columns, group_values)),
                "metric": metric,
                "session_1": session_summary.loc[1],
                "session_2": session_summary.loc[2],
                "session_3": session_summary.loc[3],
                "session_2_minus_1": (
                    session_summary.loc[2] - session_summary.loc[1]
                ),
                "session_3_minus_2": (
                    session_summary.loc[3] - session_summary.loc[2]
                ),
                "session_3_minus_1": (
                    session_summary.loc[3] - session_summary.loc[1]
                ),
                "linear_session_slope": session_slope(session_summary),
                "n_trials_paired_1_to_3": int(
                    paired[[1, 3]].dropna().shape[0]
                ),
                "paired_trial_mean_3_minus_1": (
                    paired[3] - paired[1]
                ).dropna().mean(),
            })

    return pd.DataFrame(rows)


def summarize_effect_sizes(stimulus_rows):
    rows = []
    group_columns = ["dataset", "emotion", "band", "connection_type"]
    comparisons = [
        ("session_2_minus_1", 1, 2),
        ("session_3_minus_2", 2, 3),
        ("session_3_minus_1", 1, 3),
    ]

    for group_values, group in stimulus_rows.groupby(group_columns, sort=True):
        for metric in METRICS:
            if group[metric].dropna().empty:
                continue

            paired = group.pivot_table(
                index="trial",
                columns="session_id",
                values=metric,
            ).reindex(columns=[1, 2, 3])

            for comparison, baseline_session, followup_session in comparisons:
                paired_sessions = (
                    paired[[baseline_session, followup_session]]
                    .dropna()
                )
                change = (
                    paired_sessions[followup_session]
                    - paired_sessions[baseline_session]
                )
                sd_change = change.std(ddof=1)
                baseline_mean = paired_sessions[baseline_session].mean()

                rows.append({
                    **dict(zip(group_columns, group_values)),
                    "metric": metric,
                    "comparison": comparison,
                    "n_paired_trials": int(len(change)),
                    "baseline_session": baseline_session,
                    "followup_session": followup_session,
                    "baseline_mean": baseline_mean,
                    "followup_mean": (
                        paired_sessions[followup_session].mean()
                    ),
                    "mean_change": change.mean(),
                    "sd_change": sd_change,
                    "cohen_dz": (
                        change.mean() / sd_change
                        if sd_change != 0
                        else np.nan
                    ),
                    "percent_change_from_baseline": (
                        100 * change.mean() / baseline_mean
                        if baseline_mean != 0
                        else np.nan
                    ),
                    "n_decreased": int((change < 0).sum()),
                    "fraction_decreased": (change < 0).mean(),
                })

    return pd.DataFrame(rows)


def connection_label(connection_type):
    labels = {
        "balanced_channel_psd_isc_isfc": "balanced PSD ISC/ISFC",
        "balanced_channel_psd_wasserstein": "balanced PSD Wasserstein",
    }
    return labels[connection_type]


def remove_stale_trajectory_plots(output_path):
    for file_name in os.listdir(output_path):
        if (
            file_name.startswith("session_trajectory_")
            and file_name.endswith(".png")
        ):
            os.remove(os.path.join(output_path, file_name))


def plot_metric(session_summary, output_path, bands):
    metric_settings = [
        ("mean_z", "se_z", METRICS["mean_z"], "mean_z"),
        ("mean_abs_z", "se_abs_z", METRICS["mean_abs_z"], "mean_abs_z"),
        (
            "mean_distance",
            "se_distance",
            METRICS["mean_distance"],
            "mean_distance",
        ),
    ]

    for metric, se_metric, ylabel, suffix in metric_settings:
        for band in bands:
            for connection_type in CONNECTION_TYPES:
                rows = session_summary[
                    (session_summary["band"] == band)
                    & (
                        session_summary["connection_type"]
                        == connection_type
                    )
                ].dropna(subset=[metric])

                if rows.empty:
                    continue

                fig, axis = plt.subplots(
                    figsize=(5.8, 3.8),
                    constrained_layout=True,
                )

                for emotion in EMOTION_ORDER:
                    emotion_rows = rows[rows["emotion"] == emotion]
                    axis.errorbar(
                        emotion_rows["session_id"],
                        emotion_rows[metric],
                        yerr=emotion_rows[se_metric],
                        marker="o",
                        linewidth=1.8,
                        capsize=3,
                        color=EMOTION_COLORS[emotion],
                        label=emotion,
                    )

                axis.set_title(f"{band} {connection_label(connection_type)}")
                axis.set_xticks([1, 2, 3])
                axis.set_xlabel("session")
                axis.set_ylabel(ylabel)
                if metric != "mean_distance":
                    axis.axhline(0, color="black", linewidth=0.7)
                axis.grid(True, axis="y", alpha=0.25)
                axis.legend(loc="best", fontsize=8)

                output_file = os.path.join(
                    output_path,
                    f"session_trajectory_{band}_{connection_type}_{suffix}.png",
                )
                fig.savefig(output_file, dpi=200)
                plt.close(fig)


def main():
    args = parse_args()
    output_path = os.path.join(analysis_path(args), "habituation")
    os.makedirs(output_path, exist_ok=True)
    remove_stale_trajectory_plots(output_path)

    stimulus_rows = read_stimulus_rows(args)
    session_summary = summarize_sessions(stimulus_rows)
    change_summary = summarize_change(stimulus_rows)
    effect_sizes = summarize_effect_sizes(stimulus_rows)

    stimulus_rows.to_csv(
        os.path.join(output_path, "stimulus_session_log_relative_psd_isc.csv"),
        index=False,
    )
    session_summary.to_csv(
        os.path.join(output_path, "session_emotion_band_summary.csv"),
        index=False,
    )
    change_summary.to_csv(
        os.path.join(output_path, "session_change_summary.csv"),
        index=False,
    )
    effect_sizes.to_csv(
        os.path.join(output_path, "session_change_effect_sizes.csv"),
        index=False,
    )
    plot_metric(session_summary, output_path, args.bands)

    print(f"Saved habituation outputs to {output_path}")
    print(
        change_summary[
            (
                change_summary["connection_type"]
                == "balanced_channel_psd_isc_isfc"
            )
            & (change_summary["metric"] == "mean_abs_z")
        ].to_string(index=False)
    )


if __name__ == "__main__":
    main()
