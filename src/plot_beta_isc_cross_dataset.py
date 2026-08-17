"""Cross-dataset beta same-channel ISC figures and statistics table.

Beta same-channel ISC is the only outcome with a corrected emotion effect in all
three neutral-inclusive models (SEED-VII, SEED-V, SEED-IV). Same-channel ISC is
already a per-channel quantity (the ISFC diagonal), so it maps directly onto the
scalp.

Produces:
  beta_isc_emotion_topomaps.png   per-emotion scalp maps, one row per dataset
  beta_isc_contrast_topomaps.png  key contrast maps (diverging, zero-centred)
  beta_isc_adjusted_means.png     adjusted means with 95% CI
  beta_isc_cross_dataset_table.csv/.md  full statistics table

Channel maps are descriptive: the mixed models test whole-scalp summaries, so no
electrode-wise inference is implied.
"""

import os
from pathlib import Path
import sys


os.environ.setdefault("DATASET", "SEED_VII")

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from psd_config import BANDS, load_channel_order


mne.set_log_level("ERROR")

CONNECTIVITY = ROOT / "derivatives/connectivity"
OUTPUT_PATH = CONNECTIVITY / "CROSS_DATASET_SEED_IV_V_VII"
MONTAGE_PATH = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
BETA = list(BANDS).index("beta")

SEED_VII_PATH = CONNECTIVITY / "SEED_VII/all_video_mixed_effects_preproc_v2"
SEED_V_PATH = CONNECTIVITY / "SEED_V/all_video_replication_preproc_v2"
SEED_IV_PATH = CONNECTIVITY / "SEED_IV/all_video_replication_preproc_v2"

DATASETS = ["SEED-VII", "SEED-V", "SEED-IV"]
CHANNEL_ORDER_KEY = {
    "SEED-VII": "SEED_VII",
    "SEED-V": "SEED-V",
    "SEED-IV": "SEED_IV",
}

# Emotion order in each locked run's cached `emotion_z` array.
NONNEUTRAL_EMOTIONS = {
    "SEED-V": ["disgust", "fear", "sad", "happy"],
    "SEED-IV": ["sad", "fear", "happy"],
}
# Display order: the shared emotions first so columns line up across datasets.
DISPLAY_ORDER = [
    "fear",
    "happy",
    "sad",
    "neutral",
    "anger",
    "disgust",
    "surprise",
]

STATS = {
    "SEED-VII": {
        "means": SEED_VII_PATH
        / "sensitivities/neutral_inclusive/scalar_adjusted_means.csv",
        "omnibus": SEED_VII_PATH
        / "sensitivities/neutral_inclusive/scalar_omnibus.csv",
        "posthoc": SEED_VII_PATH
        / "sensitivities/neutral_inclusive/scalar_posthoc.csv",
    },
    "SEED-V": {
        "means": SEED_V_PATH / "neutral_inclusive_isfc_scalar_adjusted_means.csv",
        "omnibus": SEED_V_PATH / "neutral_inclusive_isfc_scalar_omnibus.csv",
        "posthoc": SEED_V_PATH / "neutral_inclusive_isfc_scalar_posthoc.csv",
    },
    "SEED-IV": {
        "means": SEED_IV_PATH / "neutral_inclusive_isfc_scalar_adjusted_means.csv",
        "omnibus": SEED_IV_PATH / "neutral_inclusive_isfc_scalar_omnibus.csv",
        "posthoc": SEED_IV_PATH / "neutral_inclusive_isfc_scalar_posthoc.csv",
    },
}

# Recessive ink; identity comes from direct labels, never from the mark colour.
INK = "#1a1a1a"
MUTED = "#6b6b6b"
ACCENT = "#2166ac"
# Per-emotion maps are magnitude (all values positive), so they take a sequential
# ramp: a diverging map would put an arbitrary pale midpoint partway up the range.
# viridis over a single-hue ramp because it is perceptually uniform, and most of
# these values sit low in the range where a light-to-dark single hue washes out.
SEQUENTIAL = "viridis"
DIVERGING = "RdBu_r"
EMOTION_CMAP = SEQUENTIAL


def beta_diagonal(matrices):
    """Per-channel beta same-channel ISC from (..., bands, ch, ch) Fisher z."""
    beta = matrices[..., BETA, :, :]
    return np.einsum("...ii->...i", beta)


def load_templates():
    """Subject-averaged per-channel beta ISC (Fisher z) keyed by dataset."""
    templates = {}

    # SEED-VII stores tanh(mean Fisher z) for the six non-neutral emotions.
    with np.load(SEED_VII_PATH / "full/emotion_templates.npz") as cache:
        correlation = cache["correlation"]
        emotions = [str(value) for value in cache["emotions"]]
    vii = {
        emotion: beta_diagonal(np.arctanh(np.clip(correlation[index], -0.999999, 0.999999)))
        for index, emotion in enumerate(emotions)
    }
    with np.load(
        SEED_VII_PATH / "sensitivities/neutral_inclusive/neutral_channel_template.npz"
    ) as cache:
        vii["neutral"] = np.nanmean(beta_diagonal(cache["neutral_z"]), axis=0)
    templates["SEED-VII"] = vii

    for name, path in (("SEED-V", SEED_V_PATH), ("SEED-IV", SEED_IV_PATH)):
        cache_name = (
            "full_extracted_outcomes.npz" if name == "SEED-V" else "extracted_outcomes.npz"
        )
        with np.load(path / cache_name) as cache:
            emotion_z = cache["emotion_z"]
        values = {
            emotion: np.nanmean(beta_diagonal(emotion_z[:, index]), axis=0)
            for index, emotion in enumerate(NONNEUTRAL_EMOTIONS[name])
        }
        with np.load(path / "neutral_channel_template.npz") as cache:
            values["neutral"] = np.nanmean(beta_diagonal(cache["neutral_z"]), axis=0)
        templates[name] = values

    return templates


def montage_info():
    orders = {
        name: np.asarray(load_channel_order(ROOT, key), dtype=str)
        for name, key in CHANNEL_ORDER_KEY.items()
    }
    reference = orders["SEED-VII"]
    for name, order in orders.items():
        assert np.array_equal(order, reference), f"{name} channel order differs"
    info = mne.create_info(list(reference), 1.0, "eeg")
    info.set_montage(mne.channels.read_custom_montage(MONTAGE_PATH))
    return info


def beta_stats(dataset, table):
    frame = pd.read_csv(STATS[dataset][table])
    return frame[
        (frame["band"] == "beta") & (frame["metric"] == "same_channel_mean_z")
    ].copy()


def ordered_emotions(dataset, templates):
    present = set(templates[dataset])
    return [emotion for emotion in DISPLAY_ORDER if emotion in present]


def topomap_grid(columns, rows):
    """Grid with a dedicated colourbar column so bars never overlap the maps."""
    figure = plt.figure(figsize=(1.85 * columns + 2.2, 2.45 * rows))
    grid = figure.add_gridspec(
        rows,
        columns + 1,
        width_ratios=[1] * columns + [0.09],
        wspace=0.08,
        hspace=0.30,
        left=0.085,
        right=0.93,
        top=0.86,
        bottom=0.09,
    )
    return figure, grid


def plot_emotion_topomaps(templates, info):
    columns = max(len(ordered_emotions(d, templates)) for d in DATASETS)
    figure, grid = topomap_grid(columns, len(DATASETS))
    for row, dataset in enumerate(DATASETS):
        emotions = ordered_emotions(dataset, templates)
        values = np.asarray([templates[dataset][e] for e in emotions])
        # One scale per dataset: absolute ISC level differs markedly between them.
        vlim = (float(values.min()), float(values.max()))
        omnibus = beta_stats(dataset, "omnibus").iloc[0]
        for column, emotion in enumerate(emotions):
            axis = figure.add_subplot(grid[row, column])
            image, _ = mne.viz.plot_topomap(
                values[column],
                info,
                axes=axis,
                show=False,
                cmap=EMOTION_CMAP,
                vlim=vlim,
                contours=4,
                sensors="k.",
            )
            axis.set_title(
                emotion.capitalize(),
                fontsize=10,
                color=INK,
                fontweight="bold" if emotion == "neutral" else "normal",
            )
            if column == 0:
                axis.text(
                    -0.30,
                    0.5,
                    f"{dataset}\nHolm p={omnibus['holm_p']:.3g}",
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    fontsize=9,
                    color=INK,
                    fontweight="bold",
                )
        bar = figure.colorbar(image, cax=figure.add_subplot(grid[row, -1]))
        bar.set_label("beta ISC (Fisher z)", fontsize=8, color=MUTED)
        bar.ax.tick_params(labelsize=7, colors=MUTED)
        bar.outline.set_edgecolor("#cccccc")
    figure.suptitle(
        "Beta same-channel ISC by emotion (descriptive scalp maps)",
        fontsize=13,
        color=INK,
        y=0.955,
    )
    figure.text(
        0.5,
        0.025,
        "Subject-averaged Fisher z. Colour scale is per dataset. "
        "Statistics are whole-scalp; no electrode-wise inference.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    save(figure, "beta_isc_emotion_topomaps.png", layout=False)


CONTRASTS = [
    ("fear", "neutral"),
    ("happy", "neutral"),
    ("sad", "neutral"),
    ("fear", "sad"),
    ("happy", "sad"),
]


def contrast_holm(dataset, first, second):
    posthoc = beta_stats(dataset, "posthoc")
    for _, row in posthoc.iterrows():
        if {row["emotion_1"], row["emotion_2"]} == {first, second}:
            return float(row["holm_p"])
    return np.nan


def plot_contrast_topomaps(templates, info):
    figure, grid = topomap_grid(len(CONTRASTS), len(DATASETS))
    for row, dataset in enumerate(DATASETS):
        differences = [
            templates[dataset][first] - templates[dataset][second]
            for first, second in CONTRASTS
        ]
        limit = float(np.max(np.abs(np.asarray(differences))))
        for column, (first, second) in enumerate(CONTRASTS):
            axis = figure.add_subplot(grid[row, column])
            image, _ = mne.viz.plot_topomap(
                differences[column],
                info,
                axes=axis,
                show=False,
                cmap=DIVERGING,
                vlim=(-limit, limit),
                contours=4,
                sensors="k.",
            )
            holm = contrast_holm(dataset, first, second)
            marker = " *" if holm < 0.05 else ""
            axis.set_title(
                f"{first.capitalize()} − {second}{marker}\nHolm p={holm:.3g}",
                fontsize=9,
                color=INK,
                fontweight="bold" if holm < 0.05 else "normal",
            )
            if column == 0:
                axis.text(
                    -0.30,
                    0.5,
                    dataset,
                    transform=axis.transAxes,
                    ha="center",
                    va="center",
                    fontsize=10,
                    color=INK,
                    fontweight="bold",
                )
        bar = figure.colorbar(image, cax=figure.add_subplot(grid[row, -1]))
        bar.set_label("Δ Fisher z", fontsize=8, color=MUTED)
        bar.ax.tick_params(labelsize=7, colors=MUTED)
        bar.outline.set_edgecolor("#cccccc")
    figure.suptitle(
        "Beta same-channel ISC contrasts (descriptive scalp maps)",
        fontsize=13,
        color=INK,
        y=0.955,
    )
    figure.text(
        0.5,
        0.025,
        "Red = first emotion higher. Holm p values are the whole-scalp pairwise "
        "tests; * marks p<.05. Colour scale is per dataset.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    save(figure, "beta_isc_contrast_topomaps.png", layout=False)


def plot_adjusted_means():
    figure, axes = plt.subplots(
        1, len(DATASETS), figsize=(12.5, 3.9), sharex=False
    )
    for axis, dataset in zip(axes, DATASETS):
        means = beta_stats(dataset, "means").sort_values("adjusted_mean_z")
        omnibus = beta_stats(dataset, "omnibus").iloc[0]
        positions = np.arange(len(means))
        for position, (_, row) in zip(positions, means.iterrows()):
            is_neutral = row["emotion"] == "neutral"
            axis.plot(
                [row["ci_95_low_z"], row["ci_95_high_z"]],
                [position, position],
                color=ACCENT,
                linewidth=2,
                solid_capstyle="round",
                zorder=2,
            )
            # Shape, not colour, separates neutral: identity stays readable in
            # greyscale and for colour-vision deficiency.
            axis.plot(
                row["adjusted_mean_z"],
                position,
                marker="o",
                markersize=9,
                markerfacecolor="white" if is_neutral else ACCENT,
                markeredgecolor=ACCENT,
                markeredgewidth=2,
                zorder=3,
            )
        axis.set_yticks(positions)
        axis.set_yticklabels(
            [
                e.capitalize() if e != "neutral" else "Neutral"
                for e in means["emotion"]
            ],
            fontsize=9,
            color=INK,
        )
        for label, emotion in zip(axis.get_yticklabels(), means["emotion"]):
            if emotion == "neutral":
                label.set_fontweight("bold")
        axis.set_title(
            f"{dataset}\n"
            f"$\\chi^2$({int(omnibus['df'])})={omnibus['likelihood_ratio_chi2']:.2f}, "
            f"Holm p={omnibus['holm_p']:.3g}",
            fontsize=10,
            color=INK,
        )
        axis.set_xlabel("Adjusted beta ISC (Fisher z)", fontsize=9, color=MUTED)
        axis.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=0)
        axis.set_axisbelow(True)
        for spine in ("top", "right", "left"):
            axis.spines[spine].set_visible(False)
        axis.spines["bottom"].set_color("#cccccc")
        axis.tick_params(axis="x", labelsize=8, colors=MUTED)
        axis.tick_params(axis="y", length=0)
        axis.margins(y=0.14)
    figure.suptitle(
        "Adjusted beta same-channel ISC with 95% CI (neutral-inclusive models)",
        fontsize=12,
        color=INK,
    )
    figure.text(
        0.5,
        0.005,
        "Open marker = neutral. Estimates are model-adjusted for session and "
        "clip duration; Holm correction across the 10 scalar outcomes.",
        ha="center",
        fontsize=8,
        color=MUTED,
    )
    save(figure, "beta_isc_adjusted_means.png")


def save(figure, name, layout=True):
    if layout:
        figure.tight_layout(rect=(0.02, 0.03, 1, 0.94))
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT_PATH / name, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {OUTPUT_PATH / name}", flush=True)


def build_table():
    rows = []
    for dataset in DATASETS:
        omnibus = beta_stats(dataset, "omnibus").iloc[0]
        for _, row in beta_stats(dataset, "means").sort_values(
            "adjusted_mean_z", ascending=False
        ).iterrows():
            rows.append({
                "dataset": dataset,
                "row_type": "adjusted_mean",
                "emotion_or_contrast": row["emotion"],
                "estimate_fisher_z": row["adjusted_mean_z"],
                "estimate_correlation_r": np.tanh(row["adjusted_mean_z"]),
                "standard_error": row["standard_error"],
                "ci_95_low_z": row["ci_95_low_z"],
                "ci_95_high_z": row["ci_95_high_z"],
                "p_value": np.nan,
                "holm_p": np.nan,
                "omnibus_chi2": omnibus["likelihood_ratio_chi2"],
                "omnibus_df": omnibus["df"],
                "omnibus_raw_p": omnibus["likelihood_ratio_p"],
                "omnibus_holm_p": omnibus["holm_p"],
                "n_observations": omnibus["n_observations"],
            })
        for _, row in beta_stats(dataset, "posthoc").iterrows():
            rows.append({
                "dataset": dataset,
                "row_type": "contrast",
                "emotion_or_contrast": f"{row['emotion_1']} - {row['emotion_2']}",
                "estimate_fisher_z": row["estimate_z"],
                "estimate_correlation_r": np.nan,
                "standard_error": row["standard_error"],
                "ci_95_low_z": row["ci_95_low_z"],
                "ci_95_high_z": row["ci_95_high_z"],
                "p_value": row["p_value"],
                "holm_p": row["holm_p"],
                "omnibus_chi2": omnibus["likelihood_ratio_chi2"],
                "omnibus_df": omnibus["df"],
                "omnibus_raw_p": omnibus["likelihood_ratio_p"],
                "omnibus_holm_p": omnibus["holm_p"],
                "n_observations": omnibus["n_observations"],
            })
    table = pd.DataFrame(rows)
    OUTPUT_PATH.mkdir(parents=True, exist_ok=True)
    table.to_csv(OUTPUT_PATH / "beta_isc_cross_dataset_table.csv", index=False)
    print(f"wrote {OUTPUT_PATH / 'beta_isc_cross_dataset_table.csv'}", flush=True)
    write_markdown(table)
    return table


def stars(holm):
    if pd.isna(holm):
        return ""
    return "**" if holm < 0.01 else ("*" if holm < 0.05 else "")


def write_markdown(table):
    lines = [
        "# Beta same-channel ISC across SEED-VII, SEED-V and SEED-IV",
        "",
        "Values are **Fisher-z transformed leave-one-subject-out correlations**, "
        "not raw ISC. Each is the whole-scalp mean over the 62 same-channel "
        "(diagonal) ISFC entries, estimated as a marginal mean from the crossed "
        "mixed model `outcome ~ emotion + session + duration + (1|subject) + "
        "(1|subject-session) + (1|clip)`, so they are adjusted for session and "
        "clip duration. `r` is tanh(z), the same quantity back in correlation "
        "units. Omnibus tests are Holm-corrected across the 10 scalar outcomes; "
        "pairwise contrasts are Holm-corrected within the outcome.",
        "",
        "`*` Holm p<.05, `**` Holm p<.01.",
        "",
    ]
    for dataset in DATASETS:
        subset = table[table["dataset"] == dataset]
        omnibus = subset.iloc[0]
        lines += [
            f"## {dataset}",
            "",
            f"Omnibus emotion effect: chi-square({int(omnibus['omnibus_df'])})="
            f"{omnibus['omnibus_chi2']:.2f}, raw p={omnibus['omnibus_raw_p']:.4g}, "
            f"**Holm p={omnibus['omnibus_holm_p']:.4g}**, "
            f"n={int(omnibus['n_observations'])} participant-clip observations.",
            "",
            "### Adjusted means",
            "",
            "| Emotion | Fisher z | 95% CI | SE | r |",
            "|---|---|---|---|---|",
        ]
        for _, row in subset[subset["row_type"] == "adjusted_mean"].iterrows():
            lines.append(
                f"| {row['emotion_or_contrast']} | {row['estimate_fisher_z']:.4f} | "
                f"[{row['ci_95_low_z']:.4f}, {row['ci_95_high_z']:.4f}] | "
                f"{row['standard_error']:.4f} | {row['estimate_correlation_r']:.4f} |"
            )
        lines += [
            "",
            "### Pairwise contrasts",
            "",
            "| Contrast | Delta z | 95% CI | raw p | Holm p | |",
            "|---|---|---|---|---|---|",
        ]
        contrasts = subset[subset["row_type"] == "contrast"].sort_values("holm_p")
        for _, row in contrasts.iterrows():
            lines.append(
                f"| {row['emotion_or_contrast']} | {row['estimate_fisher_z']:+.4f} | "
                f"[{row['ci_95_low_z']:+.4f}, {row['ci_95_high_z']:+.4f}] | "
                f"{row['p_value']:.4g} | {row['holm_p']:.4g} | {stars(row['holm_p'])} |"
            )
        lines.append("")
    path = OUTPUT_PATH / "beta_isc_cross_dataset_table.md"
    path.write_text("\n".join(lines))
    print(f"wrote {path}", flush=True)


def main():
    templates = load_templates()
    info = montage_info()
    plot_emotion_topomaps(templates, info)
    plot_contrast_topomaps(templates, info)
    plot_adjusted_means()
    build_table()


if __name__ == "__main__":
    main()
