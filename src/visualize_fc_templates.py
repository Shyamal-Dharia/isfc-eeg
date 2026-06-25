import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


EMOTIONS = ["happy", "neutral", "sad"]
CONTRASTS = [
    ("happy_vs_neutral", "Happy minus neutral"),
    ("sad_vs_neutral", "Sad minus neutral"),
]


project_path = os.getcwd()
coherence_path = os.path.join(
    project_path,
    "derivatives",
    "connectivity",
    "SEED",
    "coherence",
    "full",
)
average_path = os.path.join(coherence_path, "mixed_effects")
result_path = os.path.join(coherence_path, "stimulus_mixed_effects")
output_path = os.path.join(coherence_path, "fc_templates")
os.makedirs(output_path, exist_ok=True)

metadata = pd.read_csv(
    os.path.join(average_path, "emotion_averages_metadata.csv")
)
with np.load(os.path.join(average_path, "emotion_averages.npz")) as data:
    coherence = data["coherence"]
    bands = data["bands"].astype(str)
    channels = data["channels"].astype(str)

templates = np.asarray([
    coherence[metadata["emotion"] == emotion].mean(axis=0)
    for emotion in EMOTIONS
])

np.savez_compressed(
    os.path.join(output_path, "group_fc_templates.npz"),
    coherence=templates,
    emotions=np.asarray(EMOTIONS),
    bands=bands,
    channels=channels,
)

plot_templates = templates.copy()
diagonal = np.arange(len(channels))
plot_templates[:, :, diagonal, diagonal] = np.nan
color_max = np.nanpercentile(plot_templates, 99)

figure, axes = plt.subplots(
    len(EMOTIONS),
    len(bands),
    figsize=(18, 10),
    sharex=True,
    sharey=True,
)

for emotion_index, emotion in enumerate(EMOTIONS):
    for band_index, band in enumerate(bands):
        image = axes[emotion_index, band_index].imshow(
            plot_templates[emotion_index, band_index],
            cmap="viridis",
            vmin=0,
            vmax=color_max,
        )
        axes[emotion_index, band_index].set_title(
            f"{emotion.title()} — {band.title()}"
        )
        axes[emotion_index, band_index].set_xticks(
            range(0, len(channels), 10)
        )
        axes[emotion_index, band_index].set_yticks(
            range(0, len(channels), 10)
        )
        axes[emotion_index, band_index].set_xticklabels(
            channels[::10],
            rotation=90,
        )
        axes[emotion_index, band_index].set_yticklabels(channels[::10])

figure.colorbar(
    image,
    ax=axes,
    label="Mean magnitude-squared coherence",
    shrink=0.8,
)
figure.suptitle("Group functional-connectivity templates", fontsize=16)
figure.savefig(
    os.path.join(output_path, "group_fc_templates.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(figure)

upper_triangle = np.triu_indices(len(channels), 1)
contrast_matrices = np.full(
    (len(CONTRASTS), len(bands), len(channels), len(channels)),
    np.nan,
)

for contrast_index, (contrast, _) in enumerate(CONTRASTS):
    for band_index, band in enumerate(bands):
        results = pd.read_csv(
            os.path.join(
                result_path,
                f"{band}_stimulus_mixed_effects_bfgs.csv",
            )
        )
        edge_lookup = {
            (channel_1, channel_2): estimate
            for channel_1, channel_2, estimate, adjusted_p in zip(
                results["channel_1"],
                results["channel_2"],
                results[f"{contrast}_estimate"],
                results[f"{contrast}_holm_p"],
            )
            if adjusted_p < 0.05
        }

        for channel_1, channel_2 in zip(*upper_triangle):
            edge = (channels[channel_1], channels[channel_2])
            estimate = edge_lookup.get(edge)

            if estimate is not None:
                contrast_matrices[
                    contrast_index,
                    band_index,
                    channel_1,
                    channel_2,
                ] = estimate
                contrast_matrices[
                    contrast_index,
                    band_index,
                    channel_2,
                    channel_1,
                ] = estimate

np.savez_compressed(
    os.path.join(output_path, "holm_contrast_templates.npz"),
    coherence_difference=contrast_matrices,
    contrasts=np.asarray([name for name, _ in CONTRASTS]),
    bands=bands,
    channels=channels,
)

effect_limit = np.nanmax(np.abs(contrast_matrices))
figure, axes = plt.subplots(
    len(CONTRASTS),
    len(bands),
    figsize=(18, 7),
    sharex=True,
    sharey=True,
)

for contrast_index, (_, label) in enumerate(CONTRASTS):
    for band_index, band in enumerate(bands):
        image = axes[contrast_index, band_index].imshow(
            contrast_matrices[contrast_index, band_index],
            cmap="RdBu_r",
            vmin=-effect_limit,
            vmax=effect_limit,
        )
        axes[contrast_index, band_index].set_title(band.title())
        axes[contrast_index, band_index].set_xticks(
            range(0, len(channels), 10)
        )
        axes[contrast_index, band_index].set_yticks(
            range(0, len(channels), 10)
        )
        axes[contrast_index, band_index].set_xticklabels(
            channels[::10],
            rotation=90,
        )
        axes[contrast_index, band_index].set_yticklabels(channels[::10])

    axes[contrast_index, 0].set_ylabel(
        label,
        fontsize=12,
        labelpad=12,
    )

figure.suptitle(
    "Holm-significant functional-connectivity differences",
    fontsize=16,
    y=0.98,
)
figure.subplots_adjust(
    left=0.1,
    right=0.88,
    top=0.88,
    bottom=0.12,
    wspace=0.2,
    hspace=0.45,
)
colorbar_axis = figure.add_axes([0.91, 0.2, 0.015, 0.6])
figure.colorbar(
    image,
    cax=colorbar_axis,
    label="Coherence difference",
)
figure.savefig(
    os.path.join(output_path, "holm_contrast_templates.png"),
    dpi=300,
    bbox_inches="tight",
)
plt.close(figure)

print(f"Saved FC templates and figures to {output_path}")
