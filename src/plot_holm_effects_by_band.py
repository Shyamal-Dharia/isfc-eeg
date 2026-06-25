import argparse
import os

import matplotlib.pyplot as plt
import pandas as pd


BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
COLORS = {
    "negative": "#3973ac",
    "positive": "#d95f59",
}
CONTRAST_LABELS = {
    "happy_vs_neutral": "happy versus neutral",
    "sad_vs_neutral": "sad versus neutral",
}

parser = argparse.ArgumentParser(
    description="Plot Holm-significant effects across frequency bands."
)
parser.add_argument(
    "--contrast",
    choices=CONTRAST_LABELS,
    default="happy_vs_neutral",
)
args = parser.parse_args()
contrast = args.contrast
contrast_label = CONTRAST_LABELS[contrast]

project_path = os.getcwd()
result_path = os.path.join(
    project_path,
    "derivatives",
    "connectivity",
    "SEED",
    "coherence",
    "full",
    "stimulus_mixed_effects",
)
output_path = os.path.join(
    project_path,
    "derivatives",
    "connectivity",
    "SEED",
    "coherence",
    "duration_comparison",
)
os.makedirs(output_path, exist_ok=True)

significant_estimates = []
summary_rows = []

for band in BANDS:
    results = pd.read_csv(
        os.path.join(
            result_path,
            f"{band}_stimulus_mixed_effects_bfgs.csv",
        )
    )
    estimates = results.loc[
        results[f"{contrast}_holm_p"] < 0.05,
        f"{contrast}_estimate",
    ]
    significant_estimates.append(estimates)
    summary_rows.append({
        "band": band,
        "negative_edges": (estimates < 0).sum(),
        "positive_edges": (estimates > 0).sum(),
        "median_estimate": estimates.median(),
    })

summary = pd.DataFrame(summary_rows)

figure, axes = plt.subplots(
    2,
    1,
    figsize=(9, 9),
    gridspec_kw={"height_ratios": [1.1, 1]},
)

axes[0].bar(
    summary["band"],
    summary["negative_edges"],
    color=COLORS["negative"],
    label="Lower coherence",
)
axes[0].bar(
    summary["band"],
    summary["positive_edges"],
    bottom=summary["negative_edges"],
    color=COLORS["positive"],
    label="Higher coherence",
)
axes[0].set_ylabel("Number of significant channel pairs")
axes[0].set_title(f"Holm-significant {contrast_label} effects")
axes[0].legend(frameon=False)
axes[0].set_ylim(
    0,
    (
        summary["negative_edges"] + summary["positive_edges"]
    ).max() * 1.12,
)

for index, row in summary.iterrows():
    total = row["negative_edges"] + row["positive_edges"]
    axes[0].text(
        index,
        total + 7,
        str(total),
        ha="center",
        va="bottom",
    )

boxplot = axes[1].boxplot(
    significant_estimates,
    tick_labels=[band.title() for band in BANDS],
    patch_artist=True,
    showfliers=False,
)

for box in boxplot["boxes"]:
    box.set_facecolor("#b8cde0")

axes[1].axhline(0, color="black", linewidth=1, linestyle="--")
axes[1].set_ylabel(
    f"Coherence difference ({contrast_label.replace(' versus ', ' minus ')})"
)
axes[1].set_title("Effect sizes among significant channel pairs")

figure.tight_layout()
output_file = os.path.join(
    output_path,
    f"{contrast}_holm_by_band.png",
)
figure.savefig(output_file, dpi=300, bbox_inches="tight")
plt.close(figure)

summary.to_csv(
    os.path.join(
        output_path,
        f"{contrast}_holm_by_band.csv",
    ),
    index=False,
)

print(summary.to_string(index=False))
print(f"\nSaved figure: {output_file}")
