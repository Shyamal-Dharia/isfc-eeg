"""Where neutral sits, in beta: the two measures put it at opposite ends.

Each panel orders that dataset's emotion categories by their adjusted beta
value. The quantity to read is the position of the open marker: neutral is the
lowest category for between-viewer synchrony and the highest for within-viewer
coupling, in nearly every dataset. Colours match the contrast grid, where warm
means higher for emotional clips and cool means lower.

The two measures are written as separate files with identical row geometry, so
they can be placed as sibling panels in a figure environment. Only the ISC file
carries the dataset names.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-FRA",
         "SEED-germany": "SEED-GER", "SEED_MYA": "SEED-MYA"}
INK, RULE = "#1a1a1a", "#e3ded7"
# SEED, SEED-FRA, SEED-GER and SEED-MYA label clips by valence; "happy" and
# "sad" are the historical column names for positive and negative.
VALENCE = {"SEED", "SEED-france", "SEED-germany", "SEED_MYA"}
VALENCE_NAME = {"happy": "Positive", "sad": "Negative", "neutral": "Neutral"}


def category(emotion, dataset):
    if dataset in VALENCE:
        return VALENCE_NAME.get(emotion, emotion.capitalize())
    return emotion.capitalize()

SPEC = {"ISC": ("ISC", "#96281b", "#f6ecea"),
        "FC": ("$|$FC$|$", "#1a4f82", "#eaeff5")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--band", default="beta")
    p.add_argument("--names-both", action="store_true",
                   help="put dataset names on both measures, for a band where "
                        "only one measure is published and has no sibling panel "
                        "to read them from")
    p.add_argument("--grid", action="store_true",
                   help="3x3 panel grid sized for a full-width float, instead "
                        "of one tall column of rows")
    return p.parse_args()


def stars(p):
    """Conventional significance marks; nothing when the omnibus did not pass."""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def load(dataset, version, band, measure):
    if measure == "ISC":
        frame = pd.read_csv(C / dataset / version
                            / "isfc_scalar_adjusted_means.csv")
        frame = frame[frame.metric == "same_channel_mean_z"]
    else:
        frame = pd.read_csv(C / dataset / version
                            / "fc_scalar_adjusted_means.csv")
    frame = frame[frame.band == band]
    return frame.sort_values("adjusted_mean_z"), float(frame.omnibus_holm_p.iloc[0])


def draw_rows(measure, args):
    title, colour, band_colour = SPEC[measure]
    names = args.names_both or measure == "ISC"
    rows = len(DATASETS)
    # identical height and vertical margins in both files, so the rows line up
    figure, axes = plt.subplots(
        rows, 1, figsize=(6.0, 12.4),
        gridspec_kw=dict(hspace=.62, left=.36 if names else .21,
                         right=.975, top=.945, bottom=.055))

    for axis, dataset in zip(axes, DATASETS):
        frame, holm = load(dataset, args.version, args.band, measure)
        positions = range(len(frame))
        for position, entry in zip(positions, frame.itertuples()):
            neutral = entry.emotion == "neutral"
            if neutral:
                axis.axhspan(position - .45, position + .45,
                             color=band_colour, zorder=0)
            axis.hlines(position, entry.ci_95_low_z, entry.ci_95_high_z,
                        color=colour, linewidth=2.4, zorder=2,
                        alpha=1 if not neutral else .55)
            axis.scatter(entry.adjusted_mean_z, position, zorder=3,
                         s=76 if neutral else 62,
                         facecolor="white" if neutral else colour,
                         edgecolor=colour, linewidth=2.2)

        axis.set_yticks(list(positions))
        axis.set_yticklabels([category(e, dataset) for e in frame.emotion],
                             fontsize=10.5, color=INK)
        for tick, emotion in zip(axis.get_yticklabels(), frame.emotion):
            if emotion == "neutral":
                tick.set_fontweight("bold")
        axis.set_ylim(-.7, len(frame) - .3)
        axis.tick_params(labelsize=10, colors=INK, length=0, pad=4)
        axis.set_title(f"Holm $p$ = {holm:.3g} {stars(holm)}",
                       fontsize=10, color=INK, loc="left", pad=6)
        if axis is axes[-1]:
            axis.set_xlabel(f"adjusted {args.band} value (Fisher $z$)",
                            fontsize=10.5, color=INK, labelpad=6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(RULE)
        axis.grid(axis="x", color=RULE, linewidth=.7, zorder=0)
        axis.set_axisbelow(True)

        if names:
            box = axis.get_position()
            figure.text(.012, box.y0 + box.height / 2, LABEL[dataset],
                        fontsize=12.5, color=INK, fontweight="bold",
                        ha="left", va="center")

    figure.text(.5, .978, title, ha="center", fontsize=13, color=INK)

    stem = (ROOT / f"figures/{args.band}_ordering_{measure.lower()}"
            f"{'_named' if args.names_both else ''}_{args.version}")
    for suffix in (".png", ".pdf"):
        # no tight bbox: both files keep the canvas they were given, so the
        # rows align when the two are placed side by side
        figure.savefig(f"{stem}{suffix}", dpi=300)
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")


def draw_grid(measure, args, names):
    """Seven panels on a 3x3 grid, authored at the width of a full-page float
    so the labels need no scaling when placed at \\textwidth."""
    title, colour, band_colour = SPEC[measure]
    # two columns, and row heights proportional to the largest category count
    # in each row, so panels with three categories do not occupy the space a
    # seven-category panel needs
    pairs = [DATASETS[i:i + 2] for i in range(0, len(DATASETS), 2)]
    counts = [[len(load(d, args.version, args.band, measure)[0]) for d in pair]
              for pair in pairs]
    ratios = [max(c) for c in counts]
    figure, axes = plt.subplots(
        len(pairs), 2, figsize=(7.4, 7.6),
        gridspec_kw=dict(wspace=.42, hspace=.85, left=.10, right=.985,
                         top=.905, bottom=.065, height_ratios=ratios))
    flat = axes.ravel()

    for axis, dataset in zip(flat, DATASETS):
        frame, holm = load(dataset, args.version, args.band, measure)
        positions = range(len(frame))
        for position, entry in zip(positions, frame.itertuples()):
            neutral = entry.emotion == "neutral"
            if neutral:
                axis.axhspan(position - .45, position + .45,
                             color=band_colour, zorder=0)
            axis.hlines(position, entry.ci_95_low_z, entry.ci_95_high_z,
                        color=colour, linewidth=1.8, zorder=2,
                        alpha=1 if not neutral else .55)
            axis.scatter(entry.adjusted_mean_z, position, zorder=3,
                         s=42 if neutral else 34,
                         facecolor="white" if neutral else colour,
                         edgecolor=colour, linewidth=1.6)
        axis.set_yticks(list(positions))
        axis.set_yticklabels([category(e, dataset) for e in frame.emotion],
                             fontsize=8, color=INK)
        for tick, emotion in zip(axis.get_yticklabels(), frame.emotion):
            if emotion == "neutral":
                tick.set_fontweight("bold")
        axis.set_ylim(-.7, len(frame) - .3)
        axis.tick_params(labelsize=7.5, colors=INK, length=0, pad=2)
        heading = (f"{LABEL[dataset]}\nHolm $p$ = {holm:.3g} {stars(holm)}"
                   if names else f"Holm $p$ = {holm:.3g} {stars(holm)}")
        axis.set_title(heading, fontsize=8.5, color=INK, pad=5,
                       fontweight="normal")
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(RULE)
        axis.grid(axis="x", color=RULE, linewidth=.6, zorder=0)
        axis.set_axisbelow(True)

    for axis in flat[len(DATASETS):]:
        axis.axis("off")
    figure.text(.5, .962, title, ha="center", fontsize=12, color=INK)
    figure.text(.5, .012, f"adjusted {args.band} value (Fisher $z$)",
                ha="center", fontsize=9, color=INK)

    suffix_name = "" if names else "_nonames"
    stem = (ROOT / f"figures/{args.band}_grid_{measure.lower()}"
            f"{suffix_name}_{args.version}")
    for extension in (".png", ".pdf"):
        figure.savefig(f"{stem}{extension}", dpi=300)
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")


def main():
    args = parse_args()
    plt.rcParams.update({"font.family": "DejaVu Sans"})
    for measure in ("ISC", "FC"):
        if args.grid:
            draw_grid(measure, args, names=True)
            draw_grid(measure, args, names=False)
        else:
            draw_rows(measure, args)


if __name__ == "__main__":
    main()
