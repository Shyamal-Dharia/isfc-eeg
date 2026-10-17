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
from matplotlib.ticker import MaxNLocator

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
        "ISFC": ("ISFC", "#1f6f6b", "#e8f1f0"),
        "FC": ("FC", "#1a4f82", "#eaeff5")}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--band", default="beta")
    p.add_argument("--names-both", action="store_true",
                   help="put dataset names on both measures, for a band where "
                        "only one measure is published and has no sibling panel "
                        "to read them from")
    p.add_argument("--measures", nargs="+", default=["ISC", "FC"],
                   choices=["ISC", "ISFC", "FC"],
                   help="which measures to draw; ISFC is off by default "
                        "because it duplicates the ISC ordering")
    p.add_argument("--grid", action="store_true",
                   help="3x3 panel grid sized for a full-width float, instead "
                        "of one tall column of rows")
    p.add_argument("--page", action="store_true",
                   help="draw each column at its printed size for a full-page "
                        "float with three side-by-side panels (0.32 textwidth "
                        "each), so the text prints at 6.5-8 pt")
    return p.parse_args()


def stars(p):
    """Conventional significance marks; nothing when the omnibus did not pass."""
    return "***" if p < .001 else "**" if p < .01 else "*" if p < .05 else ""


def load(dataset, version, band, measure):
    if measure in ("ISC", "ISFC"):
        frame = pd.read_csv(C / dataset / version
                            / "isfc_scalar_adjusted_means.csv")
        frame = frame[frame.metric == ("same_channel_mean_z" if measure == "ISC"
                                       else "cross_channel_mean_z")]
    else:
        frame = pd.read_csv(C / dataset / version
                            / "fc_scalar_adjusted_means.csv")
    frame = frame[frame.band == band]
    return frame.sort_values("adjusted_mean_z"), float(frame.omnibus_holm_p.iloc[0])


def draw_rows(measure, args):
    title, colour, band_colour = SPEC[measure]
    # on the full page the dataset name goes in each row header instead of a
    # left margin, so every panel keeps the same width and nothing overlaps
    names = (args.names_both or measure == "ISC") and not args.page
    rows = len(DATASETS)
    # sizes for the default canvas, or for the printed size when --page is set
    # (1.93 x 8.4 in: one third of a 6.02 in text width, a full page tall)
    size = (dict(figsize=(1.93, 8.4), hspace=.55, left=.27,
                 right=.95, top=.965, bottom=.045, label=7, tick=6.5,
                 header=6.5, name=7, title=8.5, marker=16, neutral_marker=20,
                 line=1.3, edge=1.0, ticks=4, pad=3)
            if args.page else
            dict(figsize=(6.0, 12.4), hspace=.62, left=.36 if names else .21,
                 right=.975, top=.945, bottom=.055, label=10.5, tick=10,
                 header=10, name=12.5, title=13, marker=62, neutral_marker=76,
                 line=2.4, edge=2.2, ticks=None, pad=None))
    # on the full page each row's height follows its number of categories;
    # every measure has the same categories per dataset, so rows still align
    ratios = ([len(load(d, args.version, args.band, measure)[0]) + 1.5
               for d in DATASETS] if args.page else None)
    # identical height and vertical margins in both files, so the rows line up
    figure, axes = plt.subplots(
        rows, 1, figsize=size["figsize"],
        gridspec_kw=dict(hspace=size["hspace"], left=size["left"],
                         right=size["right"], top=size["top"],
                         bottom=size["bottom"], height_ratios=ratios))

    for axis, dataset in zip(axes, DATASETS):
        frame, holm = load(dataset, args.version, args.band, measure)
        positions = range(len(frame))
        for position, entry in zip(positions, frame.itertuples()):
            neutral = entry.emotion == "neutral"
            if neutral:
                axis.axhspan(position - .45, position + .45,
                             color=band_colour, zorder=0)
            axis.hlines(position, entry.ci_95_low_z, entry.ci_95_high_z,
                        color=colour, linewidth=size["line"], zorder=2,
                        alpha=1 if not neutral else .55)
            axis.scatter(entry.adjusted_mean_z, position, zorder=3,
                         s=size["neutral_marker"] if neutral else size["marker"],
                         facecolor="white" if neutral else colour,
                         edgecolor=colour, linewidth=size["edge"])

        axis.set_yticks(list(positions))
        axis.set_yticklabels([category(e, dataset) for e in frame.emotion],
                             fontsize=size["label"], color=INK)
        for tick, emotion in zip(axis.get_yticklabels(), frame.emotion):
            if emotion == "neutral":
                tick.set_fontweight("bold")
        axis.set_ylim(-.7, len(frame) - .3)
        axis.tick_params(labelsize=size["tick"], colors=INK, length=0,
                         pad=size["pad"] or 4)
        if size["ticks"]:
            axis.xaxis.set_major_locator(MaxNLocator(nbins=size["ticks"]))
        if args.page:
            shown = (f"$p$ = {holm:.3f}" if holm >= .001 else "$p$ < 0.001")
            axis.set_title(LABEL[dataset], fontsize=size["header"], color=INK,
                           loc="left", pad=size["pad"] + 1, fontweight="bold")
            axis.set_title(f"{shown} {stars(holm)}", fontsize=size["header"],
                           color=INK, loc="right", pad=size["pad"] + 1)
        else:
            axis.set_title(f"Holm $p$ = {holm:.3g} {stars(holm)}",
                           fontsize=size["header"], color=INK, loc="left",
                           pad=6)
        if axis is axes[-1]:
            axis.set_xlabel("Fisher $z$" if args.page else
                            f"adjusted {args.band} value (Fisher $z$)",
                            fontsize=size["label"], color=INK,
                            labelpad=size["pad"] + 1 if size["pad"] else 6)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(RULE)
        axis.grid(axis="x", color=RULE, linewidth=.7, zorder=0)
        axis.set_axisbelow(True)

        if names:
            box = axis.get_position()
            figure.text(.012, box.y0 + box.height / 2, LABEL[dataset],
                        fontsize=size["name"], color=INK, fontweight="bold",
                        ha="left", va="center")

    figure.text(.5, .985 if args.page else .978, title, ha="center",
                fontsize=size["title"], color=INK)

    stem = (ROOT / f"figures/{args.band}_ordering_{measure.lower()}"
            f"{'_named' if args.names_both else ''}"
            f"{'_page' if args.page else ''}_{args.version}")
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
        gridspec_kw=dict(wspace=.42, hspace=.6, left=.10, right=.985,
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
        # one header line, dataset on the left and p on the right, as in the
        # full-page ordering panels
        shown = f"$p$ = {holm:.3f}" if holm >= .001 else "$p$ < 0.001"
        if names:
            axis.set_title(LABEL[dataset], fontsize=8.5, color=INK, pad=5,
                           loc="left", fontweight="bold")
        axis.set_title(f"{shown} {stars(holm)}", fontsize=8.5, color=INK,
                       pad=5, loc="right")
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
    for measure in args.measures:
        if args.grid:
            draw_grid(measure, args, names=True)
            draw_grid(measure, args, names=False)
        else:
            draw_rows(measure, args)


if __name__ == "__main__":
    main()
