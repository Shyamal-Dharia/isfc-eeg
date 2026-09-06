"""Scalp maps for the two localisation claims.

`--figure isc` shows the two contrasts that separate from neutral in the beta
band, fear and happy, in the three datasets that label discrete emotions; the
valence datasets carry no fear category. `--figure fc` shows the within-viewer
decrease in both bands that carry it, across all seven datasets, using the
happy-minus-neutral contrast that every dataset supports.

Colour is the effect size in Fisher z, on the diverging scale of the contrast
grid. Electrodes surviving FDR across the 62 channels are ringed.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
MONTAGE = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
ALL = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
       "SEED-france", "SEED-germany", "SEED_MYA"]
DISCRETE = ["SEED_VII", "SEED_V", "SEED_IV"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-FRA",
         "SEED-germany": "SEED-GER", "SEED_MYA": "SEED-MYA"}
INK = "#1a1a1a"
DIVERGING = LinearSegmentedColormap.from_list(
    "effect", ["#1a4f82", "#4a90c4", "#a8c8de", "#efedea",
               "#e6b0a4", "#c96b57", "#96281b"])

# (band, measure, contrast, row label)
FIGURES = {
    "isc": (DISCRETE, [("beta", "isc", "fear-neutral", "fear $-$ neutral"),
                       ("beta", "isc", "happy-neutral", "happy / positive $-$ neutral")],
            True),
    "fc": (ALL, [("beta", "fc", "happy-neutral", "beta $|$FC$|$"),
                 ("alpha", "fc", "happy-neutral", "alpha $|$FC$|$")],
           False),
    # both contrasts every dataset supports, so no panel is chosen for being
    # significant
    "isc_all": (ALL, [("beta", "isc", "happy-neutral", "happy / positive $-$ neutral"),
                      ("beta", "isc", "sad-neutral", "sad / negative $-$ neutral")],
                True),
    "fc_beta_all": (ALL, [("beta", "fc", "happy-neutral", "happy / positive $-$ neutral"),
                          ("beta", "fc", "sad-neutral", "sad / negative $-$ neutral")],
                    True),
    "fc_alpha_all": (ALL, [("alpha", "fc", "happy-neutral", "happy / positive $-$ neutral"),
                           ("alpha", "fc", "sad-neutral", "sad / negative $-$ neutral")],
                     True),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--figure", choices=sorted(FIGURES), default="isc")
    p.add_argument("--limit", type=float, default=None,
                   help="fix the colour limit, so sibling figures share a scale")
    return p.parse_args()


def main():
    args = parse_args()
    mne.set_log_level("ERROR")
    montage = mne.channels.read_custom_montage(MONTAGE)
    names = list(montage.get_positions()["ch_pos"])
    info = mne.create_info(names, 1.0, "eeg")
    info.set_montage(montage)
    order = {n: i for i, n in enumerate(names)}
    datasets, rows, shared = FIGURES[args.figure]

    width = 2.25 * len(datasets) + 1.6
    figure, axes = plt.subplots(
        len(rows), len(datasets), figsize=(width, 5.5),
        squeeze=False,
        gridspec_kw=dict(wspace=.05, hspace=.05, left=.085, right=.895,
                         top=.87, bottom=.05))

    loaded = {}
    for band, measure, contrast, _ in rows:
        for dataset in datasets:
            frame = pd.read_csv(C / dataset / args.version / "channel_contrasts"
                                / f"channel_contrasts_{band}.csv")
            loaded[(band, measure, contrast, dataset)] = frame[
                (frame.measure == measure) & (frame.contrast == contrast)]
    if args.limit is not None:
        shared, common = True, args.limit
    elif shared:
        common = max(float(np.abs(f.estimate_z).max()) for f in loaded.values())

    for row, (band, measure, contrast, row_label) in enumerate(rows):
        limit = common if shared else max(
            float(np.abs(loaded[(band, measure, contrast, d)].estimate_z).max())
            for d in datasets)
        for column, dataset in enumerate(datasets):
            axis = axes[row][column]
            frame = loaded[(band, measure, contrast, dataset)].copy()
            frame["pos"] = frame.channel.map(order)
            frame = frame.dropna(subset=["pos"]).sort_values("pos")
            values = np.zeros(len(names))
            values[frame.pos.astype(int)] = frame.estimate_z.to_numpy()
            mask = np.zeros(len(names), bool)
            mask[frame.pos.astype(int)] = (frame.fdr_bh_p < .05).to_numpy()
            mne.viz.plot_topomap(
                values, info, axes=axis, show=False, cmap=DIVERGING,
                vlim=(-limit, limit), contours=4, sensors="k.", mask=mask,
                mask_params=dict(marker="o", markerfacecolor="none",
                                 markeredgecolor=INK, linewidth=0,
                                 markersize=8, markeredgewidth=1.5))
            if row == 0:
                axis.set_title(LABEL[dataset], fontsize=14, color=INK, pad=12)
            axis.text(.5, -.09, f"{int(mask.sum())}/62",
                      transform=axis.transAxes, ha="center", fontsize=12.5,
                      color=INK, fontweight="bold")

        box = axes[row][-1].get_position()
        figure.text(.014, box.y0 + box.height / 2, row_label, fontsize=14,
                    color=INK, fontweight="bold", rotation=90,
                    ha="center", va="center")
        if not shared:
            bar = figure.add_axes([.908, box.y0 + .05, .011, box.height - .10])
            figure.colorbar(plt.cm.ScalarMappable(
                cmap=DIVERGING, norm=plt.Normalize(-limit, limit)), cax=bar)
            bar.tick_params(labelsize=11, colors=INK, length=2)

    if shared:
        bar = figure.add_axes([.908, .18, .011, .58])
        figure.colorbar(plt.cm.ScalarMappable(
            cmap=DIVERGING, norm=plt.Normalize(-common, common)), cax=bar)
        bar.tick_params(labelsize=11, colors=INK, length=2)
    figure.text(.945, .935, "Fisher $z$", fontsize=12, color=INK, ha="center")

    stem = ROOT / f"figures/localisation_{args.figure}_{args.version}"
    for suffix in (".png", ".pdf"):
        figure.savefig(f"{stem}{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")


if __name__ == "__main__":
    main()
