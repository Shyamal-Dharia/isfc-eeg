"""Beta ISC figures for the ICLabel comparison, in the v2 figure style.

Draws the same three views used for the locked v2 result -- per-emotion scalp
maps, contrast scalp maps, and adjusted means with 95% CI -- for whichever
preprocessing variant is requested, so v2 and v3_iclabel can be put side by side.
"""

import argparse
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
from psd_config import BANDS

mne.set_log_level("ERROR")

COMPARISON = Path(
    "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON"
)
OUTPUT = COMPARISON / "figures"
MONTAGE_PATH = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
BETA = list(BANDS).index("beta")
DATASETS = ["SEED-VII", "SEED-V", "SEED-IV"]
DIR = {"SEED-VII": "SEED_VII", "SEED-V": "SEED_V", "SEED-IV": "SEED_IV"}
DISPLAY = ["fear", "happy", "sad", "neutral", "anger", "disgust", "surprise"]
INK, MUTED, ACCENT = "#1a1a1a", "#6b6b6b", "#2166ac"
SEQUENTIAL, DIVERGING = "viridis", "RdBu_r"
CONTRASTS = [("fear", "neutral"), ("happy", "neutral"), ("sad", "neutral"),
             ("fear", "sad"), ("happy", "sad")]


MEASURES = {
    "isc": ("emotion_channel_z", "isfc_scalar_omnibus.csv", "same_channel_mean_z",
            "same-channel ISC", "beta ISC (Fisher z)"),
    "isfc": ("isfc_node_strength_z", "isfc_scalar_omnibus.csv",
             "cross_channel_mean_abs_z", "cross-channel |ISFC| node strength",
             "beta |ISFC| strength"),
    "fc": ("fc_node_strength_z", "fc_scalar_omnibus.csv",
           "within_subject_mean_abs_z", "within-subject |FC| node strength",
           "beta |FC| strength"),
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v3_iclabel",
                   choices=["v2", "v3_iclabel", "v4"])
    p.add_argument("--measure", default="isc", choices=sorted(MEASURES))
    return p.parse_args()


def load(version, measure):
    key, omnibus_file, metric, _, _ = MEASURES[measure]
    prefix = "fc_scalar" if omnibus_file.startswith("fc_") else "isfc_scalar"
    templates, stats = {}, {}
    for name in DATASETS:
        base = COMPARISON / DIR[name] / version
        with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
            emo = [str(e) for e in z["emotions"]]
            chan = z[key]                            # (emotion, band, channel)
        templates[name] = {e: chan[i, BETA] for i, e in enumerate(emo)}
        stats[name] = {
            k: pd.read_csv(base / f"{prefix}_{k}.csv")
            for k in ("omnibus", "adjusted_means", "posthoc")
        }
    return templates, stats


METRIC = {"metric": "same_channel_mean_z"}


def beta(frame):
    return frame[(frame.band == "beta")
                 & (frame.metric == METRIC["metric"])].copy()


def info():
    montage = mne.channels.read_custom_montage(MONTAGE_PATH)
    names = list(montage.get_positions()["ch_pos"].keys())
    inf = mne.create_info(names, 1.0, "eeg")
    inf.set_montage(montage)
    return inf


def grid(figure, columns, rows):
    return figure.add_gridspec(
        rows, columns + 1, width_ratios=[1] * columns + [0.09],
        wspace=0.08, hspace=0.30, left=0.085, right=0.93, top=0.86, bottom=0.09)


def order(dataset, templates):
    return [e for e in DISPLAY if e in templates[dataset]]


def save(figure, name):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure.savefig(OUTPUT / name, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {OUTPUT / name}", flush=True)


def emotion_maps(templates, stats, inf, version):
    cols = max(len(order(d, templates)) for d in DATASETS)
    fig = plt.figure(figsize=(1.85 * cols + 2.2, 2.45 * len(DATASETS)))
    g = grid(fig, cols, len(DATASETS))
    for row, ds in enumerate(DATASETS):
        emos = order(ds, templates)
        values = np.asarray([templates[ds][e] for e in emos])
        vlim = (float(values.min()), float(values.max()))
        om = beta(stats[ds]["omnibus"]).iloc[0]
        for col, e in enumerate(emos):
            ax = fig.add_subplot(g[row, col])
            im, _ = mne.viz.plot_topomap(values[col], inf, axes=ax, show=False,
                                         cmap=SEQUENTIAL, vlim=vlim, contours=4,
                                         sensors="k.")
            ax.set_title(e.capitalize(), fontsize=10, color=INK,
                         fontweight="bold" if e == "neutral" else "normal")
            if col == 0:
                ax.text(-0.30, 0.5, f"{ds}\nHolm p={om.holm_p:.3g}",
                        transform=ax.transAxes, ha="center", va="center",
                        fontsize=9, color=INK, fontweight="bold")
        bar = fig.colorbar(im, cax=fig.add_subplot(g[row, -1]))
        bar.set_label(MEASURES[MEASURE[0]][4], fontsize=8, color=MUTED)
        bar.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(f"Beta {MEASURES[MEASURE[0]][3]} by emotion — {version}", fontsize=13,
                 color=INK, y=0.955)
    fig.text(0.5, 0.025, "Subject-averaged Fisher z. Colour scale is per dataset. "
             "Statistics are whole-scalp; no electrode-wise inference.",
             ha="center", fontsize=8, color=MUTED)
    save(fig, f"beta_{MEASURE[0]}_emotion_topomaps_{version}.png")


def contrast_maps(templates, stats, inf, version):
    fig = plt.figure(figsize=(1.85 * len(CONTRASTS) + 2.2, 2.45 * len(DATASETS)))
    g = grid(fig, len(CONTRASTS), len(DATASETS))
    for row, ds in enumerate(DATASETS):
        post = beta(stats[ds]["posthoc"])
        diffs = [templates[ds][a] - templates[ds][b] for a, b in CONTRASTS]
        limit = float(np.max(np.abs(np.asarray(diffs))))
        for col, (a, b) in enumerate(CONTRASTS):
            ax = fig.add_subplot(g[row, col])
            im, _ = mne.viz.plot_topomap(diffs[col], inf, axes=ax, show=False,
                                         cmap=DIVERGING, vlim=(-limit, limit),
                                         contours=4, sensors="k.")
            hit = post[((post.emotion_1 == a) & (post.emotion_2 == b))
                       | ((post.emotion_1 == b) & (post.emotion_2 == a))]
            h = float(hit.holm_p.iloc[0]) if len(hit) else np.nan
            ax.set_title(f"{a.capitalize()} − {b}{' *' if h < .05 else ''}\n"
                         f"Holm p={h:.3g}", fontsize=9, color=INK,
                         fontweight="bold" if h < .05 else "normal")
            if col == 0:
                ax.text(-0.30, 0.5, ds, transform=ax.transAxes, ha="center",
                        va="center", fontsize=10, color=INK, fontweight="bold")
        bar = fig.colorbar(im, cax=fig.add_subplot(g[row, -1]))
        bar.set_label("Δ Fisher z", fontsize=8, color=MUTED)
        bar.ax.tick_params(labelsize=7, colors=MUTED)
    fig.suptitle(f"Beta {MEASURES[MEASURE[0]][3]} contrasts — {version}", fontsize=13,
                 color=INK, y=0.955)
    fig.text(0.5, 0.025, "Red = first emotion higher. Holm p are whole-scalp "
             "pairwise tests; * marks p<.05. Colour scale is per dataset.",
             ha="center", fontsize=8, color=MUTED)
    save(fig, f"beta_{MEASURE[0]}_contrast_topomaps_{version}.png")


def adjusted_means(stats, version):
    fig, axes = plt.subplots(1, len(DATASETS), figsize=(12.5, 3.9))
    for ax, ds in zip(axes, DATASETS):
        means = beta(stats[ds]["adjusted_means"]).sort_values("adjusted_mean_z")
        om = beta(stats[ds]["omnibus"]).iloc[0]
        pos = np.arange(len(means))
        for y, (_, r) in zip(pos, means.iterrows()):
            neutral = r.emotion == "neutral"
            ax.plot([r.ci_95_low_z, r.ci_95_high_z], [y, y], color=ACCENT,
                    linewidth=2, solid_capstyle="round", zorder=2)
            ax.plot(r.adjusted_mean_z, y, marker="o", markersize=9,
                    markerfacecolor="white" if neutral else ACCENT,
                    markeredgecolor=ACCENT, markeredgewidth=2, zorder=3)
        ax.set_yticks(pos)
        ax.set_yticklabels([e.capitalize() for e in means.emotion], fontsize=9,
                           color=INK)
        for lab, e in zip(ax.get_yticklabels(), means.emotion):
            if e == "neutral":
                lab.set_fontweight("bold")
        ax.set_title(f"{ds}\n$\\chi^2$({int(om.df)})="
                     f"{om.likelihood_ratio_chi2:.2f}, Holm p={om.holm_p:.3g}",
                     fontsize=10, color=INK)
        ax.set_xlabel(f"Adjusted {MEASURES[MEASURE[0]][4]}", fontsize=9, color=MUTED)
        ax.grid(axis="x", color="#e6e6e6", linewidth=0.8, zorder=0)
        ax.set_axisbelow(True)
        for sp in ("top", "right", "left"):
            ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(axis="x", labelsize=8, colors=MUTED)
        ax.tick_params(axis="y", length=0)
        ax.margins(y=0.14)
    fig.suptitle(f"Adjusted beta {MEASURES[MEASURE[0]][3]} with 95% CI — {version}",
                 fontsize=12, color=INK)
    fig.text(0.5, 0.005, "Open marker = neutral. Adjusted for session and clip "
             "duration; Holm correction across the 10 scalar outcomes.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0.02, 0.03, 1, 0.94))
    save(fig, f"beta_{MEASURE[0]}_adjusted_means_{version}.png")


MEASURE = ["isc"]


def main():
    args = parse_args()
    MEASURE[0] = args.measure
    METRIC["metric"] = MEASURES[args.measure][2]
    templates, stats = load(args.version, args.measure)
    inf = info()
    emotion_maps(templates, stats, inf, args.version)
    contrast_maps(templates, stats, inf, args.version)
    adjusted_means(stats, args.version)


if __name__ == "__main__":
    main()
