"""Figures for the within-subject FC hubness analysis."""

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

C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
OUT = C / "figures"
MONTAGE = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
DS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED", "SEED-france", "SEED-germany",
      "SEED_MYA"]
NICE = {d: d.replace("_", "-") for d in DS}
INK, MUTED, ACCENT = "#1a1a1a", "#6b6b6b", "#2166ac"
HIT = "#0d6551"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--threshold-sd", type=int, default=1)
    return p.parse_args()


A = parse_args()
TAG = f"{A.version}_{A.threshold_sd}sd"


def info():
    m = mne.channels.read_custom_montage(MONTAGE)
    i = mne.create_info(list(m.get_positions()["ch_pos"].keys()), 1.0, "eeg")
    i.set_montage(m)
    return i


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")


def load_maps(dataset):
    z = np.load(C / dataset / A.version / f"hubness_{A.threshold_sd}sd"
                / "hub_channel_maps.npz", allow_pickle=True)
    return z["maps"], [str(e) for e in z["emotions"]]


def topography(dataset, inf):
    """Absolute hub ratio, and deviation from the across-emotion mean."""
    maps, emos = load_maps(dataset)
    for mode in ("absolute", "deviation"):
        fig = plt.figure(figsize=(1.85 * len(emos) + 2.2, 2.45 * len(BANDS)))
        g = fig.add_gridspec(len(BANDS), len(emos) + 1,
                             width_ratios=[1] * len(emos) + [0.09],
                             wspace=.08, hspace=.30, left=.10, right=.93,
                             top=.90, bottom=.05)
        for r, band in enumerate(BANDS):
            vals = maps[:, r]                              # (emotion, channel)
            if mode == "deviation":
                vals = vals - vals.mean(axis=0, keepdims=True)
                lim = float(np.max(np.abs(vals)))
                vlim, cmap = (-lim, lim), "RdBu_r"
            else:
                vlim, cmap = (float(vals.min()), float(vals.max())), "viridis"
            for c, e in enumerate(emos):
                ax = fig.add_subplot(g[r, c])
                im, _ = mne.viz.plot_topomap(vals[c], inf, axes=ax, show=False,
                                             cmap=cmap, vlim=vlim, contours=4,
                                             sensors="k.")
                if r == 0:
                    ax.set_title(e.capitalize(), fontsize=10, color=INK,
                                 fontweight="bold" if e == "neutral" else "normal")
                if c == 0:
                    ax.text(-.30, .5, band, transform=ax.transAxes, ha="center",
                            va="center", fontsize=10, color=INK, fontweight="bold")
            bar = fig.colorbar(im, cax=fig.add_subplot(g[r, -1]))
            bar.set_label("hub ratio" if mode == "absolute" else "Δ from mean",
                          fontsize=8, color=MUTED)
            bar.ax.tick_params(labelsize=7, colors=MUTED)
        title = ("Within-subject FC hub ratio by emotion"
                 if mode == "absolute"
                 else "Hub ratio, deviation from the across-emotion mean")
        fig.suptitle(f"{title} — {NICE[dataset]}, {A.version}, {A.threshold_sd} SD",
                     fontsize=13, color=INK, y=.945)
        note = ("Degree after thresholding each matrix at mean+k·SD of its own "
                "edges, divided by 61. Colour scale is per band.")
        if mode == "deviation":
            note = ("Same maps minus the mean across emotions, which is what the "
                    "permutation test operates on. Absolute maps are near-identical; "
                    "this view magnifies the residual structure.")
        fig.text(.5, .015, note, ha="center", fontsize=8, color=MUTED)
        save(fig, f"hub_{mode}_{dataset}_{TAG}.png")


def similarity():
    fig, axes = plt.subplots(2, 3, figsize=(13.5, 6.4), sharey=False)
    for ax, dataset in zip(axes.ravel(), DS):
        path = (C / dataset / A.version / f"hubness_{A.threshold_sd}sd"
                / "hub_topography_similarity.csv")
        if not path.exists():
            ax.set_axis_off()
            continue
        d = pd.read_csv(path)
        x = np.arange(len(d))
        ax.fill_between(x, d.null_mean - d.null_sd, d.null_mean + d.null_sd,
                        color="#c9d6e2", alpha=.75, zorder=1,
                        label="permutation null ±1 SD")
        ax.plot(x, d.null_mean, color=MUTED, linewidth=1.4, zorder=2,
                label="null mean")
        sig = d.holm_p < .05
        ax.scatter(x[~sig.values], d.mean_between_emotion_similarity[~sig],
                   s=70, facecolor="white", edgecolor=ACCENT, linewidth=2,
                   zorder=3)
        ax.scatter(x[sig.values], d.mean_between_emotion_similarity[sig],
                   s=80, color=HIT, zorder=4, label="observed, Holm p<.05")
        ax.set_xticks(x)
        ax.set_xticklabels(d.band, fontsize=8.5, color=INK)
        ax.set_title(NICE[dataset], fontsize=10.5, color=INK)
        ax.tick_params(labelsize=8, colors=MUTED)
        ax.grid(axis="y", color="#ececec", linewidth=.8)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        for sp in ("left", "bottom"):
            ax.spines[sp].set_color("#cccccc")
    axes[0][0].set_ylabel("mean between-emotion\nmap similarity", fontsize=9,
                          color=MUTED)
    axes[1][0].set_ylabel("mean between-emotion\nmap similarity", fontsize=9,
                          color=MUTED)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False,
               fontsize=8.5, bbox_to_anchor=(.5, -.02))
    fig.suptitle("Are emotion hub maps more alike than chance?  "
                 f"({A.version}, {A.threshold_sd} SD)", fontsize=13, color=INK)
    fig.text(.5, .04, "Points below the null band mean emotions recruit "
             "more distinct hubs than shuffled labels would produce. "
             "Absolute similarity is high everywhere — the architecture is "
             "largely shared.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .07, 1, .95))
    save(fig, f"hub_similarity_vs_null_{TAG}.png")


def main():
    inf = info()
    similarity()
    for dataset in DS:
        try:
            topography(dataset, inf)
        except FileNotFoundError:
            print(f"  no hub maps for {dataset}")


if __name__ == "__main__":
    main()
