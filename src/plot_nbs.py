"""Figures for the network-based statistic.

Three views, in the order you should read them:

1. what survived    - which contrast and band produced a significant network
2. the network      - the actual edges drawn on the scalp
3. why it is significant - observed component size against the permutation null
"""

import argparse
import os
from pathlib import Path
import sys

os.environ.setdefault("DATASET", "SEED_VII")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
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
INK, MUTED = "#1a1a1a", "#6b6b6b"
WARM, COOL = "#c0392b", "#1d5f9c"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--measure", default="fc")
    p.add_argument("--primary-p", default="0.01")
    p.add_argument("--demeaned", action="store_true",
                   help="read the globally demeaned NBS outputs")
    return p.parse_args()


A = parse_args()
SUB = f"nbs_{A.measure}_p{A.primary_p}" + ("_demeaned" if A.demeaned else "")
TAG = f"{A.measure}_{A.version}" + ("_demeaned" if A.demeaned else "")


def positions():
    m = mne.channels.read_custom_montage(MONTAGE)
    pos = m.get_positions()["ch_pos"]
    names = list(pos)
    xy = np.array([[pos[n][0], pos[n][1]] for n in names])
    xy = xy / np.abs(xy).max() * 0.45
    return names, xy


def load(dataset):
    base = C / dataset / A.version / SUB
    comp = base / "nbs_components.csv"
    edges = base / "nbs_significant_edges.csv"
    if not comp.exists():
        return None, None
    c = pd.read_csv(comp)
    e = pd.read_csv(edges) if edges.exists() and edges.stat().st_size > 40 else pd.DataFrame()
    return c, e


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")


def head(ax):
    circle = plt.Circle((0, 0), .5, fill=False, color="#555555", linewidth=1.6, zorder=1)
    ax.add_patch(circle)
    ax.plot([-.06, 0, .06], [.5, .565, .5], color="#555555", linewidth=1.6, zorder=1)
    for side in (-1, 1):
        ax.add_patch(plt.Circle((side * .5, 0), .045, fill=False,
                                color="#555555", linewidth=1.6, zorder=1))
    ax.set_xlim(-.62, .62); ax.set_ylim(-.62, .66)
    ax.set_aspect("equal"); ax.set_axis_off()


def overview():
    """Which contrast x band produced a surviving network, in every dataset."""
    fig, axes = plt.subplots(2, 3, figsize=(14.5, 7.2))
    for ax, dataset in zip(axes.ravel(), DS):
        comp, _ = load(dataset)
        if comp is None or comp.empty:
            ax.set_title(NICE[dataset], fontsize=10.5, color=INK)
            ax.text(.5, .5, "no components", ha="center", va="center",
                    transform=ax.transAxes, color=MUTED, fontsize=9)
            ax.set_axis_off()
            continue
        best = (comp.sort_values("fwer_p")
                    .groupby(["contrast", "band"], as_index=False).first())
        contrasts = sorted(best.contrast.unique())
        grid = np.full((len(contrasts), len(BANDS)), np.nan)
        size = np.zeros_like(grid)
        for i, c in enumerate(contrasts):
            for j, b in enumerate(BANDS):
                row = best[(best.contrast == c) & (best.band == b)]
                if len(row):
                    grid[i, j] = float(row.fwer_p.iloc[0])
                    size[i, j] = float(row.n_edges.iloc[0])
        im = ax.imshow(np.where(grid < .05, grid, np.nan), cmap="YlGnBu_r",
                       vmin=0, vmax=.05, aspect="auto")
        for i in range(len(contrasts)):
            for j in range(len(BANDS)):
                if np.isnan(grid[i, j]):
                    continue
                sig = grid[i, j] < .05
                ax.text(j, i, f"{int(size[i,j])}e\n{grid[i,j]:.3f}" if sig else "n/s",
                        ha="center", va="center", fontsize=7,
                        color="white" if sig and grid[i, j] < .02 else INK,
                        fontweight="bold" if sig else "normal")
        ax.set_xticks(range(len(BANDS)))
        ax.set_xticklabels(BANDS, fontsize=8.5, color=INK)
        ax.set_yticks(range(len(contrasts)))
        ax.set_yticklabels([c.replace("-", " − ") for c in contrasts],
                           fontsize=8.5, color=INK)
        ax.set_xticks(np.arange(-.5, len(BANDS), 1), minor=True)
        ax.set_yticks(np.arange(-.5, len(contrasts), 1), minor=True)
        ax.grid(which="minor", color="white", linewidth=1.5)
        ax.tick_params(which="both", length=0)
        for sp in ax.spines.values():
            sp.set_visible(False)
        n = int((grid < .05).sum())
        ax.set_title(f"{NICE[dataset]}  —  {n} surviving", fontsize=10.5, color=INK)
    fig.suptitle(f"Network-based statistic: which emotion contrasts produce a "
                 f"connected network  ({A.measure.upper()}, {A.version})",
                 fontsize=13, color=INK)
    fig.text(.5, .015, "Cells show edge count and FWER p for the largest surviving "
             "component. 'n/s' means components formed but none beat the "
             "permutation null. Empty means no edges passed the primary threshold.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .04, 1, .95))
    save(fig, f"nbs_overview_{TAG}.png")


def networks(dataset, max_panels=6):
    """Draw the surviving networks on the scalp."""
    comp, edges = load(dataset)
    if comp is None or edges is None or edges.empty:
        print(f"  no significant network to draw for {dataset}")
        return
    names, xy = positions()
    index = {n: i for i, n in enumerate(names)}
    sig = (comp[comp.fwer_p < .05]
           .sort_values("fwer_p")
           .drop_duplicates(["contrast", "band", "direction"]))
    if sig.empty:
        return
    sig = sig.head(max_panels)
    cols = min(3, len(sig))
    rows = int(np.ceil(len(sig) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.9 * rows),
                             squeeze=False)
    for ax, (_, r) in zip(axes.ravel(), sig.iterrows()):
        head(ax)
        sel = edges[(edges.contrast == r.contrast) & (edges.band == r.band)
                    & (edges.direction == r.direction)]
        degree = np.zeros(len(names))
        for _, e in sel.iterrows():
            i, j = index.get(e.channel_1), index.get(e.channel_2)
            if i is None or j is None:
                continue
            degree[i] += 1
            degree[j] += 1
            colour = WARM if e.t > 0 else COOL
            ax.plot([xy[i, 0], xy[j, 0]], [xy[i, 1], xy[j, 1]], color=colour,
                    linewidth=min(2.4, .55 + abs(e.t) / 3), alpha=.6, zorder=2,
                    solid_capstyle="round")
        ax.scatter(xy[:, 0], xy[:, 1], s=10, color="#b9c4ce", zorder=3)
        involved = degree > 0
        ax.scatter(xy[involved, 0], xy[involved, 1],
                   s=28 + 16 * degree[involved], color=INK, zorder=4)
        for k in np.argsort(degree)[::-1][:6]:
            if degree[k] > 0:
                ax.annotate(names[k], (xy[k, 0], xy[k, 1]),
                            textcoords="offset points", xytext=(0, 9),
                            ha="center", fontsize=7.5, color=INK)
        a, b = r.contrast.split("-")
        higher = a if r.direction == "positive" else b
        ax.set_title(f"{a.capitalize()} − {b}  ·  {r.band}\n"
                     f"{int(r.n_edges)} edges, {int(r.n_nodes)} nodes  ·  "
                     f"FWER p={r.fwer_p:.4g}\nhigher in {higher}",
                     fontsize=9.5, color=INK)
    for ax in axes.ravel()[len(sig):]:
        ax.set_axis_off()
    handles = [Line2D([0], [0], color=WARM, lw=2.4),
               Line2D([0], [0], color=COOL, lw=2.4)]
    fig.legend(handles, ["higher in first emotion", "higher in second"],
               loc="lower center", ncol=2, frameon=False, fontsize=9,
               bbox_to_anchor=(.5, -.01))
    fig.suptitle(f"Surviving networks — {NICE[dataset]}, {A.measure.upper()}, "
                 f"{A.version}", fontsize=13, color=INK)
    fig.text(.5, .035, "Each line is one channel pair whose emotion difference "
             "passed the edge threshold and belongs to a component that beat the "
             "permutation null. Node size is that channel's edge count. "
             "Sensor space: adjacency partly reflects volume conduction.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .06, 1, .94))
    save(fig, f"nbs_network_{dataset}_{TAG}.png")


def nulls(dataset):
    """Observed component size against the permutation null."""
    comp, _ = load(dataset)
    if comp is None or comp.empty:
        return
    d = comp.sort_values("fwer_p").drop_duplicates(["contrast", "band", "direction"])
    d = d.head(12)
    if d.empty:
        return
    fig, ax = plt.subplots(figsize=(11, .46 * len(d) + 2.2))
    y = np.arange(len(d))[::-1]
    ax.barh(y, d.null_max_95, height=.62, color="#d7e2ec",
            label="null max component, 95th percentile", zorder=1)
    ax.barh(y, d.null_max_mean, height=.62, color="#b6c7d6",
            label="null max component, mean", zorder=2)
    sig = (d.fwer_p < .05).to_numpy()
    ax.scatter(d.n_edges[sig], y[sig], s=85, color="#0d6551", zorder=4,
               label="observed, FWER p<.05")
    ax.scatter(d.n_edges[~sig], y[~sig], s=75, facecolor="white",
               edgecolor=MUTED, linewidth=1.8, zorder=4, label="observed, n.s.")
    ax.set_yticks(y)
    ax.set_yticklabels([f"{r.contrast.replace('-',' − ')} · {r.band} · {r.direction}"
                        for _, r in d.iterrows()], fontsize=8.5, color=INK)
    ax.set_xlabel("component size (number of edges)", fontsize=9, color=MUTED)
    ax.tick_params(labelsize=8, colors=MUTED)
    ax.grid(axis="x", color="#ececec", linewidth=.8)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.set_title(f"Why these networks are significant — {NICE[dataset]}, "
                 f"{A.measure.upper()}", fontsize=12, color=INK)
    fig.text(.5, -.02, "A component counts as significant when it is larger than "
             "the largest component found in shuffled data. Bars show what chance "
             "produces; markers show what was observed.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout()
    save(fig, f"nbs_null_{dataset}_{TAG}.png")


def main():
    overview()
    for dataset in DS:
        networks(dataset)
        nulls(dataset)


if __name__ == "__main__":
    main()
