"""Channel-wise ISC contrast maps, with a spatial contiguity check.

Volume conduction means a genuine effect at one electrode should also appear at
its neighbours. A surviving channel with no surviving neighbour is more likely
noise than signal, so every map is accompanied by the size of the spatial
cluster each surviving channel belongs to.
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
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS

mne.set_log_level("ERROR")
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
OUT = C / "figures"
MONTAGE = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
INK, MUTED = "#1a1a1a", "#6b6b6b"
NEIGHBOUR_CM = 4.5      # scalp distance counted as adjacent


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="SEED_VII")
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--band", default="beta")
    p.add_argument("--alpha", type=float, default=0.05)
    return p.parse_args()


A = parse_args()


def montage_info():
    m = mne.channels.read_custom_montage(MONTAGE)
    names = list(m.get_positions()["ch_pos"].keys())
    info = mne.create_info(names, 1.0, "eeg")
    info.set_montage(m)
    xyz = np.array([m.get_positions()["ch_pos"][n] for n in names])
    return info, names, xyz


def adjacency(xyz, threshold_cm=NEIGHBOUR_CM):
    d = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1) * 100
    a = (d < threshold_cm) & (d > 0)
    return a


def clusters(mask, adj):
    """Size of the connected cluster each surviving channel belongs to."""
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {}, 0
    sub = adj[np.ix_(idx, idx)]
    rows, cols = np.where(sub)
    if rows.size == 0:
        return {int(i): 1 for i in idx}, 1
    g = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(idx.size, idx.size))
    n, labels = connected_components(g, directed=False)
    sizes = {int(idx[i]): int((labels == labels[i]).sum()) for i in range(idx.size)}
    return sizes, max(sizes.values())


def main():
    src = C / A.dataset / A.version / "channel_isc"
    frame = pd.read_csv(src / "channel_isc_contrasts.csv")
    frame = frame[frame.band == A.band]
    if frame.empty:
        print(f"no {A.band} results for {A.dataset}")
        return
    info, names, xyz = montage_info()
    adj = adjacency(xyz)
    order = {n: i for i, n in enumerate(names)}

    contrasts = sorted(frame.contrast.unique())
    keep = []
    for contrast in contrasts:
        sub = frame[frame.contrast == contrast]
        if (sub.fdr_bh_p < A.alpha).any():
            keep.append(contrast)
    if not keep:
        keep = sorted(frame.groupby("contrast").fdr_bh_p.min().nsmallest(6).index)
        print("  no contrast survived FDR; showing the six smallest")

    cols = min(4, len(keep))
    rows = int(np.ceil(len(keep) / cols))
    # Explicit gridspec rather than tight_layout: the three-line panel titles
    # collide with the map above them when matplotlib packs the rows itself.
    fig = plt.figure(figsize=(3.6 * cols + 1.1, 4.5 * rows))
    grid = fig.add_gridspec(rows, cols + 1, hspace=.52, wspace=.10,
                            width_ratios=[1] * cols + [0.07],
                            left=.04, right=.93,
                            top=.90 if rows > 1 else .82,
                            bottom=.09)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(cols)]
                     for r in range(rows)])
    # A single scale across every panel: without it, identical colours in two
    # panels would mean different effect sizes.
    shared = 0.0
    for contrast in keep:
        sub = frame[frame.contrast == contrast]
        shared = max(shared, float(np.abs(sub.z_value).max()))
    shared = shared or 1.0
    report = []
    for ax, contrast in zip(axes.ravel(), keep):
        sub = frame[frame.contrast == contrast].copy()
        sub["pos"] = sub.channel.map(order)
        sub = sub.dropna(subset=["pos"]).sort_values("pos")
        values = np.zeros(len(names))
        values[sub.pos.astype(int)] = sub.z_value.to_numpy()
        mask = np.zeros(len(names), bool)
        mask[sub.pos.astype(int)] = (sub.fdr_bh_p < A.alpha).to_numpy()
        sizes, largest = clusters(mask, adj)
        isolated = sum(1 for v in sizes.values() if v == 1)
        im, _ = mne.viz.plot_topomap(
            values, info, axes=ax, show=False, cmap="RdBu_r",
            vlim=(-shared, shared), contours=4, sensors="k.",
            mask=mask, mask_params=dict(marker="o", markerfacecolor="none",
                                        markeredgecolor="k", linewidth=0,
                                        markersize=9, markeredgewidth=1.8))
        a, b = contrast.split("-")
        ax.set_title(f"{a.capitalize()} − {b}\n{int(mask.sum())} channels FDR<.05"
                     f"\nlargest cluster {largest}, isolated {isolated}",
                     fontsize=9, color=INK, pad=11)
        report.append({"contrast": contrast, "band": A.band,
                       "n_significant": int(mask.sum()),
                       "largest_cluster": largest, "n_isolated": isolated,
                       "channels": ";".join(sub[sub.fdr_bh_p < A.alpha].channel)})
    for ax in axes.ravel()[len(keep):]:
        ax.set_axis_off()
    bar_ax = fig.add_subplot(grid[:, -1])
    bar = fig.colorbar(im, cax=bar_ax)
    bar.set_label("contrast z value   (red: first emotion higher)",
                  fontsize=9, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)
    bar.outline.set_edgecolor("#cccccc")
    fig.suptitle(f"Channel-wise ISC contrasts — {A.dataset.replace('_','-')}, "
                 f"{A.band}", fontsize=13, color=INK, y=.965)
    fig.text(.5, .028, "One colour scale across every panel, so the same colour means "
             "the same effect size everywhere. Red: the first emotion has higher "
             "synchrony; blue: the second does. Circled electrodes survive FDR across "
             "the 62 channels. A real effect forms a cluster; isolated survivors are "
             "more likely noise.", ha="center", fontsize=8, color=MUTED)
    OUT.mkdir(parents=True, exist_ok=True)
    name = f"channel_isc_{A.dataset}_{A.band}_{A.version}.png"
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")
    r = pd.DataFrame(report)
    r.to_csv(src / f"channel_isc_clusters_{A.band}.csv", index=False)
    print(r[["contrast", "n_significant", "largest_cluster", "n_isolated"]]
          .to_string(index=False))


if __name__ == "__main__":
    main()
