"""One contrast, every dataset: channel-wise maps side by side.

`plot_channel_isc.py` fixes the dataset and varies the contrast. This does the
opposite, which is what a cross-dataset claim needs: fix the contrast, put the
datasets side by side, and show whether the same channels carry it everywhere.

The spatial contiguity check is unchanged. Volume conduction means a genuine
effect at one electrode should also appear at its neighbours, so each panel
reports the size of the largest surviving cluster and how many survivors are
isolated.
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

mne.set_log_level("ERROR")
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
OUT = C / "figures"
MONTAGE = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
INK, MUTED = "#1a1a1a", "#6b6b6b"
NEIGHBOUR_CM = 4.5
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
LABEL = {d: d.replace("_", "-") for d in DATASETS}
MEASURE_TITLE = {"isc": "same-channel ISC", "fc": "within-subject |FC|"}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--contrast", required=True,
                   help="e.g. happy-neutral, fear-neutral, emotion-neutral")
    p.add_argument("--measure", default="isc", choices=("isc", "fc"))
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
    return (d < threshold_cm) & (d > 0)


def clusters(mask, adj):
    idx = np.where(mask)[0]
    if idx.size == 0:
        return {}, 0
    sub = adj[np.ix_(idx, idx)]
    rows, cols = np.where(sub)
    if rows.size == 0:
        return {int(i): 1 for i in idx}, 1
    g = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(idx.size, idx.size))
    _, labels = connected_components(g, directed=False)
    sizes = {int(idx[i]): int((labels == labels[i]).sum()) for i in range(idx.size)}
    return sizes, max(sizes.values())


def load(dataset):
    path = (C / dataset / A.version / "channel_contrasts"
            / f"channel_contrasts_{A.band}.csv")
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    frame = frame[(frame.measure == A.measure) & (frame.contrast == A.contrast)]
    return frame if len(frame) else None


def main():
    info, names, xyz = montage_info()
    adj = adjacency(xyz)
    order = {n: i for i, n in enumerate(names)}

    panels = [(d, f) for d in DATASETS if (f := load(d)) is not None]
    if not panels:
        print(f"no dataset has {A.measure} {A.contrast} in {A.band}")
        return
    missing = [d for d in DATASETS if load(d) is None]

    # One scale across every panel, so the same colour means the same effect
    # size in every dataset.
    shared = max(float(np.abs(f.z_value).max()) for _, f in panels) or 1.0

    cols = min(4, len(panels))
    rows = int(np.ceil(len(panels) / cols))
    fig = plt.figure(figsize=(3.5 * cols + 1.1, 4.3 * rows))
    grid = fig.add_gridspec(rows, cols + 1, hspace=.46, wspace=.10,
                            width_ratios=[1] * cols + [0.07],
                            left=.04, right=.93,
                            top=.86 if rows > 1 else .78, bottom=.10)
    axes = np.array([[fig.add_subplot(grid[r, c]) for c in range(cols)]
                     for r in range(rows)])

    report = []
    for ax, (dataset, frame) in zip(axes.ravel(), panels):
        sub = frame.copy()
        sub["pos"] = sub.channel.map(order)
        sub = sub.dropna(subset=["pos"]).sort_values("pos")
        values = np.zeros(len(names))
        values[sub.pos.astype(int)] = sub.z_value.to_numpy()
        mask = np.zeros(len(names), bool)
        mask[sub.pos.astype(int)] = (sub.fdr_bh_p < A.alpha).to_numpy()
        sizes, largest = clusters(mask, adj)
        isolated = sum(1 for v in sizes.values() if v == 1)
        mne.viz.plot_topomap(
            values, info, axes=ax, show=False, cmap="RdBu_r",
            vlim=(-shared, shared), contours=4, sensors="k.",
            mask=mask, mask_params=dict(marker="o", markerfacecolor="none",
                                        markeredgecolor="k", linewidth=0,
                                        markersize=9, markeredgewidth=1.8))
        ax.set_title(f"{LABEL[dataset]}\n{int(mask.sum())} channels FDR<.05"
                     f"\nlargest cluster {largest}, isolated {isolated}",
                     fontsize=9.5, color=INK, pad=10)
        report.append({"dataset": dataset, "n_significant": int(mask.sum()),
                       "largest_cluster": largest, "n_isolated": isolated,
                       "channels": ";".join(sub[sub.fdr_bh_p < A.alpha].channel)})
    for ax in axes.ravel()[len(panels):]:
        ax.set_axis_off()

    bar_ax = fig.add_subplot(grid[:, -1])
    norm = matplotlib.colors.Normalize(vmin=-shared, vmax=shared)
    bar = fig.colorbar(matplotlib.cm.ScalarMappable(norm=norm, cmap="RdBu_r"),
                       cax=bar_ax)
    bar.set_label("contrast z value   (red: first term higher)",
                  fontsize=8.5, color=MUTED)
    bar.ax.tick_params(labelsize=8, colors=MUTED)

    a, b = A.contrast.split("-")
    heading = ("Emotional minus neutral" if a == "emotion"
               else f"{a.capitalize()} minus {b}")
    fig.suptitle(f"{heading} — {MEASURE_TITLE[A.measure]}, {A.band}",
                 fontsize=14, color=INK, y=.965 if rows > 1 else .95)
    note = ("One colour scale across every panel, so the same colour means the same "
            "effect size everywhere. Circled electrodes survive FDR across the 62 "
            "channels. A real effect forms a cluster; isolated survivors are more "
            "likely noise.")
    if missing:
        note += f"  Not shown: {', '.join(LABEL[d] for d in missing)} (contrast absent)."
    fig.text(.5, .022, note, ha="center", fontsize=8.5, color=MUTED)

    OUT.mkdir(parents=True, exist_ok=True)
    name = f"cross_dataset_{A.measure}_{A.contrast}_{A.band}_{A.version}.png"
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")
    print(pd.DataFrame(report)[["dataset", "n_significant",
                                "largest_cluster", "n_isolated"]].to_string(index=False))


if __name__ == "__main__":
    main()
