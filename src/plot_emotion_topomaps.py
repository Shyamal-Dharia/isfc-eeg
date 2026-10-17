"""Per-emotion scalp maps of the channel-level value, one row per dataset.

`plot_beta_isc_cross_dataset.py` draws this for the three discrete-emotion
datasets only. This covers all seven and any of the three channel-level
quantities, so the valence datasets can be seen alongside the discrete ones.

These maps are descriptive. The statistics are whole-scalp; nothing here is an
electrode-wise test, and no electrode is marked as significant. Each row carries
its own colour scale, because datasets differ in overall level.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np
import pandas as pd
from statsmodels.stats.multitest import multipletests
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
MONTAGE = ROOT / "data/SEED_VII/src/channel_62_pos.locs"
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-FRA",
         "SEED-germany": "SEED-GER", "SEED_MYA": "SEED-MYA"}
VALENCE = {"SEED", "SEED-france", "SEED-germany", "SEED_MYA"}
VALENCE_NAME = {"happy": "Positive", "sad": "Negative", "neutral": "Neutral"}
INK, MUTED = "#1a1a1a", "#6b6b6b"
# These panels show absolute level, not a signed contrast, so the ramp is
# sequential and perceptually uniform: equal steps in value read as equal steps
# in colour. Magma over viridis because its dark low end lets the neutral column
# read as a baseline rather than as a value, and white rings hold at both ends.
RAMP = "magma"
# key in the cache, the omnibus file and metric that gates it, and a title
MEASURES = {
    "isc": ("emotion_channel_z", "isfc_scalar_omnibus.csv",
            "same_channel_mean_z", "same-channel ISC", RAMP),
    "isfc": ("isfc_node_strength_z", "isfc_scalar_omnibus.csv",
             "cross_channel_mean_z", "cross-channel ISFC node strength",
             RAMP),
    "fc": ("fc_node_strength_z", "fc_scalar_omnibus.csv",
           None, "within-subject FC node strength", RAMP),
}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
# a fixed column order, so a category occupies the same column in every row;
# fear, sad and happy are the three the discrete datasets share
COLUMNS = ["neutral", "happy", "sad", "fear", "disgust", "anger", "surprise"]
NEIGHBOUR_CM = 4.5


def adjacency(xyz):
    distance = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=-1) * 100
    return (distance < NEIGHBOUR_CM) & (distance > 0)


def clustered(mask, adj):
    """Drop survivors with no significant neighbour, as in the localisation maps."""
    index = np.flatnonzero(mask)
    if index.size == 0:
        return mask
    sub = adj[np.ix_(index, index)]
    rows, cols = np.where(sub)
    if rows.size == 0:
        return np.zeros_like(mask)
    graph = coo_matrix((np.ones(rows.size), (rows, cols)),
                       shape=(index.size, index.size))
    _, labels = connected_components(graph, directed=False)
    keep = np.zeros_like(mask)
    for position, label in enumerate(labels):
        if (labels == label).sum() > 1:
            keep[index[position]] = True
    return keep


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--band", default="beta")
    p.add_argument("--measure", choices=sorted(MEASURES), default="isc")
    p.add_argument("--cmap", default=None, help="override the colour ramp")
    p.add_argument("--significant-only", action="store_true",
                   help="keep only datasets whose whole-scalp omnibus survives "
                        "Holm correction, in the usual order. The omnibus is "
                        "the confirmatory test, so the electrode rings localise "
                        "an effect inside a dataset that already passed it")
    p.add_argument("--correction", choices=("fdr", "holm"), default="fdr",
                   help="control across the 62 channels. FDR is primary, as in "
                        "Methods: neighbouring electrodes are near-duplicate "
                        "tests through volume conduction, so family-wise "
                        "control over them is severely conservative, and the "
                        "neighbour rule already removes scattered survivors")
    return p.parse_args()


def category(emotion, dataset):
    if dataset in VALENCE:
        return VALENCE_NAME.get(emotion, emotion.capitalize())
    return emotion.capitalize()


def main():
    args = parse_args()
    mne.set_log_level("ERROR")
    key, omnibus_file, metric, title, ramp = MEASURES[args.measure]
    ramp = args.cmap or ramp
    band_index = BANDS.index(args.band)

    montage = mne.channels.read_custom_montage(MONTAGE)
    names = list(montage.get_positions()["ch_pos"])
    info = mne.create_info(names, 1.0, "eeg")
    info.set_montage(montage)

    loaded = []
    for dataset in DATASETS:
        with np.load(C / dataset / args.version / "extracted_outcomes.npz",
                     allow_pickle=True) as cache:
            emotions = [str(e) for e in cache["emotions"]]
            values = cache[key][:, band_index, :]
        omnibus = pd.read_csv(C / dataset / args.version / omnibus_file)
        omnibus = omnibus[omnibus.band == args.band]
        if metric is not None:
            omnibus = omnibus[omnibus.metric == metric]
        # place each category in its fixed column; absent ones stay blank
        slots = [emotions.index(e) if e in emotions else None for e in COLUMNS]
        contrasts = {}
        path = (C / dataset / args.version / "channel_contrasts"
                / f"channel_contrasts_{args.band}.csv")
        if args.measure in ("isc", "isfc", "fc") and path.exists():
            frame = pd.read_csv(path)
            frame = frame[frame.measure == args.measure]
            for emotion in emotions:
                if emotion == "neutral":
                    continue
                rows = frame[frame.contrast == f"{emotion}-neutral"]
                if not len(rows):
                    continue
                if args.correction == "holm":
                    # the stored column is FDR; Holm is recomputed from the
                    # same p-values so the channel maps match the correction
                    # used for the whole-scalp tests
                    adjusted = multipletests(rows.p_value, method="holm")[1]
                else:
                    adjusted = rows.fdr_bh_p.to_numpy()
                contrasts[emotion] = dict(zip(rows.channel, adjusted < .05))
        loaded.append((dataset, emotions, slots, values,
                       float(omnibus.holm_p.iloc[0]), contrasts))

    if args.significant_only:
        loaded = [entry for entry in loaded if entry[4] < .05]
        if not loaded:
            raise SystemExit(f"no dataset survives the omnibus for "
                             f"{args.measure} in {args.band}")
    # every measure keeps the full column set even when no retained dataset uses
    # the later ones, so the three figures come out the same width and one head
    # is the same size as the next once they are placed side by side
    columns = len(COLUMNS)
    # panels sized so the heads carry most of the canvas: the whitespace, not
    # the figure size, is what shrinks them once this is set to \textwidth
    width, height = 2.15 * columns + 1.5, 2.05 * len(loaded)
    figure, axes = plt.subplots(
        len(loaded), columns, figsize=(width, height), squeeze=False,
        gridspec_kw=dict(wspace=.02, hspace=.17,
                         left=1.57 / width, right=1 - 1.24 / width,
                         top=1 - .40 / height, bottom=.12 / height))

    adj = adjacency(np.array([montage.get_positions()["ch_pos"][n]
                              for n in names]))
    for row, (dataset, emotions, slots, values, holm, contrasts) in enumerate(loaded):
        present = [s for s in slots if s is not None]
        limit = (float(values[present].min()), float(values[present].max()))
        for column, slot in enumerate(slots):
            axis = axes[row][column]
            if slot is None:
                axis.axis("off")
                continue
            emotion = emotions[slot]
            mask = np.zeros(len(names), bool)
            if emotion in contrasts:
                flags = contrasts[emotion]
                mask = np.array([bool(flags.get(n, False)) for n in names])
                mask = clustered(mask, adj)
            mne.viz.plot_topomap(
                values[slot], info, axes=axis, show=False, cmap=ramp,
                vlim=limit, contours=4, sensors="k.", mask=mask,
                # a semi-transparent ring: it reads over both ends of the
                # colour map without hiding the value underneath it
                mask_params=dict(marker="o", markerfacecolor="none",
                                 markeredgecolor=(1, 1, 1, .80), linewidth=0,
                                 markersize=7.5, markeredgewidth=1.6))
            axis.set_title(category(emotion, dataset), fontsize=12.5, color=INK,
                           fontweight="bold" if emotion == "neutral"
                           else "normal", pad=4)
        box = axes[row][0].get_position()
        shown = (f"Holm $p$ = {holm:.3f}" if holm >= .001
                 else "Holm $p$ < 0.001")
        figure.text(.17 / width, box.y0 + box.height / 2,
                    f"{LABEL[dataset]}\n{shown}", fontsize=12,
                    color=INK, ha="left", va="center", fontweight="bold")
        bar = figure.add_axes([1 - .91 / width, box.y0 + .012,
                               .33 / width, box.height - .024])
        figure.colorbar(plt.cm.ScalarMappable(
            cmap=ramp, norm=plt.Normalize(*limit)), cax=bar)
        bar.tick_params(labelsize=11, colors=INK, length=3, pad=2)

    stem = (ROOT / f"figures/{args.band}_{args.measure}_emotion_maps"
            f"{'_' + args.cmap if args.cmap else ''}"
            f"{'_holm' if args.correction == 'holm' else ''}"
            f"{'_significant' if args.significant_only else ''}_{args.version}")
    for suffix in (".png", ".pdf"):
        figure.savefig(f"{stem}{suffix}", dpi=300)
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")


if __name__ == "__main__":
    main()
