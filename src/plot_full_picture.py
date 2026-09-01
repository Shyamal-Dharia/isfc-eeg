"""ISC / |ISFC| / FC summary across datasets, bands and preprocessing variants."""

import os
from pathlib import Path
import sys

os.environ.setdefault("DATASET", "SEED_VII")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, BoundaryNorm
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
COMPARISON = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
OUTPUT = COMPARISON / "figures"
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED", "SEED-france", "SEED-germany",
      "SEED_MYA"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-france", "SEED-germany": "SEED-germany",
         "SEED_MYA": "SEED-MYA"}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
MEASURES = [
    ("same-channel ISC", "isfc_scalar_omnibus.csv", "same_channel_mean_z"),
    ("cross-channel |ISFC|", "isfc_scalar_omnibus.csv", "cross_channel_mean_abs_z"),
    ("within-subject |FC|", "fc_scalar_omnibus.csv", "within_subject_mean_abs_z"),
]
ALL_VERSIONS = [("v2", "v2  (FastICA + thresholds)"),
                ("v3_iclabel", "v3  (Infomax + ICLabel)"),
                ("v4", "v4  (full-length fit + ASR 20)")]
INK, MUTED = "#1a1a1a", "#6b6b6b"


def holm(dataset, version, filename, metric):
    path = COMPARISON / dataset / version / filename
    if not path.exists():
        return {}
    frame = pd.read_csv(path)
    frame = frame[frame.metric == metric]
    return {r.band: float(r.holm_p) for _, r in frame.iterrows()}


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", default=None,
                        help="restrict to one preprocessing variant")
    cli = parser.parse_args()
    global VERSIONS, OUTPUT_NAME
    VERSIONS = ([(v, l) for v, l in ALL_VERSIONS if v == cli.only]
                if cli.only else ALL_VERSIONS)
    OUTPUT_NAME = (f"full_picture_summary_{cli.only}.png" if cli.only
                   else "full_picture_summary.png")

    # Significance bands rather than a continuous ramp: the reader needs to see
    # which cells cross correction, not to compare p values by eye.
    edges = [0, .001, .01, .05, .2, 1.0]
    colours = ["#08306b", "#2171b5", "#6baed6", "#d9d9d9", "#f7f7f7"]
    cmap = LinearSegmentedColormap.from_list("sig", colours, N=len(colours))
    norm = BoundaryNorm(edges, cmap.N)

    fig, axes = plt.subplots(
        len(MEASURES), len(VERSIONS),
        figsize=(6.6 * len(VERSIONS) + 1.2, 2.6 * len(MEASURES)),
        squeeze=False,
    )
    for row, (mlabel, fname, metric) in enumerate(MEASURES):
        for col, (version, vlabel) in enumerate(VERSIONS):
            ax = axes[row][col]
            grid = np.full((len(DATASETS), len(BANDS)), np.nan)
            for i, ds in enumerate(DATASETS):
                vals = holm(ds, version, fname, metric)
                for j, b in enumerate(BANDS):
                    if b in vals:
                        grid[i, j] = vals[b]
            ax.imshow(grid, cmap=cmap, norm=norm, aspect="auto")
            for i in range(len(DATASETS)):
                for j in range(len(BANDS)):
                    v = grid[i, j]
                    if np.isnan(v):
                        continue
                    txt = "n/s" if v >= .05 else (f"{v:.1g}" if v >= .001 else f"{v:.0e}")
                    ax.text(j, i, txt, ha="center", va="center", fontsize=7.5,
                            color="white" if v < .01 else INK,
                            fontweight="bold" if v < .05 else "normal")
            ax.set_xticks(range(len(BANDS)))
            ax.set_xticklabels(BANDS, fontsize=8.5, color=INK)
            ax.set_yticks(range(len(DATASETS)))
            ax.set_yticklabels([LABEL[d] for d in DATASETS] if col == 0 else [],
                               fontsize=8.5, color=INK)
            ax.set_xticks(np.arange(-.5, len(BANDS), 1), minor=True)
            ax.set_yticks(np.arange(-.5, len(DATASETS), 1), minor=True)
            ax.grid(which="minor", color="white", linewidth=1.5)
            ax.tick_params(which="both", length=0)
            for sp in ax.spines.values():
                sp.set_visible(False)
            n = int((grid < .05).sum())
            total = len(DATASETS) * len(BANDS)
            title = (f"{n} of {total} bands x datasets reached significance"
                     if len(VERSIONS) == 1 else f"{vlabel}   —   {n}/{total} corrected")
            ax.set_title(title, fontsize=9.5, color=MUTED)
            if col == 0:
                ax.text(-0.42, 0.5, mlabel, transform=ax.transAxes, rotation=90,
                        ha="center", va="center", fontsize=11, color=INK,
                        fontweight="bold")
    fig.suptitle("Emotion effects across three connectivity measures",
                 fontsize=14, color=INK, y=0.995)
    fig.text(0.5, 0.012,
             "Holm-corrected omnibus p per band. ISC and |ISFC| share a 10-outcome "
             "family; FC is corrected within its own 5-outcome family. "
             "Bold = survives correction.",
             ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0.03, 0.03, 1, 0.97))
    OUTPUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUTPUT / OUTPUT_NAME, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUTPUT / OUTPUT_NAME}")


if __name__ == "__main__":
    main()
