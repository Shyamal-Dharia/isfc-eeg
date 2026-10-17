"""Emotion-minus-neutral effect for three measures, every band and dataset.

`plot_full_picture.py` colours this grid by the Holm p-value, which compares
significance on a continuous ramp and hides the two things the result is about:
how large the effect is and which way it points. This encodes the pooled
emotional-minus-neutral contrast on a diverging scale with a neutral midpoint,
labels every cell with its contrast, and outlines the ones that survive
correction.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Rectangle
from scipy.stats import norm
from statsmodels.stats.multitest import multipletests

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-FRA",
         "SEED-germany": "SEED-GER", "SEED_MYA": "SEED-MYA"}
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
BANDS_IDX = ["effect", "holm"]
PANELS = [("ISC", "same-channel ISC"),
          ("ISFC", "cross-channel ISFC"),
          ("FC", "within-subject FC")]

INK, MUTED = "#1a1a1a", "#6b6b6b"
# Diverging: cool for emotion < neutral, warm for emotion > neutral, neutral
# grey at zero. Red-blue is the standard colour-vision-deficient-safe pair.
DIVERGING = LinearSegmentedColormap.from_list(
    "effect", ["#1a4f82", "#4a90c4", "#a8c8de", "#efedea",
               "#e6b0a4", "#c96b57", "#96281b"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--no-titles", action="store_true",
                   help="omit panel headings; identify panels in the caption")
    p.add_argument("--compare", default=None,
                   help="second pipeline to stack beneath, e.g. v3_iclabel")
    p.add_argument("--output", type=Path,
                   default=ROOT / "figures/emotion_effect_grid")
    return p.parse_args()


def collect(version):
    rows = []
    for dataset in DATASETS:
        base = C / dataset / version
        inter = pd.read_csv(base / "isfc_scalar_adjusted_means.csv")
        inter_omnibus = pd.read_csv(base / "isfc_scalar_omnibus.csv")
        within = pd.read_csv(base / "fc_scalar_adjusted_means.csv")
        within_omnibus = pd.read_csv(base / "fc_scalar_omnibus.csv")
        for band in BANDS:
            for measure, means, omnibus, metric in (
                ("ISC", inter, inter_omnibus, "same_channel_mean_z"),
                ("ISFC", inter, inter_omnibus, "cross_channel_mean_z"),
                ("FC", within, within_omnibus, None),
            ):
                m = means[means.band == band]
                o = omnibus[omnibus.band == band]
                if metric is not None:
                    m = m[m.metric == metric]
                    o = o[o.metric == metric]
                neutral = m[m.emotion == "neutral"].adjusted_mean_z.iloc[0]
                emotional = m[m.emotion != "neutral"].adjusted_mean_z.mean()
                rows.append({"dataset": dataset, "band": band,
                             "measure": measure,
                             "effect": float(emotional - neutral),
                             "holm": float(o.holm_p.iloc[0])})
    return pd.DataFrame(rows)


def random_effects(y, s):
    """DerSimonian--Laird pooled estimate and its two-sided p."""
    w = 1 / s ** 2
    fixed = (w * y).sum() / w.sum()
    q = (w * (y - fixed) ** 2).sum()
    df = len(y) - 1
    tau2 = max(0.0, (q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (s ** 2 + tau2)
    estimate = (wr * y).sum() / wr.sum()
    se = np.sqrt(1 / wr.sum())
    return estimate, 2 * norm.sf(abs(estimate / se))


def pooled_frame(version):
    """One meta-analytic estimate per measure and band, Holm-corrected within
    the same outcome families the per-dataset tests use."""
    path = C / f"scalar_contrasts_{version}.csv"
    if not path.exists():
        return None
    frame = pd.read_csv(path)
    rows = []
    for (measure, band), group in frame.groupby(["measure", "band"]):
        estimate, p = random_effects(group.estimate_z.to_numpy(),
                                     group.standard_error.to_numpy())
        rows.append({"measure": measure, "band": band,
                     "effect": estimate, "p": p})
    out = pd.DataFrame(rows)
    out["family"] = out.measure.map({"ISC": "inter", "ISFC": "inter",
                                     "FC": "within"})
    out["holm"] = np.nan
    for _, group in out.groupby("family"):
        out.loc[group.index, "holm"] = multipletests(group.p, method="holm")[1]
    return out


def label(axis, x, y, value, limit, corrected):
    """Print the contrast in a cell; the corrected ones carry the weight."""
    shade = abs(value) / limit
    # A contrast that rounds to zero has no direction, so it carries no sign.
    printed = (".000" if round(value, 3) == 0
               else f"{value:+.03f}".replace("0.", "."))
    axis.text(x, y, printed,
              ha="center", va="center", zorder=4,
              fontsize=10 if corrected else 8,
              fontweight="bold" if corrected else "normal",
              color="white" if shade > .55 else (INK if corrected else MUTED))


def draw_row(axes, frame, limit, show_titles, row_label=None, pooled=None,
             titles=True):
    for axis, (measure, title) in zip(axes, PANELS):
        panel = frame[frame.measure == measure]
        grid = panel.pivot(index="dataset", columns="band",
                           values="effect").reindex(DATASETS)[BANDS]
        holm = panel.pivot(index="dataset", columns="band",
                           values="holm").reindex(DATASETS)[BANDS]
        axis.imshow(grid.to_numpy(), cmap=DIVERGING, vmin=-limit, vmax=limit,
                    aspect="auto")
        for row in range(len(DATASETS)):
            for column in range(len(BANDS)):
                value = grid.iat[row, column]
                axis.add_patch(Rectangle(
                    (column - .5, row - .5), 1, 1, fill=False,
                    edgecolor="white", linewidth=2, zorder=2))
                corrected_cell = holm.iat[row, column] < .05
                if corrected_cell:
                    axis.add_patch(Rectangle(
                        (column - .42, row - .42), .84, .84, fill=False,
                        edgecolor=INK, linewidth=1.6, zorder=3))
                label(axis, column, row, value, limit, corrected_cell)
        if pooled is not None:
            strip = pooled[pooled.measure == measure].set_index("band")[BANDS_IDX]
            for column, band in enumerate(BANDS):
                value = float(strip.loc[band, "effect"])
                row = len(DATASETS) + .55
                axis.add_patch(Rectangle(
                    (column - .5, row - .40), 1, .80,
                    facecolor=DIVERGING((value + limit) / (2 * limit)),
                    edgecolor="white", linewidth=2, zorder=2))
                corrected_cell = float(strip.loc[band, "holm"]) < .05
                if corrected_cell:
                    axis.add_patch(Rectangle(
                        (column - .42, row - .33), .84, .66, fill=False,
                        edgecolor=INK, linewidth=1.6, zorder=3))
                label(axis, column, row, value, limit, corrected_cell)
            axis.set_ylim(len(DATASETS) + 1.15, -.6)

        corrected = int((panel.holm < .05).sum())
        if not titles:
            pass
        elif show_titles:
            axis.set_title(f"{title}\n{corrected} of 35 corrected",
                           fontsize=12.5, color=INK, pad=9)
        else:
            axis.set_title(f"{corrected} of 35 corrected",
                           fontsize=11, color=INK, pad=6)
        axis.set_xticks(range(len(BANDS)))
        axis.set_xticklabels(BANDS, fontsize=11.5, color=INK)
        ticks = list(range(len(DATASETS)))
        names = [LABEL[d] for d in DATASETS]
        if pooled is not None:
            ticks.append(len(DATASETS) + .55)
            names.append("pooled")
        axis.set_yticks(ticks)
        first = axis is axes[0]
        axis.set_yticklabels(names if first else [], fontsize=11.5, color=INK)
        if first and pooled is not None:
            axis.get_yticklabels()[-1].set_fontweight("bold")
        if first and row_label:
            axis.set_ylabel(row_label, fontsize=12.5, color=INK, labelpad=12)
        axis.tick_params(length=0)
        for spine in axis.spines.values():
            spine.set_visible(False)


def main():
    args = parse_args()
    frame = collect(args.version)
    if args.compare:
        other = collect(args.compare)
        limit = float(max(np.abs(frame.effect).max(), np.abs(other.effect).max()))
        figure, axes = plt.subplots(
            2, 3, figsize=(11.6, 7.8),
            gridspec_kw=dict(wspace=.10, hspace=.30, left=.135, right=.995,
                             top=.93, bottom=.11))
        draw_row(axes[0], frame, limit, True, f"{args.version}  (primary)")
        draw_row(axes[1], other, limit, False, args.compare)
    else:
        limit = float(np.abs(frame.effect).max())
        figure, axes = plt.subplots(
            1, 3, figsize=(11.6, 4.2),
            gridspec_kw=dict(wspace=.10, left=.105, right=.995,
                             top=.97 if args.no_titles else .88, bottom=.19))
        draw_row(axes, frame, limit, True, pooled=pooled_frame(args.version),
                 titles=not args.no_titles)

    bar_axis = figure.add_axes([.355, .075, .29, .028] if not args.compare else [.355, .042, .29, .016])
    figure.colorbar(
        plt.cm.ScalarMappable(cmap=DIVERGING,
                              norm=plt.Normalize(-limit, limit)),
        cax=bar_axis, orientation="horizontal")
    bar_axis.set_xlabel("emotional − neutral  (Fisher $z$)",
                        fontsize=11, color=INK, labelpad=5)
    bar_axis.set_xticks([-.10, -.05, 0, .05, .10])
    bar_axis.set_xticklabels(["−.10", "−.05", "0", "+.05", "+.10"])
    bar_axis.tick_params(labelsize=10, colors=INK, length=2)
    for spine in bar_axis.spines.values():
        spine.set_visible(False)
    # Poles named in words, so direction does not rest on colour alone.
    bar_axis.text(-.06, .5, "lower than neutral", transform=bar_axis.transAxes,
                  ha="right", va="center", fontsize=11, color=INK)
    bar_axis.text(1.06, .5, "higher than neutral", transform=bar_axis.transAxes,
                  ha="left", va="center", fontsize=11, color=INK)

    stem = (f"{args.output}_{args.version}"
            + (f"_vs_{args.compare}" if args.compare else "")
            + ("_plain" if args.no_titles else ""))
    for suffix in (".png", ".pdf"):
        figure.savefig(stem + suffix, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")
    print(f"colour limit ±{limit:.3f}")


if __name__ == "__main__":
    main()
