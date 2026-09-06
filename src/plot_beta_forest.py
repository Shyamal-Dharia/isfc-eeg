"""Beta-band emotional-minus-neutral contrast in every dataset, with a pooled estimate.

The per-dataset omnibus test asks whether emotion categories differ at all, and
is corrected across ten outcomes within each dataset. That is a harder question
than the one the paper asks, and it discards the evidence that matters most --
that the seven datasets agree. This plots the directional contrast with its
interval in each dataset and combines them with a random-effects meta-analysis.
"""

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm

ROOT = Path(__file__).resolve().parents[1]
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
LABEL = {"SEED_VII": "SEED-VII", "SEED_V": "SEED-V", "SEED_IV": "SEED-IV",
         "SEED": "SEED", "SEED-france": "SEED-FRA",
         "SEED-germany": "SEED-GER", "SEED_MYA": "SEED-MYA"}
INK, MUTED, RULE = "#1a1a1a", "#6b6b6b", "#d9d5d0"
WARM, COOL = "#96281b", "#1a4f82"


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--band", default="beta")
    return p.parse_args()


def random_effects(y, s):
    """DerSimonian--Laird pooled estimate, its interval and I^2."""
    w = 1 / s ** 2
    fixed = (w * y).sum() / w.sum()
    q = (w * (y - fixed) ** 2).sum()
    df = len(y) - 1
    tau2 = max(0.0, (q - df) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (s ** 2 + tau2)
    estimate = (wr * y).sum() / wr.sum()
    se = np.sqrt(1 / wr.sum())
    i2 = max(0.0, (q - df) / q) * 100 if q > 0 else 0.0
    return estimate, se, 2 * norm.sf(abs(estimate / se)), i2


def main():
    args = parse_args()
    frame = pd.read_csv(ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
                        / f"scalar_contrasts_{args.version}.csv")
    panels = [("ISC", "same-channel ISC", WARM),
              ("FC", "within-subject |FC|", COOL)]

    figure, axes = plt.subplots(1, 2, figsize=(10.4, 4.4), sharex=True,
                               gridspec_kw=dict(wspace=.07, left=.115,
                                                right=.985, top=.87, bottom=.16))
    for axis, (measure, title, colour) in zip(axes, panels):
        panel = (frame[(frame.measure == measure) & (frame.band == args.band)]
                 .set_index("dataset").loc[DATASETS])
        y = panel.estimate_z.to_numpy()
        s = panel.standard_error.to_numpy()
        estimate, se, p, i2 = random_effects(y, s)

        positions = np.arange(len(DATASETS))[::-1] + 1
        axis.axvline(0, color=RULE, linewidth=1.4, zorder=1)
        axis.hlines(positions, panel.ci_95_low, panel.ci_95_high,
                    color=colour, linewidth=2, zorder=2)
        axis.scatter(y, positions, s=np.clip(1 / s ** 2 / 900, 26, 150),
                     color=colour, zorder=3, edgecolor="white", linewidth=1.4)

        # pooled estimate as a diamond on its own row
        low, high = estimate - 1.96 * se, estimate + 1.96 * se
        axis.add_patch(plt.Polygon(
            [(low, 0), (estimate, .34), (high, 0), (estimate, -.34)],
            closed=True, facecolor=colour, edgecolor="white", linewidth=1.2,
            zorder=4))
        axis.axhline(.62, color=RULE, linewidth=1)

        axis.set_yticks(list(positions) + [0])
        axis.set_yticklabels(
            ([LABEL[d] for d in DATASETS] + ["pooled"]) if measure == "ISC"
            else [], fontsize=9.5, color=INK)
        for tick in axis.get_yticklabels():
            if tick.get_text() == "pooled":
                tick.set_fontweight("bold")
        axis.set_ylim(-.9, len(DATASETS) + .7)
        axis.tick_params(length=0, labelsize=9.5, colors=MUTED)
        axis.set_xlabel("emotional − neutral  (Fisher $z$)",
                        fontsize=9.5, color=MUTED)
        axis.set_title(title, fontsize=11, color=INK, pad=10)
        exponent = int(np.floor(np.log10(p)))
        axis.text(.5, -.155, f"pooled {estimate:+.3f} "
                            f"[{low:+.3f}, {high:+.3f}], "
                            f"$p = {p / 10 ** exponent:.1f}\\times10^{{{exponent}}}$, "
                            f"$I^2 = {i2:.0f}\\%$",
                  transform=axis.transAxes, ha="center", fontsize=9, color=INK)
        for side in ("top", "right", "left"):
            axis.spines[side].set_visible(False)
        axis.spines["bottom"].set_color(RULE)

    stem = ROOT / f"figures/{args.band}_forest_{args.version}"
    for suffix in (".png", ".pdf"):
        figure.savefig(f"{stem}{suffix}", dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {stem}.png / .pdf")


if __name__ == "__main__":
    main()
