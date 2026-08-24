"""Figure for the felt-intensity analysis: what predicts synchrony, and what does not."""

import os
from pathlib import Path

os.environ.setdefault("DATASET", "SEED_VII")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SRC = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/SEED_VII/intensity_isc")
OUT = ROOT / "derivatives/connectivity/SEED_VII/intensity_isc"
BANDS = ["delta", "theta", "alpha", "beta", "gamma"]
INK, MUTED = "#1a1a1a", "#6b6b6b"
CLIP, PERSON = "#9a9a9a", "#2166ac"
HIT = "#0d6551"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    coef = pd.read_csv(SRC / "intensity_isc.csv")
    obs = pd.read_csv(SRC / "intensity_isc_observations.csv")
    beta = obs[(obs.band == "beta") & (obs.metric == "same_channel_mean_z")].copy()
    beta["clip_mean"] = beta.groupby("stimulus_id")["intensity"].transform("mean")
    beta["deviation"] = beta["intensity"] - beta["clip_mean"]

    fig = plt.figure(figsize=(14.5, 4.6))
    grid = fig.add_gridspec(1, 3, width_ratios=[1, 1.25, 1], wspace=.32,
                            left=.055, right=.985, top=.80, bottom=.16)

    # --- A: what the two numbers mean, using one real clip -------------------
    ax = fig.add_subplot(grid[0, 0])
    example = beta[beta.stimulus_id == beta.stimulus_id.value_counts().index[0]]
    order = example.sort_values("intensity").reset_index(drop=True)
    y = np.arange(len(order))
    mean = order["intensity"].mean()
    ax.axvline(mean, color=CLIP, linewidth=2.5, zorder=1)
    for i, r in order.iterrows():
        ax.plot([mean, r.intensity], [i, i], color=PERSON, linewidth=1.4,
                alpha=.55, zorder=2)
    ax.scatter(order["intensity"], y, s=34, color=PERSON, zorder=3)
    ax.text(mean, len(order) + .9, "what everyone\nagreed about this clip",
            ha="center", va="bottom", fontsize=8.5, color=MUTED)
    ax.annotate("one viewer's\ndeviation", xy=(order["intensity"].iloc[-1], y[-1]),
                xytext=(-6, -34), textcoords="offset points", fontsize=8.5,
                color=PERSON, ha="right",
                arrowprops=dict(arrowstyle="->", color=PERSON, lw=1.2))
    ax.set_yticks([]); ax.set_xlabel("rated intensity (0–100)", fontsize=9, color=MUTED)
    ax.set_title("A · One clip, twenty viewers", fontsize=10.5, color=INK, loc="left")
    ax.set_ylim(-1.5, len(order) + 4)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(labelsize=8, colors=MUTED)

    # --- B: coefficients ------------------------------------------------------
    ax = fig.add_subplot(grid[0, 1])
    sub = coef[coef.metric == "same_channel_mean_z"].set_index("band").loc[BANDS]
    y = np.arange(len(BANDS))[::-1]
    for off, term, colour, label in ((.17, "clip", CLIP, "the clip (agreed)"),
                                     (-.17, "person", PERSON, "the viewer (deviation)")):
        b = sub[f"{term}_beta"].to_numpy(); se = sub[f"{term}_se"].to_numpy()
        holm = sub[f"{term}_holm"].to_numpy()
        ax.hlines(y + off, b - 1.96 * se, b + 1.96 * se, color=colour, linewidth=2.2)
        sig = holm < .05
        ax.scatter(b[~sig], (y + off)[~sig], s=52, facecolor="white",
                   edgecolor=colour, linewidth=2, zorder=3, label=label)
        if sig.any():
            ax.scatter(b[sig], (y + off)[sig], s=76, color=HIT, zorder=4)
    ax.axvline(0, color="#bbbbbb", linewidth=1.2, zorder=0)
    ax.set_yticks(y); ax.set_yticklabels(BANDS, fontsize=9, color=INK)
    ax.set_xlabel("effect on beta synchrony per 1 SD of rating", fontsize=9, color=MUTED)
    ax.set_title("B · Only the viewer's own feeling matters, and only in beta",
                 fontsize=10.5, color=INK, loc="left")
    ax.legend(frameon=False, fontsize=8.5, loc="lower right")
    ax.grid(axis="x", color="#eeeeee", linewidth=.8); ax.set_axisbelow(True)
    for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc"); ax.tick_params(labelsize=8, colors=MUTED)
    ax.text(.02, .05, "filled green = survives correction", transform=ax.transAxes,
            fontsize=8, color=HIT)

    # --- C: the relationship itself ------------------------------------------
    ax = fig.add_subplot(grid[0, 2])
    q = pd.qcut(beta["deviation"], 5, labels=False)
    g = beta.groupby(q).agg(
        dev=("deviation", "mean"), val=("value", "mean"),
        sd=("value", "std"), n=("value", "size"))
    g["stderr"] = g["sd"] / np.sqrt(g["n"])
    ax.errorbar(g.dev, g.val, yerr=1.96 * g["stderr"], fmt="o", color=PERSON,
                markersize=9, linewidth=2, capsize=4, zorder=3)
    z = np.polyfit(beta["deviation"], beta["value"], 1)
    xs = np.linspace(g.dev.min(), g.dev.max(), 50)
    ax.plot(xs, np.polyval(z, xs), color=PERSON, linewidth=1.4, alpha=.45, zorder=2)
    ax.axvline(0, color="#bbbbbb", linewidth=1.2, zorder=0)
    ax.set_xlabel("felt it less than others  →  felt it more", fontsize=9, color=MUTED)
    ax.set_ylabel("beta synchrony with the group", fontsize=9, color=MUTED)
    ax.set_title("C · Feeling it more goes with being more in sync",
                 fontsize=10.5, color=INK, loc="left")
    ax.grid(color="#eeeeee", linewidth=.8); ax.set_axisbelow(True)
    for sp in ("top", "right"): ax.spines[sp].set_visible(False)
    for sp in ("left", "bottom"): ax.spines[sp].set_color("#cccccc")
    ax.tick_params(labelsize=8, colors=MUTED)

    fig.suptitle("Does how strongly you felt a film predict how in step your brain was "
                 "with everyone else?", fontsize=13, color=INK, y=.955)
    fig.text(.5, .035,
             "SEED-VII, 20 participants, 72 emotional clips, 1,428 viewings. Emotion "
             "category, session and clip length are already in the model, so these are "
             "effects on top of which emotion the clip was. Quintiles in panel C are "
             "descriptive; the test is the mixed model in panel B.",
             ha="center", fontsize=8, color=MUTED)
    fig.savefig(OUT / "intensity_isc.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / 'intensity_isc.png'}")


if __name__ == "__main__":
    main()
