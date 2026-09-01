"""Emotion moves between-person synchrony and within-person connectivity in
opposite directions. Two views: the orderings themselves, and the summary."""

import os
from pathlib import Path

os.environ.setdefault("DATASET", "SEED_VII")
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
C = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
OUT = C / "figures"
# Preprocessing variant to read; the figure names carry it when it is not v3.
VERSION = os.environ.get("VERSION", "v3_iclabel")
SUFFIX = "" if VERSION == "v3_iclabel" else f"_{VERSION}"
DS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED", "SEED-france", "SEED-germany",
      "SEED_MYA"]
NICE = {d: d.replace("_", "-") for d in DS}
INK, MUTED = "#1a1a1a", "#6b6b6b"
ISC_C, FC_C = "#1d6f42", "#8c3d6b"          # between-person, within-person
NEUTRAL_EDGE = "#1a1a1a"


def load(dataset, kind, band):
    f = C / dataset / VERSION / (
        "isfc_scalar_adjusted_means.csv" if kind == "isc"
        else "fc_scalar_adjusted_means.csv")
    metric = "same_channel_mean_z" if kind == "isc" else "within_subject_mean_abs_z"
    if not f.exists():
        return None
    d = pd.read_csv(f)
    d = d[(d.band == band) & (d.metric == metric)]
    return d if len(d) else None


def omnibus(dataset, kind, band):
    f = C / dataset / VERSION / (
        "isfc_scalar_omnibus.csv" if kind == "isc" else "fc_scalar_omnibus.csv")
    metric = "same_channel_mean_z" if kind == "isc" else "within_subject_mean_abs_z"
    d = pd.read_csv(f)
    d = d[(d.band == band) & (d.metric == metric)]
    return float(d.holm_p.iloc[0]) if len(d) else np.nan


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    name = name.replace(".png", f"{SUFFIX}.png")
    fig.savefig(OUT / name, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}")


def orderings(band="beta"):
    """Left: between-person synchrony. Right: within-person connectivity."""
    show = [d for d in DS if load(d, "isc", band) is not None]
    fig, axes = plt.subplots(len(show), 2, figsize=(11.5, 2.05 * len(show)),
                             squeeze=False)
    for row, dataset in enumerate(show):
        for col, (kind, colour, title) in enumerate(
                (("isc", ISC_C, "between people (ISC)"),
                 ("fc", FC_C, "within a person (FC)"))):
            ax = axes[row][col]
            d = load(dataset, kind, band)
            if d is None:
                ax.set_axis_off(); continue
            d = d.sort_values("adjusted_mean_z")
            y = np.arange(len(d))
            for i, (_, r) in enumerate(d.iterrows()):
                neutral = r.emotion == "neutral"
                ax.plot([r.ci_95_low_z, r.ci_95_high_z], [i, i], color=colour,
                        linewidth=2, solid_capstyle="round", zorder=2, alpha=.85)
                ax.plot(r.adjusted_mean_z, i, marker="o", markersize=8,
                        markerfacecolor="white" if neutral else colour,
                        markeredgecolor=NEUTRAL_EDGE if neutral else colour,
                        markeredgewidth=2 if neutral else 1.5, zorder=3)
            ax.set_yticks(y)
            ax.set_yticklabels([e.capitalize() for e in d.emotion], fontsize=8.5,
                               color=INK)
            for lab, e in zip(ax.get_yticklabels(), d.emotion):
                if e == "neutral": lab.set_fontweight("bold")
            p = omnibus(dataset, kind, band)
            mark = "" if np.isnan(p) or p >= .05 else "  ✓"
            ax.set_title(f"{title}   Holm p={p:.3g}{mark}" if row == 0 else
                         f"Holm p={p:.3g}{mark}", fontsize=9, color=MUTED, loc="left")
            ax.grid(axis="x", color="#efefef", linewidth=.8); ax.set_axisbelow(True)
            for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
            ax.spines["bottom"].set_color("#cccccc")
            ax.tick_params(labelsize=7.5, colors=MUTED); ax.tick_params(axis="y", length=0)
            ax.margins(y=.16)
            if col == 0:
                ax.text(-0.42, .5, NICE[dataset], transform=ax.transAxes,
                        ha="center", va="center", fontsize=10, color=INK,
                        fontweight="bold", rotation=90)
    fig.suptitle(f"Where neutral sits, in {band} — the two measures disagree",
                 fontsize=13, color=INK, y=.985)
    fig.text(.5, .003, "Open circle with a dark ring is neutral. On the left it sits at "
             "the bottom: emotional films synchronise viewers. On the right it sits at "
             "the top: emotional films reduce connectivity inside a single brain. "
             "Bars are 95% confidence intervals.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(.03, .03, 1, .96))
    save(fig, f"isc_vs_fc_orderings_{band}.png")


def summary():
    """Emotional minus neutral, per dataset, for both measures and two bands."""
    panels = [("beta", "isc", ISC_C, "between people (ISC), beta"),
              ("beta", "fc", FC_C, "within a person (FC), beta"),
              ("alpha", "fc", FC_C, "within a person (FC), alpha")]
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.3), sharey=True)
    for ax, (band, kind, colour, title) in zip(axes, panels):
        labels, values, sig = [], [], []
        for dataset in DS:
            d = load(dataset, kind, band)
            if d is None or "neutral" not in set(d.emotion):
                continue
            neutral = float(d[d.emotion == "neutral"].adjusted_mean_z.iloc[0])
            emotional = float(d[d.emotion != "neutral"].adjusted_mean_z.mean())
            labels.append(NICE[dataset]); values.append(emotional - neutral)
            sig.append(omnibus(dataset, kind, band) < .05)
        y = np.arange(len(labels))[::-1]
        colours = [colour if s else "#cfcfcf" for s in sig]
        ax.barh(y, values, height=.62, color=colours, zorder=2)
        ax.axvline(0, color="#888888", linewidth=1.3, zorder=3)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=9, color=INK)
        ax.set_title(title, fontsize=10, color=INK)
        ax.set_xlabel("emotional minus neutral", fontsize=9, color=MUTED)
        ax.grid(axis="x", color="#efefef", linewidth=.8); ax.set_axisbelow(True)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#cccccc")
        ax.tick_params(labelsize=8, colors=MUTED); ax.tick_params(axis="y", length=0)
    axes[0].text(.02, .04, "grey = not significant", transform=axes[0].transAxes,
                 fontsize=8, color=MUTED)
    fig.suptitle("Emotion raises synchrony between people and lowers connectivity "
                 "within a person", fontsize=13, color=INK)
    fig.text(.5, .005, "Bars right of zero mean emotional films scored higher than "
             "neutral; left of zero means lower. The sign flips between the first "
             "panel and the other two.", ha="center", fontsize=8, color=MUTED)
    fig.tight_layout(rect=(0, .04, 1, .93))
    save(fig, "isc_vs_fc_summary.png")


if __name__ == "__main__":
    summary()
    orderings("beta")
