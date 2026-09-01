"""Scalp topographies of what the v4 arms changed, against the v3 baseline.

Uses the per-channel spectra saved by `sweep_ica_arms.py --save-psd`. The left
columns are each arm's own band topography, mean-centred across channels so the
three recordings can be averaged without one recording's absolute level
dominating; the right columns are each v4 arm minus the v3 baseline, in dB.

These are cleaned-signal band-power maps, not ISC/ISFC maps -- the v4 arms have
not been run through the connectivity pipeline.
"""

import argparse
from pathlib import Path
import re
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from seed_family.preprocessing import CHANNEL_ORDER, MONTAGE_PATH

mne.set_log_level("ERROR")

SWEEP = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/v4_sweep/psd")
OUTPUT = ROOT / "derivatives/connectivity/V4_ICA_SWEEP"
INK, MUTED = "#1a1a1a", "#6b6b6b"
DIVERGING = "RdBu_r"
BASELINE = "A_fit300_noASR"
ARM_TITLE = {"A_fit300_noASR": "A  v3 baseline",
             "D_fitFULL_ASR20": "D  v4 (Infomax)",
             "E_amica_fitFULL_ASR20": "E  v4 (AMICA)"}
ORDER = ["A_fit300_noASR", "D_fitFULL_ASR20", "E_amica_fitFULL_ASR20"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}


def build_info():
    montage = mne.channels.read_custom_montage(MONTAGE_PATH)
    info = mne.create_info(list(CHANNEL_ORDER), sfreq=256.0, ch_types="eeg")
    info.set_montage(montage, on_missing="raise")
    return info


def band_power(channel_db, freqs):
    """Per-channel band power in dB, one row per band."""
    return {name: channel_db[:, (freqs >= lo) & (freqs < hi)].mean(axis=1)
            for name, (lo, hi) in BANDS.items()}


def load():
    """{arm: {recording: {band: (n_channels,) dB}}} for every saved PSD."""
    out = {}
    for path in sorted(SWEEP.glob("*.npz")):
        data = np.load(path)
        arm, recording = str(data["arm"]), str(data["recording"])
        out.setdefault(arm, {})[recording] = band_power(
            data["channel_db"], data["freqs"])
    return out


def draw(ax, values, info, limit, title=None):
    mne.viz.plot_topomap(values, info, axes=ax, cmap=DIVERGING,
                         vlim=(-limit, limit), contours=0, sensors=False,
                         show=False)
    if title:
        ax.set_title(title, color=INK, fontsize=9)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    info = build_info()
    arms = load()
    if BASELINE not in arms:
        raise SystemExit(f"baseline arm {BASELINE} has no saved PSDs")
    present = [a for a in ORDER if a in arms]
    contrasts = [a for a in present if a != BASELINE]
    recordings = sorted(arms[BASELINE],
                        key=lambda s: [int(p) for p in re.findall(r"\d+", s)])

    columns = present + contrasts
    figure, axes = plt.subplots(
        len(BANDS), len(columns), figsize=(2.0 * len(columns), 2.05 * len(BANDS)))
    axes = np.atleast_2d(axes)

    for row, band in enumerate(BANDS):
        # Topography: mean-centre within recording, then take the median over
        # recordings, so one recording cannot carry the summary at n=3.
        topographies = {}
        for arm in present:
            maps = [arms[arm][rec][band] - arms[arm][rec][band].mean()
                    for rec in recordings if rec in arms[arm]]
            topographies[arm] = np.median(maps, axis=0)
        limit = max(np.abs(v).max() for v in topographies.values())
        for column, arm in enumerate(present):
            draw(axes[row, column], topographies[arm], info, limit,
                 ARM_TITLE.get(arm, arm) if row == 0 else None)

        # Difference from the v3 baseline: median over recordings, so the one
        # recording whose baseline arm left a large artifact cannot dominate.
        differences = {}
        for arm in contrasts:
            shared = [rec for rec in recordings if rec in arms[arm]]
            differences[arm] = np.median(
                [arms[arm][rec][band] - arms[BASELINE][rec][band]
                 for rec in shared], axis=0)
        if differences:
            dlimit = max(np.abs(v).max() for v in differences.values())
            for offset, arm in enumerate(contrasts):
                ax = axes[row, len(present) + offset]
                draw(ax, differences[arm], info, dlimit,
                     f"{arm[0]} - A" if row == 0 else None)
            axes[row, -1].text(
                1.18, 0.5, f"±{dlimit:.1f} dB", transform=axes[row, -1].transAxes,
                rotation=90, va="center", ha="center", color=MUTED, fontsize=7)
        axes[row, 0].text(-0.28, 0.5, band, transform=axes[row, 0].transAxes,
                          rotation=90, va="center", ha="center", color=INK,
                          fontsize=10)
        axes[row, 0].text(-0.12, 0.5, f"±{limit:.1f} dB",
                          transform=axes[row, 0].transAxes, rotation=90,
                          va="center", ha="center", color=MUTED, fontsize=7)

    figure.suptitle(
        "v4 vs v3 scalp topographies -- cleaned-signal band power, SEED_MYA "
        f"({len(recordings)} recordings)\n"
        "left: mean-centred topography per arm (median over recordings)     right: median difference "
        "from the v3 baseline",
        color=INK, fontsize=11, y=0.995)
    figure.subplots_adjust(top=0.90, wspace=0.30, hspace=0.05)

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "v4_vs_v3_topomaps.png"
    figure.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {out}  ({len(present)} arms: {', '.join(present)})")


if __name__ == "__main__":
    main()
