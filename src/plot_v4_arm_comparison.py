"""Figures for the v4 ICA arm comparison.

Two views of the sweep that `jobs/sweep_ica_arms.sbatch` and
`jobs/sweep_arm_spectra.sbatch` produced: the ICLabel brain-component count
per arm, and the cleaned spectrum of the v3 baseline (A) against the candidate
v4 (D). The spectra are the signal-preservation control -- an arm that removes
more variance is only better if the posterior alpha peak is still standing.
"""

import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SWEEP = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/v4_sweep")
LOGS = Path("/scratch/shyamal/eeg/isfc-eeg/logs")
OUTPUT = ROOT / "derivatives/connectivity/V4_ICA_SWEEP"

INK, MUTED = "#1a1a1a", "#6b6b6b"
ARMS = ["A_fit300_noASR", "C_fit300_ASR20", "B_fitFULL_noASR",
        "D_fitFULL_ASR20", "E_amica_fitFULL_ASR20"]
ARM_COLOUR = {"A_fit300_noASR": "#9e9e9e", "C_fit300_ASR20": "#92c5de",
              "B_fitFULL_noASR": "#4393c3", "D_fitFULL_ASR20": "#2166ac",
              "E_amica_fitFULL_ASR20": "#b2182b"}
ARM_LABEL = {"A_fit300_noASR": "A  300 s fit, no ASR\n(v3 baseline)",
             "C_fit300_ASR20": "C  300 s fit, ASR 20",
             "B_fitFULL_noASR": "B  full fit, no ASR",
             "D_fitFULL_ASR20": "D  full fit, ASR 20\n(Infomax)",
             "E_amica_fitFULL_ASR20": "E  full fit, ASR 20\n(AMICA)"}
SPECTRA_ARMS = ["A_fit300_noASR", "D_fitFULL_ASR20", "E_amica_fitFULL_ASR20"]


def load_records():
    records = []
    for pattern in ("ica-sweep_*.out", "amica-arm_*.out"):
      for path in sorted(LOGS.glob(pattern)):
        for line in path.read_text().splitlines():
            if line.startswith("SWEEP "):
                records.append(json.loads(line[6:]))
    return records


def alpha_peak(freqs, mean_db):
    alpha = (freqs >= 8) & (freqs <= 13)
    base = ((freqs >= 5) & (freqs < 7)) | ((freqs > 15) & (freqs <= 20))
    return float(mean_db[alpha].max() - mean_db[base].mean())


def style(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    for spine in ("left", "bottom"):
        ax.spines[spine].set_color(MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)


def plot_brain_counts(ax, records, recordings):
    present = [a for a in ARMS
               if any(r["arm"] == a for r in records)]
    width = 0.8 / len(present)
    positions = np.arange(len(recordings))
    for offset, arm in enumerate(present):
        counts = [next((r["n_brain"] for r in records
                        if r["recording"] == rec and r["arm"] == arm), 0)
                  for rec in recordings]
        x = positions + (offset - (len(present) - 1) / 2) * width
        ax.bar(x, counts, width, color=ARM_COLOUR[arm], label=ARM_LABEL[arm])
        for xi, count in zip(x, counts):
            ax.text(xi, count + 0.4, str(count), ha="center", fontsize=7,
                    color=INK)
    ax.set_xticks(positions)
    ax.set_xticklabels(recordings, color=INK)
    ax.set_xlabel("recording", color=INK, fontsize=9)
    ax.set_ylabel("ICLabel brain components", color=INK, fontsize=9)
    ax.set_title("More brain components from the same data is a better "
                 "decomposition", color=INK, fontsize=10, loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=5, loc="upper center",
              bbox_to_anchor=(0.5, -0.16))
    style(ax)


def plot_spectra(axes, recordings):
    for ax, rec in zip(axes, recordings):
        for arm in SPECTRA_ARMS:
            path = SWEEP / "psd" / f"{rec}_{arm}.npz"
            if not path.exists():
                continue
            data = np.load(path)
            freqs, mean_db = data["freqs"], data["mean_db"]
            peak = alpha_peak(freqs, mean_db)
            ax.plot(freqs, mean_db, color=ARM_COLOUR[arm], linewidth=1.2,
                    label=f"{arm[0]}   alpha peak {peak:+.1f} dB")
        ax.axvspan(8, 13, color="#f0c000", alpha=0.12, linewidth=0)
        ax.set_title(rec, color=INK, fontsize=9, loc="left")
        ax.set_xlabel("frequency (Hz)", color=INK, fontsize=8)
        ax.legend(frameon=False, fontsize=7, loc="upper right")
        style(ax)
    axes[0].set_ylabel("channel-mean PSD (dB)", color=INK, fontsize=8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    args = parser.parse_args()

    records = load_records()
    if not records:
        raise SystemExit(f"no SWEEP records found in {LOGS}")
    recordings = sorted({r["recording"] for r in records},
                        key=lambda s: [int(p) for p in re.findall(r"\d+", s)])

    figure = plt.figure(figsize=(11, 8))
    grid = figure.add_gridspec(2, 3, height_ratios=[1.25, 1], hspace=0.55,
                               wspace=0.25)
    plot_brain_counts(figure.add_subplot(grid[0, :]), records, recordings)
    plot_spectra([figure.add_subplot(grid[1, i])
                  for i in range(len(recordings))], recordings)
    figure.suptitle("v4 ICA arm comparison: ICA fit length x ASR, SEED_MYA",
                    color=INK, fontsize=12, x=0.125, ha="left")

    args.output.mkdir(parents=True, exist_ok=True)
    out = args.output / "v4_ica_arm_comparison.png"
    figure.savefig(out, dpi=300, bbox_inches="tight")
    plt.close(figure)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
