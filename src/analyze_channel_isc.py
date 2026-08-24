"""Where on the scalp does inter-subject synchrony differ between emotions?

The whole-scalp analyses answer whether emotions differ; they cannot say where.
Because ISC is defined per channel — it is the ISFC diagonal — localisation needs
no network summary or thresholding. Each channel is simply fitted with the same
crossed mixed model used for the whole-scalp outcome, and the resulting contrast
maps are corrected across the 62 channels.

Correction uses Benjamini-Hochberg FDR across channels within a band and
contrast, with Holm reported alongside as a stricter alternative. FDR is the
usual choice for topographic maps because neighbouring electrodes are strongly
correlated, which makes family-wise control very conservative.
"""

import argparse
import os
from pathlib import Path
import sys
import warnings


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", default="SEED_VII")
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--bands", default="beta",
                   help="comma-separated, or 'all'")
    p.add_argument("--output-path", type=Path, default=None)
    return p.parse_args()


args = parse_args()
os.environ["DATASET"] = {"SEED_V": "SEED-V"}.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS, load_channel_order

COMPARISON = Path(
    "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON")
VC = {"subject": "0 + C(subject_id)",
      "subject_session": "0 + C(subject_session)",
      "stimulus": "0 + C(stimulus_id)"}


def contrast_rows(fitted, emotions, reference):
    """Every pairwise emotion difference, from the fitted fixed effects."""
    names = fitted.fe_params.index.tolist()
    def term(e):
        if e == reference:
            return None
        hits = [n for n in names if n.endswith(f"T.{e}]")]
        return hits[0] if hits else None
    out = []
    # cov_params also carries the variance components, so restrict it to the
    # fixed effects before forming contrasts.
    cov = fitted.cov_params().loc[names, names]
    for i, a in enumerate(emotions):
        for b in emotions[i + 1:]:
            ta, tb = term(a), term(b)
            weights = pd.Series(0.0, index=names)
            if ta: weights[ta] += 1.0
            if tb: weights[tb] -= 1.0
            estimate = float(weights @ fitted.fe_params)
            variance = float(weights @ cov.values @ weights)
            se = float(np.sqrt(max(variance, 0)))
            z = estimate / se if se > 0 else 0.0
            from scipy.stats import norm
            out.append({"emotion_1": a, "emotion_2": b, "estimate_z": estimate,
                        "standard_error": se, "z_value": z,
                        "p_value": float(2 * norm.sf(abs(z)))})
    return out


def main():
    base = COMPARISON / args.dataset / args.version
    out = args.output_path or (base / "channel_isc")
    out.mkdir(parents=True, exist_ok=True)

    with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
        isc = z["isc_channel"]                      # (subj, stim, band, chan)
        emotions = [str(e) for e in z["emotions"]]
    stimuli = pd.read_csv(base / "all_stimuli.csv")
    meta = pd.read_csv(base / "stimulus_metadata.csv")
    channels = np.asarray(load_channel_order(ROOT, os.environ["DATASET"]), dtype=str)

    stimulus = stimuli.merge(meta[["stimulus_id", "n_4s_windows"]],
                             on="stimulus_id", validate="one_to_one")
    n = len(stimulus)
    subjects = np.arange(isc.shape[0])
    table = pd.DataFrame({
        "subject_id": np.repeat(subjects, n),
        "stimulus_id": np.tile(stimulus["clip_id"], len(subjects)),
        "session_id": np.tile(stimulus["session_id"], len(subjects)),
        "emotion": np.tile(stimulus["emotion"], len(subjects)),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], len(subjects)),
    })
    table["subject_session"] = (table.subject_id.astype(str) + "_"
                               + table.session_id.astype(str))
    table["duration_z"] = ((table.n_4s_windows - table.n_4s_windows.mean())
                           / table.n_4s_windows.std())
    table["all_observations"] = 1

    reference = "neutral" if "neutral" in emotions else emotions[0]
    ordered = [reference] + [e for e in sorted(emotions) if e != reference]
    formula = (f"value ~ C(emotion, Treatment(reference='{reference}'))"
               " + C(session_id) + duration_z")

    wanted = list(BANDS) if args.bands == "all" else args.bands.split(",")
    rows, failures = [], []
    for band in wanted:
        bi = list(BANDS).index(band)
        for ci, channel in enumerate(channels):
            data = table.copy()
            data["value"] = isc[:, :, bi, ci].ravel()
            data = data[np.isfinite(data["value"])]
            # A single channel can produce a degenerate covariance during
            # optimisation. Record it and continue rather than losing the run.
            try:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    fitted = smf.mixedlm(formula, data,
                                         groups=data["all_observations"],
                                         re_formula="0", vc_formula=VC).fit(
                        reml=False, method=["powell", "cg"], maxiter=1000,
                        disp=False)
                contrasts = contrast_rows(fitted, ordered, reference)
                converged = bool(fitted.converged)
            except Exception as error:                     # noqa: BLE001
                print(f"    {band} {channel}: fit failed ({type(error).__name__})",
                      flush=True)
                contrasts, converged = [], False
                failures.append({"band": band, "channel": channel,
                                 "error": type(error).__name__})
            for r in contrasts:
                rows.append({"band": band, "channel": channel,
                             "channel_index": ci, "converged": converged,
                             "n_observations": len(data), **r})
            print(f"  {band} {channel} ({ci+1}/{len(channels)})", flush=True)

    frame = pd.DataFrame(rows)
    frame["contrast"] = frame.emotion_1 + "-" + frame.emotion_2
    # correct across the 62 channels, within a band and contrast
    frame["fdr_bh_p"] = np.nan
    frame["holm_p"] = np.nan
    for key, idx in frame.groupby(["band", "contrast"]).groups.items():
        p = frame.loc[idx, "p_value"].to_numpy()
        frame.loc[idx, "fdr_bh_p"] = multipletests(p, method="fdr_bh")[1]
        frame.loc[idx, "holm_p"] = multipletests(p, method="holm")[1]
    frame.to_csv(out / "channel_isc_contrasts.csv", index=False)
    if failures:
        pd.DataFrame(failures).to_csv(out / "channel_isc_failures.csv", index=False)
        print(f"  {len(failures)} channel fits failed and were excluded")

    print(f"\n{args.dataset} {args.version}: channel-wise ISC, "
          f"{frame.band.nunique()} band(s), {len(channels)} channels")
    summary = (frame[frame.fdr_bh_p < .05]
               .groupby(["band", "contrast"]).size().sort_values(ascending=False))
    if summary.empty:
        print("  no channel survived FDR in any contrast")
    else:
        print("  channels surviving FDR (of 62):")
        for (band, contrast), count in summary.items():
            print(f"     {band:<7}{contrast:<20}{count:>3}")


if __name__ == "__main__":
    main()
