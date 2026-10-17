"""Per-channel emotion-minus-neutral contrasts, for ISC, ISFC and within-subject FC.

`analyze_channel_isc.py` answers "where does synchrony differ between two named
emotions". This answers the question the cross-dataset figures need instead:
where does *each* emotion, and the emotional conditions *pooled*, differ from
neutral -- in the same channel-wise, FDR-corrected form, for all three measures.

All three use the identical subject x stimulus mixed model, so the sets of maps
are directly comparable. ISC values are `isc_channel`, the ISFC diagonal. ISFC
and FC values are `isfc_channel` and `fc_channel`, per-channel node strength:
the signed mean z of that channel's off-diagonal connections for that
participant and clip, taken between viewers and within one respectively.

An earlier version tested FC on `subject_emotion_fc_z`, which is averaged within
emotion before the model sees it. That design has no stimulus level, so it
treats each emotion mean as fixed and understates uncertainty -- it returned all
62 channels as significant. `fc_channel` was added to the extraction cache to
avoid that.
"""

import argparse
import os
from pathlib import Path
import sys
import warnings


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--band", default="beta")
    return p.parse_args()


args = parse_args()
os.environ["DATASET"] = {"SEED_V": "SEED-V"}.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd
from scipy.stats import norm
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
POOLED = "emotion"          # name used for the pooled emotional-minus-neutral row


def weighted_contrast(fitted, weights_by_term):
    """One linear combination of the fitted fixed effects."""
    names = fitted.fe_params.index.tolist()
    weights = pd.Series(0.0, index=names)
    for term, w in weights_by_term.items():
        weights[term] += w
    cov = fitted.cov_params().loc[names, names]
    estimate = float(weights @ fitted.fe_params)
    variance = float(weights @ cov.values @ weights)
    se = float(np.sqrt(max(variance, 0.0)))
    z = estimate / se if se > 0 else 0.0
    return {"estimate_z": estimate, "standard_error": se, "z_value": z,
            "p_value": float(2 * norm.sf(abs(z)))}


def emotion_terms(fitted, emotions, reference):
    """Map each non-reference emotion to its Treatment-coded fixed effect."""
    names = fitted.fe_params.index.tolist()
    out = {}
    for e in emotions:
        if e == reference:
            continue
        hits = [n for n in names if n.endswith(f"T.{e}]")]
        if hits:
            out[e] = hits[0]
    return out


def contrasts_from_fit(fitted, emotions, reference):
    """Each emotion minus neutral, then the pooled emotional mean minus neutral."""
    terms = emotion_terms(fitted, emotions, reference)
    rows = []
    for e, term in terms.items():
        rows.append({"contrast": f"{e}-{reference}", **weighted_contrast(fitted, {term: 1.0})})
    if terms:
        w = 1.0 / len(terms)
        rows.append({"contrast": f"{POOLED}-{reference}",
                     **weighted_contrast(fitted, {t: w for t in terms.values()})})
    return rows


def fit_channel(base, key, band_index, channels):
    """Subject x stimulus mixed model per channel, as in analyze_channel_isc."""
    with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
        if key not in z.files:
            raise KeyError(
                f"{key} missing from {base/'extracted_outcomes.npz'}; re-run "
                "src/analyze_neutral_inclusive_scalar.py for this dataset")
        values = z[key]                              # (subj, stim, band, chan)
        emotions = [str(e) for e in z["emotions"]]
    stimuli = pd.read_csv(base / "all_stimuli.csv")
    meta = pd.read_csv(base / "stimulus_metadata.csv")
    stimulus = stimuli.merge(meta[["stimulus_id", "n_4s_windows"]],
                             on="stimulus_id", validate="one_to_one")
    n = len(stimulus)
    subjects = np.arange(values.shape[0])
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

    rows = []
    for ci, channel in enumerate(channels):
        data = table.copy()
        data["value"] = values[:, :, band_index, ci].ravel()
        data = data[np.isfinite(data["value"])]
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", ConvergenceWarning)
                fitted = smf.mixedlm(formula, data, groups=data["all_observations"],
                                     re_formula="0", vc_formula=VC).fit(
                    reml=False, method=["powell", "cg"], maxiter=1000, disp=False)
            for row in contrasts_from_fit(fitted, ordered, reference):
                rows.append({"channel": channel, "channel_index": ci,
                             "converged": bool(fitted.converged), **row})
        except Exception as error:                                # noqa: BLE001
            print(f"    {key} {channel}: fit failed ({type(error).__name__})", flush=True)
    return rows, reference


def main():
    base = COMPARISON / args.dataset / args.version
    out = base / "channel_contrasts"
    out.mkdir(parents=True, exist_ok=True)
    channels = np.asarray(load_channel_order(ROOT, os.environ["DATASET"]), dtype=str)
    band_index = list(BANDS).index(args.band)

    frames = []
    for measure, key in (("isc", "isc_channel"), ("isfc", "isfc_channel"),
                         ("fc", "fc_channel")):
        print(f"  {args.dataset} {measure} {args.band}: fitting {len(channels)} channels",
              flush=True)
        rows, reference = fit_channel(base, key, band_index, channels)
        frame = pd.DataFrame(rows)
        if frame.empty:
            print(f"    no {measure} results"); continue
        frame["measure"] = measure
        frame["band"] = args.band
        frame["dataset"] = args.dataset
        frame["reference"] = reference
        frame["design"] = "subject x stimulus"
        # FDR runs across the 62 channels, separately for each contrast.
        frame["fdr_bh_p"] = np.nan
        for contrast, group in frame.groupby("contrast"):
            frame.loc[group.index, "fdr_bh_p"] = multipletests(
                group.p_value, method="fdr_bh")[1]
        frames.append(frame)

    if not frames:
        print("nothing fitted"); return
    combined = pd.concat(frames, ignore_index=True)
    path = out / f"channel_contrasts_{args.band}.csv"
    combined.to_csv(path, index=False)
    print(f"\n{args.dataset}: wrote {len(combined)} rows to {path}")
    summary = (combined[combined.fdr_bh_p < .05]
               .groupby(["measure", "contrast"]).size()
               .rename("channels_fdr").reset_index())
    print(summary.to_string(index=False) if len(summary) else "  nothing survived FDR")


if __name__ == "__main__":
    main()
