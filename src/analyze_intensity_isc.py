"""Does inter-subject synchrony track how intense participants said a clip felt?

The arousal interpretation of the beta ISC result is currently inferred from
which emotions group together. SEED-VII asked every participant to rate felt
intensity continuously, once per 4-second segment, so the claim can be tested
directly instead.

For each participant and clip we take the mean rated intensity over the segments
that survived artifact censoring, and ask whether it predicts that participant's
connectivity for that clip *after* emotion category is already in the model. A
positive intensity coefficient means synchrony tracks how strongly the clip was
felt, not merely which label it carries.

Neutral clips are excluded from the primary test so the question is about
graded intensity within emotional material rather than emotional versus neutral.
"""

import argparse
import os
from pathlib import Path
import re
import sys

os.environ.setdefault("DATASET", "SEED_VII")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning
import warnings

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS

PATTERN = re.compile(r"sub-(\d+)_ses-(\d+)_stimulus-(\d+)_")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4",
                   help="preprocessing version, e.g. v4 or v3_iclabel")
    p.add_argument("--output-path", type=Path, default=None)
    p.add_argument("--include-neutral", action="store_true")
    a = p.parse_args()
    if a.output_path is None:
        a.output_path = (ROOT / "derivatives/connectivity/SEED_VII"
                         / f"intensity_isc_{a.version}")
    return a


args = parse_args()
PREPROCESSED = Path(
    os.environ.get("PREPROCESSED_ROOT",
                   "/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed")
) / f"SEED_VII_{args.version}"
SCALARS = (ROOT / "derivatives/connectivity/ICLABEL_COMPARISON/SEED_VII"
           / args.version / "subject_stimulus_isfc_scalar.csv")


def subject_clip_intensity():
    """Mean rated intensity per participant-clip, over artifact-free segments."""
    rows = []
    for path in sorted((PREPROCESSED / "continuous_labels").glob("*.npy")):
        m = PATTERN.match(path.name)
        if m is None:
            continue
        subject, session, stimulus = (int(g) for g in m.groups())
        labels = np.load(path).astype(float)
        mask_path = PREPROCESSED / "artifact_masks" / path.name.replace(
            "_continuous-label.npy", "_bad-amplitude-window.npy")
        if mask_path.exists():
            bad = np.load(mask_path).astype(bool)
            n = min(len(labels), len(bad))
            labels, bad = labels[:n], bad[:n]
            labels = labels[~bad]
        if labels.size == 0:
            continue
        rows.append({"subject_id": subject, "session_id": session,
                     "stimulus_id": stimulus,
                     "intensity": float(np.nanmean(labels)),
                     "intensity_sd": float(np.nanstd(labels)),
                     "n_rated_segments": int(labels.size)})
    return pd.DataFrame(rows)


def fit(table, formula, reduced):
    vc = {"subject": "0 + C(subject_id)",
          "subject_session": "0 + C(subject_session)",
          "stimulus": "0 + C(stimulus_id)"}
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        full = smf.mixedlm(formula, table, groups=table["all_observations"],
                           re_formula="0", vc_formula=vc).fit(
            reml=False, method=["powell", "cg"], maxiter=1000, disp=False)
        red = smf.mixedlm(reduced, table, groups=table["all_observations"],
                          re_formula="0", vc_formula=vc).fit(
            reml=False, method=["powell", "cg"], maxiter=1000, disp=False)
    lr = max(0.0, 2 * (full.llf - red.llf))
    return full, lr, chi2.sf(lr, 1)


def main():
    args.output_path.mkdir(parents=True, exist_ok=True)

    intensity = subject_clip_intensity()
    scalars = pd.read_csv(SCALARS)
    data = scalars.merge(intensity, on=["subject_id", "session_id", "stimulus_id"],
                         how="inner", validate="many_to_one")
    if not args.include_neutral:
        data = data[data.emotion != "neutral"]
    # standardise within participant so the coefficient reflects a participant
    # rating a clip more intensely than they usually do, not between-person
    # differences in how they use the scale
    data["intensity_z"] = data.groupby("subject_id")["intensity"].transform(
        lambda s: (s - s.mean()) / (s.std() if s.std() else 1))
    # Separate the two things a rating can reflect: a property of the clip that
    # viewers agree on, and one viewer finding that clip more intense than others
    # did. The first is a stimulus property, the second a subjective state.
    clip_mean = data.groupby("stimulus_id")["intensity"].transform("mean")
    overall = data["intensity"].std() or 1.0
    data["intensity_clip"] = (clip_mean - clip_mean.mean()) / overall
    data["intensity_person"] = (data["intensity"] - clip_mean) / overall

    rows = []
    for band in BANDS:
        for metric in ("same_channel_mean_z", "cross_channel_mean_abs_z"):
            sub = data[(data.band == band) & (data.metric == metric)].copy()
            sub = sub[np.isfinite(sub["value"])]
            if sub.empty:
                continue
            full, lr, p = fit(
                sub,
                "value ~ intensity_z + C(emotion) + C(session_id) + duration_z",
                "value ~ C(emotion) + C(session_id) + duration_z")
            beta = float(full.fe_params.get("intensity_z", np.nan))
            se = float(full.bse.get("intensity_z", np.nan))
            # decomposed: clip-level agreement versus individual deviation
            dec, dec_lr, dec_p = fit(
                sub,
                "value ~ intensity_clip + intensity_person + C(emotion)"
                " + C(session_id) + duration_z",
                "value ~ C(emotion) + C(session_id) + duration_z")
            rows.append({
                "band": band, "metric": metric,
                "n_observations": len(sub),
                "n_subjects": sub.subject_id.nunique(),
                "n_clips": sub.stimulus_id.nunique(),
                "intensity_beta": beta, "standard_error": se,
                "ci_95_low": beta - 1.96 * se, "ci_95_high": beta + 1.96 * se,
                "likelihood_ratio_chi2": lr, "likelihood_ratio_p": p,
                "clip_beta": float(dec.fe_params.get("intensity_clip", np.nan)),
                "clip_se": float(dec.bse.get("intensity_clip", np.nan)),
                "clip_p": float(dec.pvalues.get("intensity_clip", np.nan)),
                "person_beta": float(dec.fe_params.get("intensity_person", np.nan)),
                "person_se": float(dec.bse.get("intensity_person", np.nan)),
                "person_p": float(dec.pvalues.get("intensity_person", np.nan)),
                "converged": bool(full.converged),
            })
    out = pd.DataFrame(rows)
    out["holm_p"] = multipletests(out["likelihood_ratio_p"], method="holm")[1]
    name = "intensity_isc_neutral_inclusive" if args.include_neutral else "intensity_isc"
    out.to_csv(args.output_path / f"{name}.csv", index=False)
    data.to_csv(args.output_path / f"{name}_observations.csv", index=False)
    print(f"\nSEED-VII: does rated intensity predict connectivity, "
          f"controlling for emotion?  ({args.version}, neutral "
          f"{'included' if args.include_neutral else 'excluded'})")
    print(out[["band", "metric", "n_observations", "intensity_beta",
               "likelihood_ratio_p", "holm_p"]].to_string(index=False))
    print("\ndecomposed: clip-level agreement vs individual deviation")
    print(out[["band", "metric", "clip_beta", "clip_p",
               "person_beta", "person_p"]].to_string(index=False))


if __name__ == "__main__":
    main()
