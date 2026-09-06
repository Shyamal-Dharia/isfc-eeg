"""Does felt intensity predict within-subject coupling, holding the film fixed?

The companion ISC analysis asked whether rated intensity predicts how closely a
participant followed the group, and found that it does not. This asks the same
of $|$FC$|$. The predictor is the participant's rating for a clip minus that
clip's mean rating, so the film is held constant, and minus that participant's
own mean rating, so a person who rates everything highly does not count as a
strong feeler on every clip. What remains is one viewer finding one film more
intense than both that film and that viewer usually are.

If felt intensity predicts $|$FC$|$ but not ISC, the stimulus-driven component
lives in the between-viewer measure and the felt component in the within-viewer
one. Note the direction: artifact would raise $|$FC$|$ in participants who move
more, and the hypothesis predicts it falls.
"""

import argparse
import os
from pathlib import Path
import re
import sys
import warnings


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--include-neutral", action="store_true")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


args = parse_args()
os.environ.setdefault("DATASET", "SEED_VII")

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import chi2
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS

SCRATCH = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives")
PREPROCESSED = SCRATCH / "preprocessed" / f"SEED_VII_{args.version}"
COMPARISON = (ROOT / "derivatives/connectivity/ICLABEL_COMPARISON/SEED_VII"
              / args.version)
PATTERN = re.compile(r"sub-(\d+)_ses-(\d+)_stimulus-(\d+)_")
VC = {"subject": "0 + C(subject_id)",
      "subject_session": "0 + C(subject_session)",
      "stimulus": "0 + C(stimulus_id)"}


def subject_clip_intensity():
    """Mean rated intensity per participant-clip, over artifact-free segments."""
    rows = []
    for path in sorted((PREPROCESSED / "continuous_labels").glob("*.npy")):
        match = PATTERN.match(path.name)
        if match is None:
            continue
        subject, session, stimulus = (int(g) for g in match.groups())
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
                     "intensity": float(np.nanmean(labels))})
    return pd.DataFrame(rows)


def outcomes():
    """Per-participant-clip |FC| and ISC scalars, in long form."""
    stimuli = pd.read_csv(COMPARISON / "all_stimuli.csv")
    meta = pd.read_csv(COMPARISON / "stimulus_metadata.csv")
    stimulus = stimuli.merge(meta[["stimulus_id", "n_4s_windows"]],
                             on="stimulus_id", validate="one_to_one")
    with np.load(COMPARISON / "extracted_outcomes.npz", allow_pickle=True) as z:
        fc, inter = z["fc_scalar"], z["isfc_scalar"]
    rows = []
    for band_index, band in enumerate(BANDS):
        for measure, values in (("FC", fc[:, :, band_index]),
                                ("ISC", inter[:, :, band_index * 2])):
            for subject in range(values.shape[0]):
                for position, entry in enumerate(stimulus.itertuples()):
                    rows.append({
                        "subject_id": subject, "session_id": entry.session_id,
                        "stimulus_id": entry.stimulus_id,
                        "clip_id": entry.clip_id, "emotion": entry.emotion,
                        "n_4s_windows": entry.n_4s_windows, "band": band,
                        "measure": measure,
                        "value": float(values[subject, position])})
    return pd.DataFrame(rows)


def fit(table, formula, reduced):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        full = smf.mixedlm(formula, table, groups=table["all_observations"],
                           re_formula="0", vc_formula=VC).fit(
            reml=False, method=["powell", "cg"], maxiter=1000, disp=False)
        red = smf.mixedlm(reduced, table, groups=table["all_observations"],
                          re_formula="0", vc_formula=VC).fit(
            reml=False, method=["powell", "cg"], maxiter=1000, disp=False)
    statistic = 2 * (full.llf - red.llf)
    df = len(full.fe_params) - len(red.fe_params)
    return full, statistic, float(chi2.sf(max(statistic, 0), max(df, 1)))


def main():
    ratings = subject_clip_intensity()
    # the cache indexes subjects from zero; the rating files from one
    ratings["subject_id"] = ratings["subject_id"] - ratings["subject_id"].min()
    data = outcomes().merge(
        ratings, on=["subject_id", "session_id", "stimulus_id"],
        how="inner", validate="many_to_one")
    if not args.include_neutral:
        data = data[data.emotion != "neutral"]
    data["subject_session"] = (data.subject_id.astype(str) + "_"
                               + data.session_id.astype(str))
    data["duration_z"] = ((data.n_4s_windows - data.n_4s_windows.mean())
                          / data.n_4s_windows.std())
    data["all_observations"] = 1

    scale = data["intensity"].std() or 1.0
    clip_mean = data.groupby("stimulus_id")["intensity"].transform("mean")
    person_mean = data.groupby("subject_id")["intensity"].transform("mean")
    grand = data["intensity"].mean()
    # one viewer finding one film more intense than that film and that viewer
    # usually are
    data["felt"] = (data["intensity"] - clip_mean - person_mean + grand) / scale
    # the simpler within-clip deviation, for comparison
    data["felt_clip_only"] = (data["intensity"] - clip_mean) / scale

    rows = []
    for measure in ("FC", "ISC"):
        for band in BANDS:
            sub = data[(data.measure == measure) & (data.band == band)].copy()
            sub = sub[np.isfinite(sub["value"])]
            if sub.empty:
                continue
            full, statistic, p = fit(
                sub,
                "value ~ felt + C(emotion) + C(session_id) + duration_z",
                "value ~ C(emotion) + C(session_id) + duration_z")
            simple, _, p_simple = fit(
                sub,
                "value ~ felt_clip_only + C(emotion) + C(session_id) + duration_z",
                "value ~ C(emotion) + C(session_id) + duration_z")
            rows.append({
                "measure": measure, "band": band,
                "n_observations": int(len(sub)),
                "felt_beta": float(full.fe_params.get("felt", np.nan)),
                "felt_se": float(full.bse.get("felt", np.nan)),
                "felt_p": float(full.pvalues.get("felt", np.nan)),
                "lrt_p": p,
                "clip_only_beta": float(
                    simple.fe_params.get("felt_clip_only", np.nan)),
                "clip_only_p": float(
                    simple.pvalues.get("felt_clip_only", np.nan)),
                "converged": bool(full.converged)})

    out = pd.DataFrame(rows)
    # Holm within each measure's family of five bands
    out["holm_p"] = np.nan
    for _, group in out.groupby("measure"):
        out.loc[group.index, "holm_p"] = multipletests(
            group.felt_p, method="holm")[1]
    path = args.output or (COMPARISON / "intensity_fc.csv")
    out.to_csv(path, index=False)
    print(f"\nSEED-VII: does felt intensity predict connectivity, with the film "
          f"and the rater held constant?  ({args.version}, neutral "
          f"{'included' if args.include_neutral else 'excluded'})\n")
    print(out[["measure", "band", "n_observations", "felt_beta", "felt_se",
               "felt_p", "holm_p"]].round(5).to_string(index=False))
    print(f"\nwrote {path}")


if __name__ == "__main__":
    main()
