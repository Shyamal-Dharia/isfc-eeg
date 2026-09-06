"""Pooled emotional-minus-neutral contrast, with a standard error and interval.

The omnibus likelihood-ratio test of the scalar models says whether emotion
explains variance; it carries no direction. The figures need a signed effect,
and a signed effect reported without an interval invites the reader to treat a
point estimate as exact. This refits each scalar model and forms the pooled
contrast as a linear combination of the fitted fixed effects, so the same
quantity the figures colour by also gets a standard error and a 95% interval.
"""

import argparse
import os
from pathlib import Path
import sys
import warnings


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v4")
    p.add_argument("--output", type=Path, default=None)
    return p.parse_args()


args = parse_args()

import numpy as np
import pandas as pd
from scipy.stats import norm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.tools.sm_exceptions import ConvergenceWarning

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS

COMPARISON = ROOT / "derivatives/connectivity/ICLABEL_COMPARISON"
# Compute nodes can only write to scratch, so results land there and are
# mirrored into the project tree afterwards, as the other analyses are.
SCRATCH = Path("/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity"
               "/ICLABEL_COMPARISON")
DATASETS = ["SEED_VII", "SEED_V", "SEED_IV", "SEED",
            "SEED-france", "SEED-germany", "SEED_MYA"]
VC = {"subject": "0 + C(subject_id)",
      "subject_session": "0 + C(subject_session)",
      "stimulus": "0 + C(stimulus_id)"}
# isfc_scalar is stored as (subject, stimulus, band x metric), metric fastest
METRICS = ["same_channel_mean_z", "cross_channel_mean_abs_z"]


def design(base):
    stimuli = pd.read_csv(base / "all_stimuli.csv")
    meta = pd.read_csv(base / "stimulus_metadata.csv")
    stimulus = stimuli.merge(meta[["stimulus_id", "n_4s_windows"]],
                             on="stimulus_id", validate="one_to_one")
    with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
        emotions = [str(e) for e in z["emotions"]]
        inter, within = z["isfc_scalar"], z["fc_scalar"]
    n_subjects = inter.shape[0]
    n = len(stimulus)
    table = pd.DataFrame({
        "subject_id": np.repeat(np.arange(n_subjects), n),
        "stimulus_id": np.tile(stimulus["clip_id"], n_subjects),
        "session_id": np.tile(stimulus["session_id"], n_subjects),
        "emotion": np.tile(stimulus["emotion"], n_subjects),
        "n_4s_windows": np.tile(stimulus["n_4s_windows"], n_subjects),
    })
    table["subject_session"] = (table.subject_id.astype(str) + "_"
                                + table.session_id.astype(str))
    table["duration_z"] = ((table.n_4s_windows - table.n_4s_windows.mean())
                           / table.n_4s_windows.std())
    table["all_observations"] = 1
    return table, emotions, inter, within


def pooled_contrast(fitted, emotions, reference):
    """Mean of the non-reference emotion effects, with its standard error."""
    names = fitted.fe_params.index.tolist()
    terms = []
    for e in emotions:
        if e == reference:
            continue
        hits = [n for n in names if n.endswith(f"T.{e}]")]
        if hits:
            terms.append(hits[0])
    weights = pd.Series(0.0, index=names)
    for term in terms:
        weights[term] += 1.0 / len(terms)
    cov = fitted.cov_params().loc[names, names]
    estimate = float(weights @ fitted.fe_params)
    se = float(np.sqrt(max(float(weights @ cov.values @ weights), 0.0)))
    z = estimate / se if se > 0 else 0.0
    return {"estimate_z": estimate, "standard_error": se,
            "ci_95_low": estimate - 1.96 * se, "ci_95_high": estimate + 1.96 * se,
            "z_value": z, "p_value": float(2 * norm.sf(abs(z)))}


def main():
    rows = []
    for dataset in DATASETS:
        os.environ["DATASET"] = dataset
        base = SCRATCH / dataset / args.version
        table, emotions, inter, within = design(base)
        reference = "neutral" if "neutral" in emotions else emotions[0]
        ordered = [reference] + [e for e in sorted(emotions) if e != reference]
        formula = (f"value ~ C(emotion, Treatment(reference='{reference}'))"
                   " + C(session_id) + duration_z")
        for band_index, band in enumerate(BANDS):
            outcomes = [("ISC", inter[:, :, band_index * 2]),
                        ("ISFC", inter[:, :, band_index * 2 + 1]),
                        ("FC", within[:, :, band_index])]
            for measure, values in outcomes:
                data = table.copy()
                data["value"] = values.ravel()
                data = data[np.isfinite(data["value"])]
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", ConvergenceWarning)
                    fitted = smf.mixedlm(
                        formula, data, groups=data["all_observations"],
                        re_formula="0", vc_formula=VC).fit(
                        reml=False, method=["powell", "cg"], maxiter=1000,
                        disp=False)
                rows.append({"dataset": dataset, "band": band,
                             "measure": measure, "converged": bool(fitted.converged),
                             "n_observations": int(len(data)),
                             **pooled_contrast(fitted, ordered, reference)})
                print(f"  {dataset:13s} {band:6s} {measure:5s} "
                      f"{rows[-1]['estimate_z']:+.4f} "
                      f"[{rows[-1]['ci_95_low']:+.4f}, {rows[-1]['ci_95_high']:+.4f}]",
                      flush=True)

    frame = pd.DataFrame(rows)
    # Holm across the same families the omnibus tests use.
    frame["holm_p"] = np.nan
    for (dataset, family), group in frame.groupby(
            ["dataset", frame.measure.map({"ISC": "inter", "ISFC": "inter",
                                           "FC": "within"})]):
        frame.loc[group.index, "holm_p"] = multipletests(
            group.p_value, method="holm")[1]
    out = args.output or (SCRATCH / f"scalar_contrasts_{args.version}.csv")
    frame.to_csv(out, index=False)
    print(f"\nwrote {out}  ({len(frame)} cells, "
          f"{int(frame.converged.sum())} converged)")


if __name__ == "__main__":
    main()
