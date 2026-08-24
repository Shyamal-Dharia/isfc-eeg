"""Network-based statistic for emotion contrasts on EEG connectivity.

For a paired contrast between two emotions, every channel pair is tested across
participants, edges passing a primary threshold are retained, and connected
components in that suprathreshold graph are compared against a sign-flip
permutation null on the size of the largest component. That controls the
family-wise error rate over all 1,891 edges while preserving spatial structure,
which a scalar summary discards.

Scope note: this is a participant-level analysis. Matrices are averaged within
emotion per participant first, so it generalises across participants but not
across the population of possible clips, unlike the crossed mixed models.
"""

import argparse
import os
from pathlib import Path
import sys


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--dataset", required=True)
    p.add_argument("--version", default="v3_iclabel")
    p.add_argument("--measure", default="fc", choices=["fc", "isfc"])
    p.add_argument("--primary-p", type=float, default=0.01,
                   help="edge-level threshold used to form components")
    p.add_argument("--permutations", type=int, default=10000)
    p.add_argument(
        "--demean", action="store_true",
        help=("Remove each subject-emotion matrix's own mean edge value before "
              "contrasting. Without this, any global shift in connectivity puts "
              "every edge over threshold and NBS returns the complete graph, "
              "which merely restates the scalar mean effect."))
    return p.parse_args()


args = parse_args()
DATASET_ENV = {"SEED_V": "SEED-V"}
os.environ["DATASET"] = DATASET_ENV.get(args.dataset, args.dataset)

import numpy as np
import pandas as pd
from scipy import stats
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from psd_config import BANDS, load_channel_order

COMPARISON = Path(
    "/scratch/shyamal/eeg/isfc-eeg/derivatives/connectivity/ICLABEL_COMPARISON"
)
CONTRASTS = [("fear", "sad"), ("happy", "sad"), ("fear", "neutral"),
             ("happy", "neutral"), ("sad", "neutral")]


def components(mask, n_nodes, iu):
    """Connected components of the suprathreshold edge set.

    Returns (n_edges, node indices, global edge indices) per component. The edge
    indices are positions in the full upper-triangle vector, not positions in
    the suprathreshold subset.
    """
    edge_index = np.where(mask)[0]
    if edge_index.size == 0:
        return []
    rows, cols = iu[0][edge_index], iu[1][edge_index]
    adj = coo_matrix((np.ones(rows.size), (rows, cols)), shape=(n_nodes, n_nodes))
    adj = adj + adj.T
    n_comp, labels = connected_components(adj, directed=False)
    out = []
    for c in range(n_comp):
        nodes = np.where(labels == c)[0]
        if nodes.size < 2:
            continue
        member = np.isin(rows, nodes) & np.isin(cols, nodes)
        if member.sum():
            out.append((int(member.sum()), nodes, edge_index[member]))
    return out


def largest_size(mask, n_nodes, iu):
    comps = components(mask, n_nodes, iu)
    return max((c[0] for c in comps), default=0)


def run(diff, n_nodes, iu, t_crit, permutations, rng):
    """diff: (subject, edge) paired differences."""
    n = diff.shape[0]
    t = stats.ttest_1samp(diff, 0, axis=0).statistic
    t = np.nan_to_num(t)
    observed = {}
    for direction, mask in (("positive", t > t_crit), ("negative", t < -t_crit)):
        observed[direction] = components(mask, n_nodes, iu)

    null_pos = np.zeros(permutations)
    null_neg = np.zeros(permutations)
    for i in range(permutations):
        signs = rng.choice([-1.0, 1.0], size=(n, 1))
        tp = np.nan_to_num(stats.ttest_1samp(diff * signs, 0, axis=0).statistic)
        null_pos[i] = largest_size(tp > t_crit, n_nodes, iu)
        null_neg[i] = largest_size(tp < -t_crit, n_nodes, iu)
    return t, observed, null_pos, null_neg


def main():
    base = COMPARISON / args.dataset / args.version
    suffix = "_demeaned" if args.demean else ""
    out = base / f"nbs_{args.measure}_p{args.primary_p:g}{suffix}"
    out.mkdir(parents=True, exist_ok=True)

    with np.load(base / "extracted_outcomes.npz", allow_pickle=True) as z:
        mats = z[f"subject_emotion_{args.measure}_z"]   # (subj, emo, band, c, c)
        emotions = [str(e) for e in z["emotions"]]
    channels = np.asarray(load_channel_order(ROOT, os.environ["DATASET"]), dtype=str)
    n_nodes = mats.shape[-1]
    iu = np.triu_indices(n_nodes, k=1)
    rng = np.random.default_rng(42)

    rows, edge_rows = [], []
    for a, b in CONTRASTS:
        if a not in emotions or b not in emotions:
            continue
        ia, ib = emotions.index(a), emotions.index(b)
        for band_i, band in enumerate(BANDS):
            pair = mats[:, [ia, ib], band_i]                # (subj, 2, c, c)
            valid = np.isfinite(pair).all(axis=(1, 2, 3))
            pair = pair[valid]
            if pair.shape[0] < 6:
                continue
            edges = pair[:, :, iu[0], iu[1]]            # (subj, 2, edge)
            if args.demean:
                edges = edges - edges.mean(axis=2, keepdims=True)
            diff = edges[:, 0] - edges[:, 1]
            df = pair.shape[0] - 1
            t_crit = stats.t.ppf(1 - args.primary_p, df)
            t, observed, null_pos, null_neg = run(
                diff, n_nodes, iu, t_crit, args.permutations, rng)

            for direction, null in (("positive", null_pos), ("negative", null_neg)):
                for size, nodes, edge_index in observed[direction]:
                    p = (1 + int((null >= size).sum())) / (args.permutations + 1)
                    rows.append({
                        "contrast": f"{a}-{b}", "band": band,
                        "direction": direction, "n_edges": int(size),
                        "n_nodes": int(nodes.size),
                        "fwer_p": p, "t_threshold": float(t_crit),
                        "n_subjects": int(pair.shape[0]),
                        "demeaned": bool(args.demean),
                        "fraction_of_all_edges": float(size) / len(iu[0]),
                        "null_max_mean": float(null.mean()),
                        "null_max_95": float(np.percentile(null, 95)),
                    })
                    if p < .05:
                        for e in edge_index:
                            edge_rows.append({
                                "contrast": f"{a}-{b}", "band": band,
                                "direction": direction,
                                "channel_1": channels[iu[0][e]],
                                "channel_2": channels[iu[1][e]],
                                "index_1": int(iu[0][e]), "index_2": int(iu[1][e]),
                                "t": float(t[e]), "fwer_p": p,
                            })
            print(f"  {a}-{b} {band}: "
                  f"{len(observed['positive'])}+/{len(observed['negative'])}- components, "
                  f"largest {max([c[0] for c in observed['positive']]+[0])}/"
                  f"{max([c[0] for c in observed['negative']]+[0])} edges", flush=True)

    pd.DataFrame(rows).to_csv(out / "nbs_components.csv", index=False)
    pd.DataFrame(edge_rows).to_csv(out / "nbs_significant_edges.csv", index=False)
    sig = [r for r in rows if r["fwer_p"] < .05]
    print(f"\n{args.dataset} {args.version} {args.measure}: "
          f"{len(sig)} significant components of {len(rows)} tested")
    for r in sorted(sig, key=lambda r: r["fwer_p"])[:10]:
        print(f"   {r['contrast']:<16}{r['band']:<7}{r['direction']:<9}"
              f"{r['n_edges']:>4} edges  {r['n_nodes']:>3} nodes  p={r['fwer_p']:.4g}")


if __name__ == "__main__":
    main()
