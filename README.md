<h1 align="center">Inter-subject EEG synchrony across the SEED datasets</h1>

<p align="center">
  Seven public EEG datasets &middot; 102 participants &middot; 322 recordings &middot; 5,839 clip presentations<br>
  <em>Do emotional films produce a shared spectral response, and does it reproduce across datasets?</em>
</p>

<p align="center">
  <img src="assets/workflow.png" alt="Analysis workflow: seven SEED datasets, a shared preprocessing pipeline, and three synchrony measures" width="100%">
</p>

---

## What this is

A cross-dataset analysis of what emotional film clips do to EEG band-power
dynamics, using three connectivity measures computed from the same feature over
the same time windows:

| Measure | What is correlated | Matrix entries |
|---|---|---|
| **ISC** | channel *i* in one viewer against channel *i* in the mean of the others | diagonal |
| **\|ISFC\|** | channel *i* in one viewer against channel *j* in the mean of the others | off-diagonal |
| **\|FC\|** | channel *i* against channel *j* inside one viewer | off-diagonal |

Because the three differ only in which pair of time series is correlated, any
difference between them is a property of the pairing rather than of the
preprocessing, the feature or the model.

**Headline result.** Emotional clips raise between-viewer synchrony and lower
within-viewer coupling. Pooled across the seven datasets, beta ISC is
+0.032 (95% CI 0.017–0.047) and alpha |FC| is −0.031 (−0.046 to −0.016). Every
significant ISC effect is positive and every significant |FC| effect is
negative, and the pattern holds under two independent artifact-removal
pipelines.

## Repository layout

```
src/                    analysis code, one script per stage
  psd_config.py           bands, window length, sampling rate, montage loading
  extract_*.py            feature extraction and correlation matrices
  analyze_*.py            mixed models, channel-wise tests, meta-analysis
  plot_*.py               every figure in the paper
  seed_family/            preprocessing for SEED, SEED-FRA, SEED-GER, SEED-MYA
  seed_vii/  seed_v/  seed_iv/    dataset-specific preprocessing and analyses
jobs/                   SLURM submission scripts, one per analysis stage
config/                 channel montage and dataset definitions
docs/pipeline-history.md   stage-by-stage run log for every pipeline version
```

`data/` and `derivatives/` are not tracked. The SEED datasets are distributed
under academic-use agreements and must be obtained from
[BCMI, SJTU](https://bcmi.sjtu.edu.cn/home/seed/).

## Using a different feature

The pipeline is feature-agnostic downstream of a single function. Everything
after it — standardisation, the leave-one-out reference, the three correlation
measures, the mixed models, the channel-wise tests — operates on an array and
never inspects what the array means.

**The one function to replace** is `windowed_log_relative_psd` in
[`src/extract_inter_subject_log_relative_psd_isc.py`](src/extract_inter_subject_log_relative_psd_isc.py):

```python
def windowed_log_relative_psd(data, noverlap=NOVERLAP):
    """data: (n_channels, n_samples) -> (n_features, n_channels, n_windows)"""
```

The contract is the return shape: **`(n_features, n_channels, n_windows)`**,
`float32`, with one row per feature and one column per analysis window. Any
feature that can be computed per window and per channel — differential entropy,
Hjorth parameters, wavelet coefficients, envelope amplitude — drops in without
touching anything else.

Two things to update alongside it:

1. **`BANDS` in [`src/psd_config.py`](src/psd_config.py)** names the first axis.
   Downstream code indexes features by position and labels them from this dict,
   so its length must match `n_features` and its keys become the feature names
   in every output table and figure.
2. **Window geometry**, also in `psd_config.py`: `WINDOW_SECONDS`, `NPERSEG`,
   `NOVERLAP`. The artifact masks are computed on the same grid, so a change
   here requires re-running preprocessing.

Six modules call the function; none needs editing if the contract is kept:

```
src/extract_inter_subject_log_relative_psd_isc.py   (defines it)
src/extract_bandpower_features.py
src/analyze_full_isfc_edge_patterns.py
src/seed_vii/analyze_top3_emotion_differences.py    (builds the ISC/ISFC/FC matrices)
src/seed_vii/analyze_stimulus_locking.py
src/test_inter_subject_log_relative_psd_isc.py      (contract tests)
```

Run `python -m pytest src/test_inter_subject_log_relative_psd_isc.py` after
swapping: it checks the correlation identities that the rest of the pipeline
assumes.

## Pipeline

1. **Preprocessing** — resample to 256 Hz, notch 50 Hz, zero-phase FIR 1–50 Hz,
   bad-channel interpolation, average reference, ASR at cutoff 20, extended
   Infomax ICA fitted on the full recording, component rejection by
   [ICLabel](https://github.com/mne-tools/mne-icalabel).
2. **Feature** — log relative band power per 4 s window and channel, z-scored
   within participant, channel and band across the clip's clean windows.
3. **Synchrony** — the three measures above, Fisher *z*-transformed.
4. **Models** — crossed mixed-effects models with random intercepts for
   participant, participant×session and clip; Holm correction within outcome
   families; random-effects meta-analysis across datasets.

Every parameter is set in `src/psd_config.py` and the `analyze_*.py` stage that
uses it; the run log for every stage is in
[`docs/pipeline-history.md`](docs/pipeline-history.md).

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # see the asrpy patch notes in the file

DATASET=SEED_VII python src/analyze_neutral_inclusive_scalar.py \
    --preprocessed-path <path> --output-path <path>
```

Every stage has a matching SLURM script in [`jobs/`](jobs/). Pipeline version is
passed positionally, not through the environment:

```bash
sbatch jobs/analyze_channel_contrasts.sbatch SEED_VII beta v4
```

## Software

Python 3.11, MNE-Python 1.12.1, mne-icalabel 0.9.0, asrpy 0.0.8 (three local
patches, documented in `requirements.txt`), NumPy 2.4.2, SciPy 1.17.0,
pandas 3.0.0, statsmodels 0.14.6, scikit-learn 1.8.0. ICA uses a fixed seed.

## Citation

Manuscript in preparation. Please cite the SEED datasets themselves according to
the terms of their access agreements.
