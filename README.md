# EEG Functional Connectivity Analysis

This repository analyzes emotion-related EEG functional connectivity in the
SEED dataset. The pipeline preprocesses raw NeuroScan recordings, estimates
channel-pair coherence, fits mixed-effects models, and compares results across
different recording durations.

Large data, generated derivatives, logs, and the local Python environment are
excluded from Git.

## Repository layout

```text
config/       Electrode-location files
data/         Raw SEED files and dataset metadata (not tracked)
derivatives/  Preprocessed EEG and analysis outputs (not tracked)
jobs/         SLURM submission scripts
logs/         SLURM output and error logs (not tracked)
src/          Analysis code
```

All commands should be run from the repository root.

## Environment

Create and activate a Python environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The SLURM scripts expect this environment at `.venv/` and should be submitted
from the repository root. Update the SLURM account name if required for a
different Compute Canada allocation.

## Pipeline

### 1. EEG preprocessing

Code: `src/preprocessing.py`

SLURM job: `jobs/preprocess_seed.sbatch`

For each subject-session CNT recording, this step:

- reads the raw 1000 Hz NeuroScan EEG;
- assigns EEG, EOG, and mastoid channel types;
- applies the SEED electrode montage;
- resamples the recording to 256 Hz;
- applies a 50 Hz notch filter and a 1--50 Hz zero-phase band-pass filter;
- detects channels whose standard deviation exceeds eight times the median
  EEG-channel standard deviation;
- interpolates detected bad channels;
- applies an average EEG reference;
- fits ICA to the first 300 seconds using every fifth sample;
- identifies ocular components using VEOG and HEOG correlations;
- removes ocular components from the complete recording; and
- splits each session into 15 movie-stimulus trials.

Each array task preprocesses one CNT file:

```bash
sbatch jobs/preprocess_seed.sbatch
```

After all preprocessing tasks complete, combine their metadata:

```bash
python src/combine_metadata.py
```

### 2. Coherence extraction

Code: `src/extract_coherence.py`

This step calculates magnitude-squared coherence for every pair of the 62 EEG
channels using 4-second Hann windows with 50% overlap. Coherence is averaged
within delta, theta, alpha, beta, and gamma bands.

Available segment modes are:

```text
full
middle_30s
middle_60s
middle_120s
middle_180s
```

Example:

```bash
python src/extract_coherence.py --segment full
python src/extract_coherence.py --segment middle_120s
```

The duration SLURM array extracts the 30-, 60-, and 120-second segments:

```bash
sbatch jobs/coherence_durations.sbatch
```

### 3. Coherence-structure analysis

Code: `src/analyze_coherence_structure.py`

This exploratory step applies PCA to trial-level coherence features and
quantifies clustering by subject, session, stimulus trial, and emotion. It
also tests residual session structure using a permutation test.

Example:

```bash
python src/analyze_coherence_structure.py --segment full
```

### 4. Emotion averages

Code: `src/average_coherence_by_emotion.py`

This step averages trials within each subject, session, and emotion. The
resulting files are used by the emotion-averaged mixed-effects analysis.

```bash
python src/average_coherence_by_emotion.py --segment full
```

### 5. Mixed-effects analyses

Emotion-averaged model: `src/mixed_effects_coherence.py`

Trial-level stimulus-adjusted model:
`src/mixed_effects_coherence_by_stimulus.py`

The trial-level model is the primary analysis. It models coherence using
emotion, gender, their interaction, and session as fixed effects, with random
intercepts for subject, subject-session, and stimulus.

Models are fitted independently for each frequency band and each of the 1,891
unique channel pairs.

Example:

```bash
python src/mixed_effects_coherence_by_stimulus.py \
    --segment full \
    --band alpha
```

The corresponding SLURM job fits all five bands:

```bash
SEGMENT=full sbatch jobs/stimulus_mixed_effects_coherence.sbatch
```

### 6. Retry and merge non-converged models

Retry code: `src/retry_stimulus_mixed_effects.py`

Merge code: `src/merge_stimulus_mixed_effects_retries.py`

Initial models use L-BFGS. Non-converged trial-level models are refitted using
BFGS, split across array tasks, and successful retries are merged into the
final band-level result files.

```bash
SEGMENT=full sbatch jobs/retry_stimulus_mixed_effects.sbatch
```

After the retry array completes:

```bash
SEGMENT=full sbatch jobs/merge_stimulus_mixed_effects_retries.sbatch
```

Final files are named:

```text
<band>_stimulus_mixed_effects_bfgs.csv
```

### 7. Duration comparison and multiple-comparison correction

Code: `src/compare_coherence_durations.py`

This step:

- applies Holm--Bonferroni correction across all converged channel-pair models
  and five bands, separately for each contrast;
- preserves the original within-band Benjamini--Hochberg FDR summaries;
- compares shortened-duration effect estimates with full-trial estimates; and
- calculates overlap and Jaccard similarity for significant channel pairs.

```bash
python src/compare_coherence_durations.py
```

The main summary uses Holm--Bonferroni-adjusted results:

```text
derivatives/connectivity/SEED/coherence/duration_comparison/
    stimulus_mixed_effects_summary.csv
```

## Main output locations

```text
derivatives/preprocessed/SEED/
    epochs/                         Preprocessed trial arrays
    metadata.csv                    Combined trial metadata

derivatives/connectivity/SEED/coherence/<segment>/
    metadata.csv                    Trial-level coherence metadata
    *_coherence.npz                 Trial-level coherence matrices
    structure_analysis/             PCA and session-structure results
    mixed_effects/                  Emotion-averaged results
    stimulus_mixed_effects/         Primary trial-level model results
```

## Software

The analysis uses Python with NumPy, pandas, SciPy, MNE-Python,
statsmodels, scikit-learn, matplotlib, and openpyxl.
