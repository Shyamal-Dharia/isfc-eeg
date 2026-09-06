# Pipeline history and run log

Stage-by-stage notes for every pipeline version, kept for provenance.
For an overview of the project and the current pipeline, see the
[README](../README.md).

This repository tests whether emotion modulates inter-subject correlation (ISC)
and inter-subject functional connectivity (ISFC) of log-relative EEG power, and
whether any such effect replicates across independent datasets.

**See [`RESULTS.md`](RESULTS.md) for what has been established so far.** This
file documents the methods and how to rerun each step.

### Datasets

| Dataset | Participants | Categories | Clips | Preprocessing |
|---|---|---|---|---|
| SEED-VII | 20 | 6 emotions + neutral | 80, 4 sessions | v2 |
| SEED-V | 16 | 4 emotions + neutral | 45, 3 sessions | v2 |
| SEED-IV | 15 | 3 emotions + neutral | 72, 3 sessions | v2 |
| SEED | 15 | valence | 15 x 3 sessions | v1, v2 in progress |
| SEED-france | 8 | valence | 21 x 3 sessions | v1, v2 in progress |
| SEED-germany | 8 (8/8/4) | valence | 18 x 3 sessions | v1, v2 in progress |

SEED-VII, SEED-V and SEED-IV use discrete emotion labels and show distinct
clips in each session. The SEED family uses valence categories
(negative / neutral / positive, stored under the historical names
`sad` / `neutral` / `happy`) and repeats the same clips in every session, so
clip-level random effects there key on film identity rather than the
session-specific cell.

Large data, generated derivatives, logs, and the local Python environment are
excluded from Git.

## Repository layout

```text
config/       Electrode-location files
data/         Raw dataset files and metadata (not tracked)
derivatives/  Preprocessed EEG and analysis outputs (not tracked)
jobs/         SLURM submission scripts
logs/         SLURM output and error logs (not tracked)
src/          Analysis code
  psd_config.py                  Bands, channel order, shared PSD settings
  preprocessing.py               v1 preprocessing (SEED family)
  seed_vii/                      SEED-VII pipeline; hosts the shared v2 code
  seed_v/  seed_iv/              Locked replications
  seed_family/                   v2 pipeline for SEED / france / germany
  plot_beta_isc_cross_dataset.py Cross-dataset beta ISC figures and table
```

An earlier within-subject coherence analysis preceded this pipeline. It was
replaced by the inter-subject log-relative PSD approach and is not part of the
repository; nothing in the current pipeline imports it.

The v2 preprocessing sequence and the mixed-model helpers live in
`src/seed_vii/` and are imported by every other dataset's wrapper, so all
datasets share one implementation.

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

## v1 pipeline (SEED family)

This is the original pipeline, applied to SEED, SEED-france and SEED-germany.
It differs from the harmonized v2 sequence used by SEED-VII / SEED-V / SEED-IV
in three ways that prevent pooling: it computes **pairwise** ISC averaged over
all subject pairs rather than leave-one-subject-out, it uses **50%-overlapping**
windows rather than non-overlapping ones, and it stores one group matrix per
clip rather than one per participant-clip. Results from it are reported at the
clip level and are not directly comparable with the v2 models. The v2 rerun of
these three datasets is described under
[SEED family v2](#seed-family-v2-preprocessing-and-valence-models).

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

### 2. Inter-subject log-relative PSD ISC and Wasserstein matching

Code: `src/extract_inter_subject_log_relative_psd_isc.py`

This step extracts 4-second Hann-window PSD estimates with 50% overlap from a
centered 60-second analysis window in every stimulus trial. The 60-second
window is defined as 30 seconds before and 30 seconds after the trial midpoint.
At 256 Hz, this gives 29 PSD windows per trial.

For each channel and 4-second window, relative PSD is computed as:

```text
band PSD / total 1-50 Hz PSD
```

The relative value is therefore window-relative, channel-relative, and
frequency-relative. It is not normalized by subject-level or whole-trial power.
The feature is then transformed as `log(relative PSD)`. The log transform
reduces the right skew typical of power features; the analysis does not use
`-log` because positive-valued features are not required for correlation and
`-log` would make larger values mean lower relative power.

The log-relative PSD time course is z-scored across the 29 windows within each
subject, trial, channel, and band before cross-subject comparison. This
standardization makes the dot product a correlation and removes subject-level
scale differences after the PSD feature has already been defined.

Recordings are grouped by session and movie stimulus. For each group, the
script calculates all 105 unique pairs of the 15 subjects. Each subject-pair
matrix is symmetrized across channel directions, then the 105 matrices are
averaged with a Fisher-z mean into one group inter-subject log-relative PSD ISC
matrix.

The same standardized log-relative PSD features are also compared with 1D
Wasserstein distance across the 29 window distributions. This asks whether two
subjects visited similar PSD states during the stimulus, even if those states
were not reached in the same temporal order. Pairwise Wasserstein matrices are
averaged with an arithmetic mean. Smaller values mean stronger distribution
matching.

```bash
python src/extract_inter_subject_log_relative_psd_isc.py
```

The full calculation contains 4,725 subject-pair comparisons and is intended
to run as a 45-task SLURM array:

```bash
sbatch jobs/inter_subject_log_relative_psd_isc.sbatch
```

After the array completes, combine its metadata:

```bash
python src/combine_inter_subject_log_relative_psd_isc_metadata.py
```

The output contains 45 matrices:

```text
3 sessions × 15 stimuli = 45 session-stimulus matrices
```

Create the 15 session-averaged stimulus templates and three emotion templates:

```bash
python src/average_inter_subject_log_relative_psd_isc.py
```

Emotion effects are tested at the stimulus level. Sessions are first averaged
within each of the 15 stimuli, and emotion labels are permuted across stimuli
while preserving five happy, five neutral, and five sad stimuli.

```bash
python src/permutation_inter_subject_log_relative_psd_isc.py \
    --permutations 10000
```

The result includes raw permutation p-values, Benjamini-Hochberg FDR values,
and max-statistic family-wise-error-corrected p-values across all channel
pairs and frequency bands for both ISC and Wasserstein contrasts. Same-channel
cross-subject comparisons are labelled `same_channel_psd_isc`; off-diagonal
connections are labelled `cross_channel_psd_isfc`. For Wasserstein contrasts,
negative emotion differences mean the positive condition has smaller distances,
or stronger distribution matching, than the negative condition.

Habituation summaries collapse each full channel-by-channel matrix to a
balanced scalar before comparing sessions. The scalar is the average of the
diagonal mean and the off-diagonal mean, so same-channel ISC and cross-channel
ISFC contribute equally instead of letting the more numerous off-diagonal
entries dominate the summary.

## SEED-VII reliable-stimulus analysis

SEED-VII contains 20 subjects, 80 movie clips across four sessions, 62 EEG
channels, and six basic emotions plus neutral. Each subject supplied a
retrospective continuous intensity label from 0 to 100 for every non-overlapping
4-second clip segment.

### SEED-VII preprocessing v2

The original `SEED_VII` derivatives remain unchanged. The opt-in `v2` pipeline
adds conservative artifact quality control without adding MATLAB or new Python
dependencies:

- extreme-variance and flat channels are interpolated; channels with unusual
  kurtosis plus weak local correlation are recorded as suspects but retained;
- ICA is fit to ten evenly spaced chunks totaling 300 seconds instead of only
  the start of the recording;
- EOG and muscle-related ICA components are removed; ECG outliers are scored
  and retained as suspects because weak relative correlations are insufficient
  evidence for automatic removal;
- the fitted ICA object and component scores are saved under `qc/`; and
- gross-amplitude windows are saved as bad-window masks, while 30--45 Hz
  muscle-like bursts are saved separately as sensitivity flags rather than
  automatically rejected. Both use non-overlapping 4-second intervals and
  preserve the movie time axis.

Run a four-recording validation subset on Trillium:

```bash
for index in 1 12 48 80; do
    sbatch --wait --partition=debug --array="$index" \
        jobs/preprocess_seed_vii.sbatch
done
```

After inspecting that subset, run all 80 recordings with:

```bash
sbatch jobs/preprocess_seed_vii.sbatch
```

The full job processes recordings sequentially in one allocation because the
Trillium account permits only one submitted job at a time.

The job writes to scratch at
`/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed/SEED_VII_v2` so it
cannot overwrite the completed v1 dataset. A full run combines its metadata
automatically. To rebuild only the combined metadata, use:

```bash
PREPROCESSED_ROOT=/scratch/shyamal/eeg/isfc-eeg/derivatives/preprocessed \
DATASET=SEED_VII OUTPUT_DATASET=SEED_VII_v2 \
python src/combine_metadata.py
```

The completed 2026-08-09 run (Slurm job `732342`) processed all 80 recordings
and produced 1,600 epochs, 1,600 continuous-label files, 3,200 artifact masks,
80 fitted ICA models, and 80 ICA score files. All paths, array shapes, mask
counts, and per-recording metadata parts were validated against `metadata.csv`.
The validated result was copied to `derivatives/preprocessed/SEED_VII_v2` for
normal project-local analysis; the scratch copy remains available as backup.
Across recordings, v2 interpolated 0.70 channels and removed 11.15 ICA
components on average, compared with 0.44 and 10.78 for v1. Gross-amplitude
flags covered 27 of 2,540 four-second windows (1.06%). The broader muscle
sensitivity mask covered 46.65% of windows and must not be treated as an
automatic rejection mask. Recording `7_20221030_2.cnt` had no automatically
removed ICA components and remains explicitly flagged for visual QC before a
final primary analysis.

Rank clips using the dataset paper's high-intensity threshold of 50:

```bash
python src/seed_vii/rank_stimuli.py --top-per-emotion 3
```

The primary reliability measure is the fraction of a clip's 4-second segments
for which at least 70% of subjects reported intensity above 50. Ranking is
performed within emotion so emotions with stronger ratings do not displace
weaker categories. Neutral is excluded because the SEED-VII authors describe
its intensity scale as ambiguous.

The default output selects the top three clips for each of the six basic
emotions. This is a balanced relative ranking, not evidence that every selected
clip passes the same absolute reliability standard. In particular, the best
happy and sad clips have substantially less high-consensus coverage than the
best anger and disgust clips.

Calculate one selected clip with 4-second non-overlapping PSD windows:

```bash
DATASET=SEED_VII python \
    src/extract_inter_subject_log_relative_psd_isc.py \
    --segment full \
    --non-overlapping-windows \
    --stimulus-selection \
    derivatives/connectivity/SEED_VII/stimulus_selection/selected_stimuli.csv \
    --analysis-name selected_reliable_stimuli_log_relative_psd_isfc \
    --group-index 1
```

Run group indices 1 through 18, combine them, and create the six emotion
templates:

```bash
DATASET=SEED_VII python \
    src/combine_inter_subject_log_relative_psd_isc_metadata.py \
    --segment full \
    --analysis-name selected_reliable_stimuli_log_relative_psd_isfc \
    --expected-groups 18

DATASET=SEED_VII python \
    src/average_inter_subject_log_relative_psd_isc.py \
    --segment full \
    --analysis-name selected_reliable_stimuli_log_relative_psd_isfc
```

With only three selected clips per emotion, emotion templates and contrasts
should be treated as descriptive. Confirmatory emotion inference needs more
independent stimuli or a prespecified continuous-intensity model.

### Primary all-video emotion analysis

The publication-level primary test uses all 72 non-neutral videos and v2
preprocessing:

```bash
sbatch jobs/seed_vii_all_video_mixed_effects.sbatch
```

For each whole-scalp and region-pair ISFC outcome, the crossed mixed model is
`outcome ~ emotion + session + duration + (1|subject) +
(1|subject-session) + (1|video)`. A five-degree-of-freedom likelihood-ratio
test compares this model with an otherwise identical model lacking emotion.
Holm correction controls family-wise error separately across 10 scalar and 75
regional omnibus tests. The 15 pairwise emotion contrasts are Holm-corrected
within an outcome and interpreted only when that outcome passes its corrected
omnibus test.

Direct sensitivities add mean rated intensity, use the centered 52 seconds of
every video, refit the full-video model using that exact observation set, add
all eight neutral clips in a secondary model, and repeat participant-level
permutation tests for the top 1, top 3, top 5, and all 12 ranked videos per
emotion. The full-video analysis is primary; the other results test dependence
on exclusions, duration, neutral omission, and exemplar selection. Neutral is
not included in the intensity-ranked sets because high intensity is not
scientifically comparable between neutral and non-neutral clips. Run the two
publication sensitivities without recomputing the existing 72 clips using:

```bash
sbatch jobs/seed_vii_publication_sensitivities.sbatch
```

All-channel emotion templates are descriptive because channel-level mixed
modeling would introduce 9,455 additional outcomes.

Results, model diagnostics, subject-video values, regional tables, and figures
are written to
`derivatives/connectivity/SEED_VII/all_video_mixed_effects_preproc_v2/`.
The completed 10,000-permutation run (Slurm job `734306`) found one corrected
primary effect: beta-band whole-scalp absolute cross-channel ISFC
($\chi^2(5)=17.42$, Holm $p=.0376$). Gated contrasts showed greater fear
|ISFC| than disgust and sadness (both Holm $p=.00804$). No regional outcome
survived correction. Adding mean intensity retained the beta effect, whereas
the centered 52 s analysis did not. The full-video effect still survived when
restricted to the identical 1,415 observations (Holm $p=.0310$), showing that
truncation rather than additional exclusions caused the discrepancy. The
all-80-video sensitivity retained beta |ISFC| (Holm $p=.0285$), added a beta
same-channel ISC effect (Holm $p=.0444$), and found no corrected regional
effect. See that directory's `RESULTS_AND_METHODS.md` for the complete
interpretation and figures.

The exploratory within-subject FC and FC-ISFC coupling analysis reuses the
same v2 windows and crossed design:

```bash
sbatch jobs/seed_vii_fc_isfc_joint.sbatch
```

It found corrected delta, alpha, and beta within-subject FC emotion effects,
but no corrected FC-ISFC topology-coupling effect. Outputs and channel-labelled
hybrid FC/ISFC figures are under
`all_video_mixed_effects_preproc_v2/sensitivities/fc_isfc_joint/`.

### Fixed-exemplar top-three sensitivity

The secondary participant-level top-three comparison uses v2 preprocessing and
treats the selected clips as fixed exemplars. It therefore supports inference across
the 20 participants, but not across the population of all possible emotional
videos. Run it with:

```bash
sbatch jobs/seed_vii_top3_emotion_differences.sbatch
```

For each selected clip, every subject is correlated with an artifact-censored
mean time course from the other subjects. The three clip matrices are
Fisher-z averaged within subject and emotion. Subject-clip observations with
more than 20% gross-amplitude windows are excluded; the completed run excluded
sub-20/clip 18 and sub-10/clip 66, while both subjects retained complete
emotion averages from the other two clips. The broad residual-muscle mask is
kept as a sensitivity flag and is not an automatic rejection mask.

Repeated-measures permutation ANOVAs compare anger, disgust, fear, happy, sad,
and surprise. Max-F controls the family-wise error rate separately across 10
scalar, 75 regional, and 9,455 channel-connection outcomes. Scalar and regional
post-hoc paired tests use max-|t| correction and omnibus gating; ordinary Tukey
HSD is not used because measurements are paired within subject. The completed
10,000-permutation run (Slurm job `733689`) found corrected emotion effects in
5 of 10 scalar summaries, 16 of 75 region-band pairs, and 243 of 9,455
channel-band connections. Scalar effects survived for delta and theta
absolute cross-channel ISFC, theta and gamma same-channel ISC, and gamma
absolute cross-channel ISFC. Regional effects were concentrated in
theta parietal-occipital and gamma central/parietal connectivity, with
additional delta temporal-occipital and alpha central effects.

Complete tables, subject-level matrices, region-labelled templates, fully
channel-labelled FC templates, effect-size maps, and corrected post-hoc plots
are under
`derivatives/connectivity/SEED_VII/top3_reliable_emotion_differences_preproc_v2/full/`.
That directory's `RESULTS_AND_METHODS.md` provides a structured interpretation
of the statistical results and every figure family.

Test whether the all-nonneutral ISFC is locked to the shared clip timing by
independently circularly shifting each subject's PSD trajectory. The test uses
same-channel ISC and absolute cross-channel ISFC summaries and controls the
family-wise error rate across the five bands within each summary:

```bash
sbatch jobs/seed_vii_stimulus_locking.sbatch

DATASET=SEED_VII python src/seed_vii/analyze_stimulus_locking.py \
    --segment full \
    --analysis-name all_nonneutral_log_relative_psd_isfc \
    --combine \
    --expected-groups 72
```

The combined `stimulus_locking/summary.csv` reports results across all 72
non-neutral clips and separately for each emotion. This tests temporal
alignment within the same clip; it does not treat time courses from different
clips as aligned.

The completed 10,000-shift analysis found temporally locked same-channel ISC
and cross-channel ISFC in all five bands after max-band correction
(`p = 1 / 10001` for every all-clip test). Gamma had the largest
shift-corrected effect: `z = 0.0395` for same-channel ISC and `z = 0.0252` for
absolute cross-channel ISFC. At least one band survived correction in all 72
clips for same-channel ISC and in 69 of 72 clips for cross-channel ISFC. These
results establish same-clip temporal locking; they do not establish emotion
specificity.

Repeat the identical test with v2 preprocessing while keeping v1 outputs:

```bash
PREPROCESSED_DATASET=SEED_VII_v2 \
ANALYSIS_NAME=all_nonneutral_log_relative_psd_isfc_preproc_v2 \
sbatch jobs/seed_vii_stimulus_locking.sbatch
```

The completed v2 sensitivity run (Slurm job `733607`) retained all ten overall
metric-by-band effects at max-band-corrected `p = 1 / 10001`. Gamma remained
the strongest band, with shift-corrected `z = 0.0362` for same-channel ISC and
`z = 0.0225` for cross-channel ISFC, respectively 8.2% and 10.4% below v1.
Clip-level v1-v2 effect correlations ranged from 0.85 to 0.97; gamma remained
significant in 70 of 72 clips for same-channel ISC and 64 of 72 for
cross-channel ISFC. Thus cleaner preprocessing attenuates part of the gamma
effect but does not explain away temporal locking. Comparison tables are under
`derivatives/connectivity/SEED_VII/preprocessing_sensitivity/`.

## SEED-V locked replication

SEED-V was analyzed as an outcome-blind replication of the SEED-VII beta |ISFC|
finding. The locked endpoint and the fear-versus-disgust contrast were fixed
before any SEED-V outcome was examined.

```bash
sbatch jobs/preprocess_seed_v.sbatch
sbatch jobs/analyze_seed_v_replication.sbatch
```

The crossed model, QC thresholds, and window definition match SEED-VII exactly.
Sensitivities repeat the analysis on the centered 52 seconds, on the
full/52-second QC intersection, with all nine neutral clips added, and under two
recording-QC exclusions. Outputs are in
`derivatives/connectivity/SEED_V/all_video_replication_preproc_v2/`, and that
directory's `RESULTS.md` states the locked outcome.

## SEED-IV complementary replication

SEED-IV has no disgust condition, so it cannot run the direct replication
contrast. Its locked endpoint is the same beta |ISFC| summary with fear versus
sadness across all 18 fear and 18 sadness videos.

```bash
sbatch jobs/preprocess_seed_iv.sbatch
sbatch jobs/analyze_seed_iv_replication.sbatch
sbatch jobs/analyze_seed_iv_central_roi.sbatch
```

A secondary neutral-inclusive model refits the ten scalar outcomes with the 18
neutral clips added, harmonized with the SEED-V and SEED-VII neutral-inclusive
sensitivities. It reuses the locked run's cached non-neutral ISFC and extracts
only the neutral clips, which is valid because leave-one-subject-out ISFC is
computed independently within each stimulus:

```bash
sbatch jobs/analyze_seed_iv_neutral_inclusive.sbatch
```

Outputs are written alongside the locked run as
`neutral_inclusive_isfc_scalar_{omnibus,adjusted_means,posthoc}.csv`.

## Cross-dataset comparison

Two cross-dataset summaries live in
`derivatives/connectivity/CROSS_DATASET_SEED_IV_V_VII/`:

- `locked_beta_isfc_cross_dataset.csv` and `RESULTS.md` record the locked beta
  |ISFC| fear contrast in all three datasets, including the failed SEED-V
  replication.
- The beta same-channel ISC comparison, which is the one outcome corrected in
  all three, with scalp maps and the full statistics table:

```bash
python src/plot_beta_isc_cross_dataset.py
```

That script needs per-channel neutral templates, which the locked runs did not
cache. Build them once per dataset with:

```bash
python src/extract_neutral_channel_templates.py --dataset SEED_VII
python src/extract_neutral_channel_templates.py --dataset SEED_V
python src/extract_neutral_channel_templates.py --dataset SEED_IV
```

Per-emotion maps use a perceptually uniform sequential colormap because the
values are all positive; only the signed contrast maps use a diverging map.
Both are descriptive, as the statistics are whole-scalp.

### Edge-pattern (RSA) analyses

Two representational analyses ask whether the *spatial topology* of ISFC edges,
rather than its whole-scalp magnitude, carries reproducible structure. Both keep
the 1,891 off-diagonal edges, mean-center and L2-normalize them, and control
FWER with a maximum statistic across 40 outcomes per dataset pair.

```bash
sbatch jobs/analyze_cross_dataset_emotion_edge_patterns.sbatch
sbatch jobs/analyze_full_isfc_edge_patterns.sbatch
```

`CROSS_DATASET_EMOTION_EDGE_RSA/` tests emotion-category topology and is
**negative**: no common corrected outcome across datasets, and the stimulus
audit shows movie sources are extensively reused, so the comparisons are not
stimulus-independent either.

`CROSS_DATASET_FULL_EDGE_RSA/` tests clip-level topology and is **positive**: at
least one full-edge feature replicated in all three datasets as an
intersection-union result, with exact-clip reproducibility stronger than
emotion-category structure. That supports reproducible stimulus-specific
representations and heterogeneity within nominal emotion categories; it does not
show that emotional complexity caused the heterogeneity, because audiovisual and
narrative features were not controlled.

The locked cross-dataset beta table is assembled by
`src/seed_v/summarize_cross_dataset.py`, and session-to-session change is
summarized by `src/analyze_log_relative_psd_isc_habituation.py`
(`derivatives/connectivity/de_isc_habituation/`).

## SEED family v2 preprocessing and valence models

Reruns SEED, SEED-france and SEED-germany through the identical v2 sequence so
they can be compared with the discrete-emotion datasets on the same endpoint.

```bash
sbatch jobs/preprocess_seed_family.sbatch SEED
sbatch jobs/preprocess_seed_family.sbatch SEED-france
sbatch jobs/preprocess_seed_family.sbatch SEED-germany
```

The dataset is a positional argument because the site `sbatch` wrapper forces
`--export=NONE`. Each job processes its recordings sequentially, roughly 1.5
minutes each, and writes the combined `metadata.csv` at the end. Passing
`--array=1-N` instead processes one recording per task, after which the
metadata must be combined with `src/combine_metadata.py`.

The v2 wrapper reuses the SEED-VII montage, whose 62 channels are in the same
order as this family's, rather than the v1 Neuroscan montage that approximated
CB1 and CB2 from the 10-05 system. Metadata records both `clip_id`, the film
identity that repeats across sessions, and `stimulus_id`, the session-specific
cell that ISC is computed within.

Then fit the valence models, which use the same ten scalar outcomes and Holm
correction, with neutral as the reference level:

```bash
python src/seed_family/analyze_valence_isc.py --dataset SEED
python src/seed_family/analyze_valence_isc.py --dataset SEED-france
python src/seed_family/analyze_valence_isc.py --dataset SEED-germany
```

These datasets test emotional-versus-neutral only. Their categories are valence,
so they cannot address the "sadness is lowest" half of the beta ISC pattern.

## Main output locations

```text
derivatives/preprocessed/<DATASET>[_v2]/
    epochs/                         Preprocessed trial arrays
    artifact_masks/                 4-s amplitude and muscle-suspect masks (v2)
    qc/                             Fitted ICA and component scores (v2)
    metadata.csv                    Combined trial metadata

derivatives/connectivity/SEED_VII/all_video_mixed_effects_preproc_v2/
    full/                           Primary scalar and regional models
    center_52s/  sensitivities/     Duration, intensity and neutral variants
    RESULTS_AND_METHODS.md          Interpretation and figure guide

derivatives/connectivity/SEED_V/all_video_replication_preproc_v2/
derivatives/connectivity/SEED_IV/all_video_replication_preproc_v2/
    isfc_scalar_*.csv               Locked scalar models
    neutral_inclusive_*.csv         Secondary neutral-inclusive models
    RESULTS.md                      Locked outcome

derivatives/connectivity/CROSS_DATASET_SEED_IV_V_VII/
    locked_beta_isfc_cross_dataset.csv   Locked fear contrast, all datasets
    beta_isc_cross_dataset_table.{csv,md}  Beta ISC statistics
    beta_isc_*_topomaps.png              Descriptive scalp maps
    RESULTS.md                           Cross-dataset interpretation

derivatives/connectivity/SEED/inter_subject_log_relative_psd_isc/{full,middle_60s}/
    *_inter-subject-log-relative-psd-isc.npz
                                    v1 group PSD ISC and Wasserstein matrices
    templates/                      Stimulus and emotion templates
    permutation_tests/              Emotion-contrast statistics
```

## Software

The analysis uses Python with NumPy, pandas, SciPy, MNE-Python,
statsmodels, scikit-learn, matplotlib, and openpyxl.
