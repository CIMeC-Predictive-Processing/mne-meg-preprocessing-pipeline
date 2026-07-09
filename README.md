# MNE MEG Preprocessing Pipeline

Example MNE-Python preprocessing pipeline for MEG data in a BIDS-oriented
folder layout. The pipeline is heavily based on the FLUX pipeline (Ferrante et al., 2022)
and adapted to our lab’s preprocessing experience. It contains paired
Jupyter notebooks and Python scripts so users can either step through the
workflow interactively or run the same processing from scripts.

Raw data and derivatives are intentionally excluded from GitHub.
In the local cluster copy, example data for two subjects are available under:

```text
/Volumes/MORWUR/Projects/SHARED/mne-meg-preprocessing-pipeline/sub-06
/Volumes/MORWUR/Projects/SHARED/mne-meg-preprocessing-pipeline/sub-07
```

To try the pipeline on another dataset, place the BIDS-style subject folder
next to `code/` in the project root, then update `config.toml` with the subject,
session, task, and runs to process.

The current example covers:

- Maxwell filtering and bad-channel harmonization.
- Artefact annotation using manual eye review from MISC eye-tracker channels
  plus automatic muscle annotation.
- ICA fitting across configured runs and application back to each run.

## Repository Contents

```text
.
├── code/
│   ├── 01_maxfilter.ipynb
│   ├── 01_maxfilter.py
│   ├── 02_artefact_annotation.ipynb
│   ├── 02_artefact_annotation.py
│   ├── 03_ica.ipynb
│   └── 03_ica.py
├── config.toml
├── dataset_description.json
├── participants.tsv
└── meg_preprocessing_pipeline.html
```


## Expected Local Data Layout

The code expects a BIDS-oriented MEG layout:

```text
sub-XX/
└── ses-YYYYMMDD/
    └── meg/
        ├── sub-XX_ses-YYYYMMDD_task-movdot_run-01_meg.fif
        ├── sub-XX_ses-YYYYMMDD_task-movdot_run-02_meg.fif
        ├── sub-XX_ses-YYYYMMDD_acq-crosstalk_meg.fif
        └── sub-XX_ses-YYYYMMDD_acq-calibration_meg.dat

sub-emptyroom/
└── ses-YYYYMMDD/
    └── meg/
        └── sub-emptyroom_ses-YYYYMMDD_task-noise_meg.fif

derivatives/
└── mne-preprocessing/
    └── sub-XX/
        └── ses-YYYYMMDD/
            ├── meg/
            └── reports/
```

Eye review uses analog eye-tracker channels stored inside
the FIF files as `MISC001`-`MISC006`.

## Configuration

Edit `config.toml` before running any notebook or script:

```toml
[dataset]
subject = "06"
session = "20260526"
task = "movdot"
runs = [1, 2, 3]
```

The `root` setting can remain `"."` when `config.toml` stays in the project
root. This keeps the folder movable.

## Running The Notebooks

Start Jupyter from the project root:

```bash
cd /path/to/mne-meg-preprocessing-pipeline
jupyter lab
```

Then run the notebooks in order:

1. `code/01_maxfilter.ipynb`
2. `code/02_artefact_annotation.ipynb`
3. `code/03_ica.ipynb`

The notebooks search upward from the current working directory to find
`config.toml`, so opening them from `code/` is fine.

## Running The Scripts

The companion scripts use the same code logic and the same `config.toml`:

```bash
python code/01_maxfilter.py
python code/02_artefact_annotation.py
python code/03_ica.py
```

The scripts search upward from their own location to find `config.toml`.

## Outputs

Outputs are written under:

```text
derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/
```

Main output names:

- `*_desc-maxfilter_meg.fif`
- `*_desc-annotated_meg.fif`
- `*_desc-annotations.csv`
- `manual_eye/*_desc-manualeye-annot.fif`
- `*_desc-ica_ica.fif`
- `*_desc-ica_meg.fif`

HTML reports are written under:

```text
derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/reports/
```

## Notes For Reuse

- Change `config.toml` variables.
- The current pipeline is BIDS-oriented, but not yet BIDS (e.g. missing .tsv and task info)
  conversion workflow for all experiment files.
- Do not commit raw FIF, EDF, MAT, or derivative files to GitHub.

## References
Ferrante, O., Liu, L., Minarik, T., Gorska, U., Ghafari, T., Luo, H., & Jensen, O. (2022). FLUX: A pipeline for MEG analysis. NeuroImage, 253, 119047.

