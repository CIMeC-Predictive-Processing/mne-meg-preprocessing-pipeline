# DAD MEG Preprocessing Pipeline

This is the GitHub-friendly version of the pipeline overview. The same diagram
is also available as a standalone local HTML file in
`meg_preprocessing_pipeline.html`.

```mermaid
flowchart TB
    config["Shared config.toml<br/>subject, session, task, runs<br/>eye-tracker channels, ICA settings"]
    raw["BIDS-style raw FIFs<br/>sub-XX/ses-YYYYMMDD/meg/*_task-movdot_run-*_meg.fif"]
    site["BIDS-style MEGIN site links<br/>*_acq-crosstalk_meg.fif<br/>*_acq-calibration_meg.dat"]

    config --> raw
    site --> s01_detect

    subgraph stage01["code/01_maxfilter.py"]
        s01_detect["Read each raw run<br/>detect noisy and flat channels<br/>with find_bad_channels_maxwell"]
        s01_union["Apply union bad-channel list<br/>to every run"]
        s01_head["Fix magnetometer coil types<br/>choose common destination head position<br/>from run closest to mean"]
        s01_sss["Run Maxwell filtering per acquisition run<br/>No temporalSSS<br/>raw runs are not concatenated"]

        s01_detect --> s01_union --> s01_head --> s01_sss
    end

    raw --> s01_detect
    s01_sss --> maxout["MaxFiltered FIFs<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/meg/*_desc-maxfilter_meg.fif"]
    s01_sss -.-> rep01["Report<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/reports/01_maxfilter.html"]

    subgraph stage02["code/02_artefact_annotation.py"]
        s02_manual["Manual eye review per selected run<br/>frontal MEG + MISC001-MISC006<br/>labels: BAD_blink, BAD_eye_movement"]
        s02_eye["Save manual eye annotations<br/>manual_eye/*_manual_eye-annot.fif"]
        s02_muscle["Detect muscle artefacts automatically<br/>magnetometers, 110-140 Hz<br/>z-score default threshold=10<br/>Adjust threshold after visual inspection"]
        s02_combine["Combine acquisition, manual eye,<br/>and muscle annotations"]

        s02_manual --> s02_eye
        s02_eye --> s02_combine
        s02_muscle --> s02_combine
    end

    maxout --> s02_manual
    maxout --> s02_muscle
    s02_combine --> annout["Annotated FIFs and CSVs<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/meg/*_desc-annotated_meg.fif<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/meg/*_desc-annotations.csv"]
    s02_combine -.-> rep02["Report<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/reports/02_artefact_annotation.html"]

    subgraph stage03["code/03_ica.py"]
        s03_prepare["Prepare annotated runs for fitting<br/>copy MEG channels only<br/>resample to 200 Hz<br/>filter 1-40 Hz"]
        s03_fit["Concatenate prepared copies<br/>fit FastICA<br/>30 components, seed 97<br/>reject_by_annotation = true"]
        s03_review["Manual ICA review<br/>sources, topographies,<br/>eye-tracker guide, component properties"]
        s03_exclude{"Edit component exclusions<br/>before applying ICA"}
        s03_apply["Apply ICA to each original annotated run<br/>preserve run boundaries, annotations,<br/>and non-MEG channels"]

        s03_prepare --> s03_fit --> s03_review --> s03_exclude --> s03_apply
    end

    annout --> s03_prepare
    s03_fit --> icamodel["Subject/session ICA model<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/meg/*_desc-ica_ica.fif"]
    s03_apply --> icaout["ICA-cleaned FIFs<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/meg/*_desc-ica_meg.fif"]
    s03_apply -.-> rep03["Report<br/>derivatives/mne-preprocessing/sub-XX/ses-YYYYMMDD/reports/03_ica.html"]

    classDef input fill:#eef6ff,stroke:#3f6f9f,color:#1b334d;
    classDef output fill:#f1f8ee,stroke:#4c8743,color:#223a21;
    classDef report fill:#fff7df,stroke:#b8871f,color:#4d3a11;
    classDef manual fill:#f8edf5,stroke:#9a4f82,color:#46233b;
    classDef process fill:#f7f7f7,stroke:#555,color:#222;

    class config,raw,site input;
    class maxout,annout,icamodel,icaout output;
    class rep01,rep02,rep03 report;
    class s02_manual,s02_eye,s03_review,s03_exclude manual;
    class s01_detect,s01_union,s01_head,s01_sss,s02_muscle,s02_combine,s03_prepare,s03_fit,s03_apply process;
```
