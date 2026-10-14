"""Apply Maxwell filtering after identifying bad MEG sensors.

This script is the Python-script version of ``01_maxfilter.ipynb``. It keeps
the notebook processing order intact while replacing inline notebook plots with
an MNE report saved under the subject-specific reports directory.

Usage
-----
Run from any working directory with the Python environment that has MNE-Python
installed:

    python /Volumes/MORWUR/Projects/SHARED/mne-meg-preprocessing-pipeline/code/01_maxfilter.py

To process a different participant or session, edit ``config.toml``. The main
settings are ``dataset.subject``, ``dataset.session``, ``dataset.task``, and
``dataset.runs``.

Inputs
------
The script expects the BIDS-oriented example layout:

    <ROOT>/sub-<subject>/ses-<session>/meg/*_task-<task>_run-<run>_meg.fif
    <ROOT>/sub-<subject>/ses-<session>/meg/*_acq-crosstalk_meg.fif
    <ROOT>/sub-<subject>/ses-<session>/meg/*_acq-calibration_meg.dat

Outputs
-------
Maxwell-filtered FIF files are written one run at a time:

    <ROOT>/derivatives/mne-preprocessing/sub-<subject>/ses-<session>/meg/*_desc-maxfilter_meg.fif

Diagnostic plots that were shown inline in the notebook are collected in:

    <ROOT>/derivatives/mne-preprocessing/sub-<subject>/ses-<session>/reports/01_maxfilter.html

Key assumptions
---------------
Bad channels are detected separately for every acquisition run, the union of
those bad channels is applied to every run, a common destination head position
is selected from the real acquisition run closest to the average head position,
and Maxwell filtering is applied independently per run. Raw acquisition runs
are not concatenated before Maxwell filtering.
"""

# %%
from pathlib import Path
try:
    import tomllib
except ModuleNotFoundError:  # pragma: no cover - for Python < 3.11
    import tomli as tomllib
import numpy as np
import matplotlib

# Use a non-interactive backend so figures can be captured into the report when
# the script is run outside a notebook session.
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import mne
mne.viz.set_browser_backend("matplotlib")
from mne_bids_pipeline._viz import plot_auto_scores
from mne_bids_pipeline._report import _add_raw, _get_prefix_tags, _open_report
from mne_bids import BIDSPath

# %%
# -----------------------------------------------------------------------------
# Load shared configuration
# -----------------------------------------------------------------------------
# All user-facing settings live in config.toml. If ``root`` is relative, it is
# interpreted relative to the config file so the whole folder can be moved.

script_dir = Path(__file__).resolve().parent
for candidate_root in (script_dir, *script_dir.parents):
    config_file = candidate_root / "config.toml"
    if config_file.exists():
        break
else:
    raise FileNotFoundError(
        "Could not find config.toml. Keep it in the BIDS dataset root "
        "or update the script config lookup."
    )

with config_file.open("rb") as fid:
    config = tomllib.load(fid)

root = Path(config["paths"]["root"])
if not root.is_absolute():
    root = (config_file.parent / root).resolve()

subject = str(config["dataset"]["subject"]).zfill(2)
session = str(config["dataset"]["session"])
task = str(config["dataset"]["task"])
run_labels = [f"{int(run):02d}" for run in config["dataset"]["runs"]]

bids_subject = f"sub-{subject}"
bids_session = f"ses-{session}"
bids_prefix = f"{bids_subject}_{bids_session}_task-{task}"

raw_dir = root / bids_subject / bids_session / "meg"
deriv_root = root / config["paths"]["derivatives"]
deriv_dir = deriv_root / bids_subject / bids_session / "meg"
report_dir = deriv_root / bids_subject / bids_session / "reports"
deriv_dir.mkdir(parents=True, exist_ok=True)
report_dir.mkdir(parents=True, exist_ok=True)

report_file = report_dir / "01_maxfilter.html"
report = mne.Report(title=f"01 MaxFilter - {bids_subject} {bids_session}")

raw_files = [
    raw_dir / f"{bids_prefix}_run-{run}_meg.fif"
    for run in run_labels
]
missing_raw_files = [path for path in raw_files if not path.is_file()]
if missing_raw_files:
    missing = "\n  ".join(str(path) for path in missing_raw_files)
    raise FileNotFoundError(f"Missing configured raw FIF files:\n  {missing}")

sss_files = {
    raw_file: deriv_dir / f"{bids_prefix}_run-{run}_desc-maxfilter_meg.fif"
    for raw_file, run in zip(raw_files, run_labels, strict=True)
}

print("Config file:")
print("  ", config_file)
print("Pipeline root:")
print("  ", root)
print("Subject/session/task/runs:")
print("  ", bids_subject, bids_session, task, run_labels)

print("Raw files:")
for raw_file in raw_files:
    print("  ", raw_file)

print("\nOutput files:")
for raw_file, sss_file in sss_files.items():
    print("  ", sss_file)

print("\nReport file:")
print("  ", report_file)


# %%
# -----------------------------------------------------------------------------
# Calibration and cross-talk files
# -----------------------------------------------------------------------------
# These site-specific files should come from the local MEG facility. They are
# required both for bad-channel detection with Maxwell filtering and for the
# final SSS reconstruction.

crosstalk_file = raw_dir / f"{bids_subject}_{bids_session}_acq-crosstalk_meg.fif"
calibration_file = raw_dir / f"{bids_subject}_{bids_session}_acq-calibration_meg.dat"

if not crosstalk_file.is_file():
    raise FileNotFoundError(crosstalk_file)
if not calibration_file.is_file():
    raise FileNotFoundError(calibration_file)

print(crosstalk_file)
print(calibration_file)


# %%
# -----------------------------------------------------------------------------
# Read raw acquisition runs
# -----------------------------------------------------------------------------
# All runs are loaded because the bad-channel detection and Maxwell filtering
# steps operate on the signal. Processing remains run-wise throughout the script.

raws = {}
for raw_file in raw_files:
    print(f"\nReading {raw_file.name}")
    raws[raw_file] = mne.io.read_raw_fif(raw_file, preload=True, verbose=True)

print("\nLoaded runs:")
for raw_file, raw in raws.items():
    print(
        f'{raw_file.name}: {raw.info["nchan"]} channels, '
        f'{raw.n_times} samples, sfreq={raw.info["sfreq"]}'
    )


# %%
# -----------------------------------------------------------------------------
# Automatic bad-channel detection per run
# -----------------------------------------------------------------------------
# Each run is inspected independently, then the union of noisy and flat channels
# is applied to every run so the channel basis is consistent downstream.

def _chs_html(chs: list[str]) -> str:
    """Generate HTML representation of channel list."""
    if not chs:
        return "<p><em>None</em></p>"
    else:
        # making it a badge decreases text size, so we bump it back up by making
        # it h5
        return (
            "<h5>\n"
            + "\n".join(
                '  <span class="badge bg-secondary rounded-pill float-none me-1">'
                + f'<code class="badge">{ch}</code></span>'
                for ch in chs
            )
            + "\n</h5>"
        )

detected_bads = {}
for raw_file, raw in raws.items():
    print(f"\nDetecting bad channels in {raw_file.name}")
    raw_for_detection = raw.copy()
    raw_for_detection.info["bads"] = []

    auto_noisy_chs, auto_flat_chs, auto_scores = mne.preprocessing.find_bad_channels_maxwell(
        raw_for_detection,
        cross_talk=str(crosstalk_file),
        calibration=str(calibration_file),
        return_scores=True,
        verbose=True,
        coord_frame = config.get("coord_frame", "meg")
    )

    detected_bads[raw_file] = {
        "noisy": list(auto_noisy_chs),
        "flat": list(auto_flat_chs),
    }

    print("noisy =", auto_noisy_chs)
    print("flat  =", auto_flat_chs)

    text_html = (
        '<hr>\n<p class="mb-0">Automatically detected noisy channels:</p>\n'
        f"{_chs_html(auto_noisy_chs)}"
    )
    text_html += (
        '<hr>\n<p class="mb-0">Automatically detected flat channels:</p>\n'
        f"{_chs_html(auto_flat_chs)}"
    )

report.add_html(text_html, title="Bad-channel detection", section="Bad channels")
figs = plot_auto_scores(auto_scores, ch_types = ["meg"])
report.add_figure(
    fig=figs,
    caption=["Automatically detected bad-channel scores", "Automatically detected flat-channel scores"],
    section="Data quality",
    title="Bad-channel detection",
    replace=True,
)
for fig in figs:
    plt.close(fig)
    
union_bad_channels = sorted({
    ch
    for run_bads in detected_bads.values()
    for ch in (run_bads["noisy"] + run_bads["flat"])
})

print("\nUnion of bad channels across all runs:")
print(union_bad_channels)


# %%
# -----------------------------------------------------------------------------
# Bad-channel decision record
# -----------------------------------------------------------------------------
# Keep the notebook's printed summary as the first text record of which sensors
# were noisy or flat before applying a common bad-channel list.

for raw_file, run_bads in detected_bads.items():
    print(raw_file.name)
    print("  noisy:", run_bads["noisy"])
    print("  flat: ", run_bads["flat"])

print("\nFinal bad-channel list applied to every run:")
print(union_bad_channels)


# %%
# -----------------------------------------------------------------------------
# Report bad-channel time courses
# -----------------------------------------------------------------------------
# The notebook displayed these traces inline. In the script, the figure is
# created without opening a window and then added to the MNE report.

example_bad_channels = union_bad_channels[:4]
first_raw_file = raw_files[0]

if example_bad_channels:
    raw_bad_preview = raws[first_raw_file].copy().pick(example_bad_channels)
    fig = raw_bad_preview.plot(
        proj=False,
        show=False,
        title=f"Detected bad-channel traces - {first_raw_file.name}",
    )
    report.add_figure(
        fig,
        title="Detected bad-channel traces",
        section="Bad channels",
    )
    plt.close(fig)
else:
    print("No automatic bad channels were detected, so there are no bad-channel traces to plot.")


# %%
# -----------------------------------------------------------------------------
# Report bad-channel power spectra
# -----------------------------------------------------------------------------
# Spectra for the same preview sensors are captured in the report so the HTML
# output replaces the notebook's inline PSD display.

if example_bad_channels:
    n_fft = 2000
    temp_psd = raw_bad_preview.compute_psd(
        method="welch",
        fmin=1,
        fmax=200,
        n_fft=min(n_fft, raw_bad_preview.n_times),
        n_overlap=min(int(n_fft / 2), max(raw_bad_preview.n_times - 1, 0)),
    )
    fig = temp_psd.plot(show=False)
    report.add_figure(
        fig,
        title="Detected bad-channel spectra",
        section="Bad channels",
    )
    plt.close(fig)
else:
    print("No automatic bad channels were detected, so there are no bad-channel spectra to plot.")


# %%
# -----------------------------------------------------------------------------
# Apply common bad-channel list
# -----------------------------------------------------------------------------
# Replace any pre-existing header bad labels with the union derived above so the
# MaxFilter decision is explicit and reproducible.

for raw_file, raw in raws.items():
    raw.info["bads"] = list(union_bad_channels)
    print(raw_file.name, "bads =", raw.info["bads"])


# %%
# -----------------------------------------------------------------------------
# Harmonize MEGIN magnetometer coil types
# -----------------------------------------------------------------------------
# This follows the FLUX recommendation to make magnetometer coil definitions
# compatible across MEGIN systems before applying Maxwell filtering.

for raw_file, raw in raws.items():
    raw.fix_mag_coil_types()
    print(f"Checked magnetometer coil types for {raw_file.name}")


# %%
# -----------------------------------------------------------------------------
# Common destination head position
# -----------------------------------------------------------------------------
# Select the acquisition run whose head origin is closest to the average head
# origin across all loaded runs. Positions are compared in MEG device
# coordinates, which represent where the head was inside the helmet.

head_origin_dev = {}

for raw_file in raw_files:
    raw = raws[raw_file]
    # Check and set identity transform if dev_head_t is missing
    if raw.info.get("dev_head_t") is None:
        # Added by FB
        raw.info["dev_head_t"] = mne.transforms.Transform(
            "meg", "head", np.eye(4)
        )
        origin = (0., 0., 0.)
    else:
        dev_head_t = raw.info["dev_head_t"]
        # info["dev_head_t"] maps device -> head. Invert it so the
        # translation is the head origin expressed in device coordinates.
        head_dev_t = mne.transforms.invert_transform(dev_head_t)
        head_origin_dev[raw_file] = head_dev_t["trans"][:3, 3]
        origin = head_origin_dev[raw_file]#Added by FB
    try:
        chpi_amplitudes = mne.chpi.compute_chpi_amplitudes(
            raw,
            t_step_min=0.01,
            t_window="auto",
        )

        snr_dict = mne.chpi.compute_chpi_snr(
            raw,
            t_step_min=0.01,
            t_window="auto",
        )

        chpi_locs = mne.chpi.compute_chpi_locs(
            raw.info, chpi_amplitudes
        )

        head_pos = mne.chpi.compute_head_pos(
            raw.info,
            chpi_locs,
            gof_limit=0.98,
            dist_limit=0.005,
        )

        output_file = deriv_dir / f"{raw_file.stem}_headpos.pos"
        mne.chpi.write_head_pos(output_file, head_pos)

        print(f"Head position saved: {output_file}")

    except Exception as e:
        print(
            "No cHPI data found or error in computing head position for",
            raw_file.name,
        )
        print(f"{type(e).__name__}: {e}")

    report.add_raw(
        raw=raw,
        title=f"Raw - {raw_file.name}",
        tags=("data-quality",),
    )

valid_raw_files = [
    raw_file for raw_file in raw_files
    if raw_file in head_origin_dev
]

missing_raw_files = [
    raw_file for raw_file in raw_files
    if raw_file not in head_origin_dev
]

print(f"Files with head-position estimates: {len(valid_raw_files)}")
print(f"Files without estimates: {len(missing_raw_files)}")

for raw_file in missing_raw_files:
    print("Missing:", raw_file)

#if not valid_raw_files:
#    raise RuntimeError("No files have valid head-position estimates.")
#
#head_positions = np.vstack([
#    head_origin_dev[raw_file] for raw_file in valid_raw_files
#])
#
#mean_head_position = head_positions.mean(axis=0)
#
#distance_to_mean = {
#    raw_file: np.linalg.norm(head_origin_dev[raw_file] - mean_head_position)
#    for raw_file in raw_files
#}

#destination_file = min(distance_to_mean, key=distance_to_mean.get)
#destination = raws[destination_file].info["dev_head_t"]

#print("Average head origin in device coordinates [m]:", mean_head_position)
#print("\nDistance from average head position:")
#for raw_file in raw_files:
#    print(f"{raw_file.name}: {distance_to_mean[raw_file] * 1000:.2f} mm")
#
#print("\nCommon destination run:", destination_file.name)
#print(destination)

# %%
# -----------------------------------------------------------------------------
# Maxwell filtering per acquisition run
# -----------------------------------------------------------------------------
# SSS is applied independently to every raw run using the common destination
# head position selected above. The raw runs are not concatenated at this stage.

raws_sss = {}
for raw_file, raw in raws.items():
    print(f"\nApplying Maxwell filtering to {raw_file.name}")
    if config.get("coord_frame", "meg") == "head":
        raws_sss[raw_file] = mne.preprocessing.maxwell_filter(
            raw,
            cross_talk=str(crosstalk_file),
            calibration=str(calibration_file),
            destination=destination,
            st_duration=None,
            st_correlation=0.98,
            verbose=True,
            origin=origin,
            coord_frame = config.get("coord_frame", "meg")
            )
    else:
        raws_sss[raw_file] = mne.preprocessing.maxwell_filter(
            raw,
            cross_talk=str(crosstalk_file),
            calibration=str(calibration_file),
            st_duration=None,
            st_correlation=0.98,
            verbose=True,
            origin=origin,
            coord_frame = config.get("coord_frame", "meg")
            )
        
    report.add_raw(
        raw=raws_sss[raw_file],
        title=f"Maxwell filtered - {raw_file.name}",
        tags=("data-quality",),
    )
    # %%
    # -----------------------------------------------------------------------------
    # Report each-run raw power spectrum
    # -----------------------------------------------------------------------------
    # This replaces the notebook's inline ``%matplotlib inline`` PSD display for each acquisition run.
    fig = raws[raw_file].compute_psd(fmax=200, n_fft=min(1000, raws[raw_file].n_times)).plot(
        show=False
    )
    report.add_figure(
        fig,
        title=f"Raw spectra before Maxwell filtering - {raw_file.name}",
        section="PSD comparison",
    )
    plt.close(fig)

    # %%
    # -----------------------------------------------------------------------------
    # Report Maxwell-filtered power spectrum
    # -----------------------------------------------------------------------------
    # Capture the post-SSS PSD so the report contains the before/after comparison
    # that was previously inspected inline in the notebook.

    fig = raws_sss[raw_file].compute_psd(fmax=200, n_fft=min(1000, raws_sss[raw_file].n_times)).plot(
        show=False
    )
    report.add_figure(
        fig,
        title=f"Maxwell-filtered spectra - {raw_file.name}",
        section="PSD comparison",
    )
    plt.close(fig)

# %%
# -----------------------------------------------------------------------------
# Save Maxwell-filtered FIF files
# -----------------------------------------------------------------------------
# Raw inputs are not overwritten. Every output receives a BIDS-derivative
# ``desc-maxfilter`` label and is saved under the configured derivatives root.

for raw_file, raw_sss in raws_sss.items():
    # Added by FB
    print(f"\nApplying Notch filtering at 50 Hz to {raw_file.name}")
    raw_sss.notch_filter(
    freqs=50,
    n_jobs=1,
    method='spectrum_fit', #added by FB
    )
    output_file = sss_files[raw_file]
    raw_sss.save(output_file, overwrite=True)
    print("Saved", output_file)  

    report.add_raw(
        raw=raws_sss[raw_file],
        title=f"Notched - {raw_file.name}",
        tags=("data-quality",),
    )  

    # %% Added by FB to show notched data
    # -----------------------------------------------------------------------------
    # Report Notched power spectrum
    # -----------------------------------------------------------------------------
    # Capture the post-Notch PSD so the report contains the before/after comparison
    # that was previously inspected inline in the notebook.

    fig = raws_sss[raw_file].compute_psd(fmax=200, n_fft=min(1000, raws_sss[raw_file].n_times)).plot(
        show=False
    )
    report.add_figure(
        fig,
        title=f"Notched-filtered spectra - {raw_file.name}",
        section="PSD comparison",
    )
    plt.close(fig)

# %%
def _chs_html(chs: list[str]) -> str:
    """Generate HTML representation of channel list."""
    if not chs:
        return "<p><em>None</em></p>"
    else:
        # making it a badge decreases text size, so we bump it back up by making
        # it h5
        return (
            "<h5>\n"
            + "\n".join(
                '  <span class="badge bg-secondary rounded-pill float-none me-1">'
                + f'<code class="badge">{ch}</code></span>'
                for ch in chs
            )
            + "\n</h5>"
        )

# -----------------------------------------------------------------------------
# Save the MNE report
# -----------------------------------------------------------------------------
# The report collects the diagnostic figures that were inline in the notebook
# and stores them next to the other preprocessing derivatives.

report.save(report_file, overwrite=True)
print("Saved report", report_file)
