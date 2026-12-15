# Windowing

data/windowing.py: builds the 8-observed / 12-predicted-step windows plus
the per-frame social graph for the real datasets (ATC and others, default
stride 4). experiment/overlap_windows_open_field.py: dedicated experiment
comparing overlapping vs non-overlapping windows on the SFM open-field
scenario, including a diagnosis of the autocorrelation introduced by
overlap. The equivalent construction for SFM (non-overlapping windows,
stride = sequence length) lives in
../00_common/sfm/generate_dataset.py::build_windows_from_run, reused by
every SFM experiment — not duplicated here.
