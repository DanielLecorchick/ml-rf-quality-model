"""Allowlisted observation-level dashboard RF summary schema."""

FEATURE_SCHEMA = "dashboard-rf-compact-v1"
FEATURE_PREFIX = "feature__"
# Dashboard sqa-0.1 feature schema. Metadata cannot become a predictor by taking the prefix.
SUMMARY_FAMILIES = (
    "above_noise_bin_fraction",
    "amplitude_kurtosis",
    "crest_factor_db",
    "fft_bin_width_hz",
    "max_step_over_rms",
    "mean_component_power_fraction",
    "noise_psd_db_native_per_hz",
    "nonfinite_fraction",
    "peak_amplitude_native",
    "peak_baseband_hz",
    "power_db_native",
    "received_bandwidth_99_hz",
    "repeat_pair_fraction",
    "rms_native",
    "signal_detected_proxy",
    "spectral_contrast_db",
    "spectral_entropy",
    "spectral_flatness",
    "spectral_region_count",
    "zero_fraction",
)
SPECIAL_FEATURES = {
    "longest_gap_seconds_worst",
    "longest_repeated_run_seconds_worst",
    "longest_zero_run_seconds_worst",
    "missing_fraction_worst",
    "nonfinite_sample_fraction_worst",
    "signal_presence_fraction_valid_min_channel",
    "unreadable_samples_worst",
}
RF_FEATURES = {
    f"{FEATURE_PREFIX}{family}_{stat}"
    for family in SUMMARY_FAMILIES
    for stat in ("max", "mean", "min", "p05", "p50", "p95")
} | {FEATURE_PREFIX + name for name in SPECIAL_FEATURES}
COMPACT_FEATURES = {f"{FEATURE_PREFIX}{family}_mean" for family in SUMMARY_FAMILIES} | {
    FEATURE_PREFIX + name for name in SPECIAL_FEATURES
}
