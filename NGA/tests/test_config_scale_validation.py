"""NGAConfig must reject a commitment measure/normalizer-scale c0 pairing that's obviously
mismatched (e.g. a raw activation-count c0 of 5e5 applied to a [0,1]-bounded EMA firing rate),
unless explicitly overridden."""
from NGA.config import NGAConfig
from NGA.tests._check import check

try:
    NGAConfig(commitment_kind="ema_activity", commitment_c0=500_000.0).validate()
    raise AssertionError("expected a scale mismatch to be rejected")
except ValueError:
    print("  ok: count-scale c0 on a rate-scale commitment measure is rejected")

NGAConfig(commitment_kind="ema_activity", commitment_c0=500_000.0, allow_scale_mismatch=True).validate()
print("  ok: allow_scale_mismatch=True overrides the rejection")

NGAConfig(commitment_kind="activation_count", commitment_c0=500_000.0).validate()
print("  ok: count-scale c0 on a count-scale commitment measure passes")

check(True, "all scale-validation cases behaved as expected")
print("PASS test_config_scale_validation")
