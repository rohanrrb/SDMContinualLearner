"""NGA configuration: one dataclass covering every independently-selectable module and
hyperparameter (see EXPERIMENTS.md's NGA section), plus named presets for every planned
experiment (NGA-0..NGA-8 and the full-NGA ablations).

Every field is reachable from the CLI in run_nga.py as --nga_<field_name>; see add_nga_args().
"""
import dataclasses
from dataclasses import dataclass, field, fields, replace
from typing import Optional

# commitment_kind -> (natural scale name, plausible commitment_c0 range). Used only to catch
# obviously-mismatched scales (e.g. a raw activation-count c0 of 5e5 applied to a [0,1]-bounded
# EMA firing rate), per the spec's "must not silently mix incompatible commitment scales."
_COMMITMENT_SCALE = {
    "activation_count": ("count", (1e2, 1e8)),
    "gate_mass": ("count", (1e2, 1e8)),
    "weighted_activity": ("count", (1e2, 1e8)),
    "ema_activity": ("rate", (1e-3, 2.0)),
    "grad_importance": ("unbounded", (1e-6, 1e4)),
}


@dataclass
class NGAConfig:
    # --- overall mode ---
    gaba_mode: str = "off"                 # "off" (pure NGA) | "compatible" (upstream GABA ramp; recruitment-only control)
    k_fixed: int = 10                      # nominal k: breadth_mode="fixed", and NGA-0's plain top-k

    # --- B. novelty estimation ---
    novelty_kind: str = "max_sim"           # "max_sim" | "topm_mean" | "constant" | "shuffled"
    novelty_topm: int = 5
    novelty_constant: float = 0.5
    novelty_calibration: str = "running_meanvar"   # "none" | "fixed_threshold" | "running_meanvar" | "running_quantile"
    novelty_fixed_lo: float = 0.0
    novelty_fixed_hi: float = 1.0
    novelty_ema_rate: float = 0.01
    novelty_quantile_lo: float = 0.05
    novelty_quantile_hi: float = 0.95
    novelty_shuffle_seed: int = 1

    # --- C. neuronal commitment ---
    commitment_kind: str = "activation_count"       # | "gate_mass" | "ema_activity" | "grad_importance" | "weighted_activity"
    commitment_normalizer: str = "saturating"        # | "exponential" | "relative_max"
    commitment_c0: float = 500_000.0
    commitment_ema_rate: float = 1e-3
    allow_scale_mismatch: bool = False

    # --- D. recruitment ---
    recruitment_mode: str = "additive"       # "disabled" | "additive" | "commitment_only" | "multiplicative" | "threshold"
    recruitment_lambda: float = 0.5

    # --- E. assembly breadth ---
    breadth_mode: str = "linear"              # "fixed" | "linear" | "sigmoid" | "threshold" | "shuffled"
    breadth_min: int = 10
    breadth_max: int = 50
    breadth_sigmoid_temp: float = 0.1
    breadth_threshold: float = 0.3
    breadth_shuffle_seed: int = 2

    # --- F. sparse gating ---
    gate_kind: str = "adaptive_topk"           # | "sparsemax" | "entmax"
    gate_mode: str = "direct"                  # | "multiplicative" (sparsemax/entmax only)
    gate_temperature: float = 1.0
    gate_temp_from_breadth: bool = True
    entmax_alpha: float = 1.5
    entmax_n_iter: int = 50

    # --- G. selective plasticity ---
    plasticity_scope: str = "disabled"         # "disabled" | "input" | "output" | "both"
    plasticity_mode: str = "linear"            # | "inverse" | "exponential" (these two use raw c_i, not c_hat, with plasticity_c0)
    plasticity_p_min: float = 0.1
    plasticity_c0: float = 500_000.0

    # --- checkpointing ---
    reset_commitment_on_load: bool = False

    def validate(self):
        scale, (lo, hi) = _COMMITMENT_SCALE[self.commitment_kind]
        if not (lo <= self.commitment_c0 <= hi) and not self.allow_scale_mismatch:
            raise ValueError(
                f"commitment_c0={self.commitment_c0} looks wrong for commitment_kind="
                f"{self.commitment_kind!r} (natural scale: {scale!r}, plausible range "
                f"[{lo:g}, {hi:g}]). Pass --nga_allow_scale_mismatch to force it anyway."
            )
        if self.breadth_max >= 1000:
            raise ValueError("breadth_max should stay far below N=1000 neurons: see the "
                              "documented s=5M dense-phase failure (0.294 acc) this guards against.")
        if self.breadth_min > self.breadth_max:
            raise ValueError("breadth_min must be <= breadth_max")
        if self.gate_kind in ("sparsemax", "entmax") and self.gate_mode not in ("direct", "multiplicative"):
            raise ValueError("gate_mode must be 'direct' or 'multiplicative' for sparsemax/entmax")
        return self


def _preset(base, **overrides):
    return replace(base, **overrides)


_DEFAULT = NGAConfig()

PRESETS = {}
PRESETS["NGA-0"] = _preset(_DEFAULT, recruitment_mode="disabled", breadth_mode="fixed",
                            plasticity_scope="disabled", gaba_mode="off")
PRESETS["NGA-1"] = _preset(PRESETS["NGA-0"], recruitment_mode="commitment_only")
PRESETS["NGA-2"] = _preset(PRESETS["NGA-1"], recruitment_mode="additive")
PRESETS["NGA-3"] = _preset(PRESETS["NGA-2"], breadth_mode="linear")
PRESETS["NGA-4"] = _preset(PRESETS["NGA-3"], plasticity_scope="both", gate_kind="adaptive_topk")
PRESETS["NGA-5"] = _preset(PRESETS["NGA-4"], gate_kind="sparsemax", gate_mode="multiplicative")
PRESETS["NGA-5-direct"] = _preset(PRESETS["NGA-5"], gate_mode="direct")
PRESETS["NGA-6"] = _preset(PRESETS["NGA-4"], gate_kind="entmax", entmax_alpha=1.5, gate_mode="multiplicative")
PRESETS["NGA-6-direct"] = _preset(PRESETS["NGA-6"], gate_mode="direct")
PRESETS["NGA-7"] = _preset(PRESETS["NGA-4"], novelty_kind="shuffled")
PRESETS["NGA-8"] = _preset(PRESETS["NGA-4"], breadth_mode="shuffled")
PRESETS["NGA-4-no_recruitment"] = _preset(PRESETS["NGA-4"], recruitment_mode="disabled")
PRESETS["NGA-4-no_novelty"] = _preset(PRESETS["NGA-4"], recruitment_mode="commitment_only")
PRESETS["NGA-4-no_breadth"] = _preset(PRESETS["NGA-4"], breadth_mode="fixed")
PRESETS["NGA-4-no_plasticity"] = _preset(PRESETS["NGA-4"], plasticity_scope="disabled")
# ema_activity's natural scale (~[0,1] firing rate) differs from the default count-scale c0=5e5,
# so this preset overrides commitment_c0 too -- see _COMMITMENT_SCALE.
PRESETS["NGA-4-ema_commitment"] = _preset(PRESETS["NGA-4"], commitment_kind="ema_activity", commitment_c0=0.1)


def build_config(preset: str, overrides: Optional[dict] = None) -> NGAConfig:
    base = PRESETS[preset] if preset != "custom" else _DEFAULT
    cfg = replace(base, **(overrides or {}))
    return cfg.validate()


_TYPE_OF = {f.name: f.type for f in fields(NGAConfig)}


def _bool(s):
    if isinstance(s, bool):
        return s
    return str(s).lower() in ("1", "true", "yes", "y", "on")


def add_nga_args(parser):
    """Adds one --nga_<field> flag per NGAConfig field, typed from its default's type."""
    for f in fields(NGAConfig):
        default = f.default
        caster = _bool if isinstance(default, bool) else type(default)
        parser.add_argument(f"--nga_{f.name}", type=caster, default=None)
    return parser


def overrides_from_args(args) -> dict:
    out = {}
    for f in fields(NGAConfig):
        v = getattr(args, f"nga_{f.name}", None)
        if v is not None:
            out[f.name] = v
    return out
