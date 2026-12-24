"""Acute model ensembles and step-test conditioning.

The caller supplies joint parameter draws and observation errors. The resulting
intervals are conditional on those assumptions and are not empirically calibrated.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple
import warnings

import numpy as np
from scipy.stats import norm

from wob_physio.model import load_global_model
from wob_physio.priors import PooledPrior, load_model_priors


def contraction_atp_rate(*, tension_cost_w: float, positive_work_w: float,
                         atp_j_per_mmol: float, work_cost: float = 1.0,
                         basal_mmol_s: float = 0.0) -> float:
    """Mean ATP demand (mmol/s) for measured mechanics, not commanded watts.

    Tension cost is k_F times mean active force, including activation. This
    product can be constrained even if force itself is unavailable. Supply
    positive work per second, not net work over a shortening/return cycle.
    """
    terms = (tension_cost_w, positive_work_w, work_cost, basal_mmol_s)
    if not all(np.isfinite(x) and x >= 0 for x in terms):
        raise ValueError("Contraction costs and positive work must be finite and nonnegative")
    if not np.isfinite(atp_j_per_mmol) or atp_j_per_mmol <= 0:
        raise ValueError("ATP free energy magnitude must be finite and positive")
    return basal_mmol_s + (tension_cost_w + work_cost * positive_work_w) / atp_j_per_mmol


ACUTE_OUTPUTS = (
    "[B_lactate]",
    "M_legs_PCr_total",
    "M_legs_Pi_total",
    "total_VO2_flux",
    "HR",
)

_ALL_MUSCLE_MODULES = ("M", "M_legs", "M_lower_back", "M_upper_back", "M_arms")

# Shared biophysical constants: (key, targets, model_default, lit_mean, lit_se)
_BIOPHYSICAL_SPECS = (
    ("v_mito_unit", tuple(f"{m}_{p}_v_mito_unit" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 32.0, 32.0, 4.5),
    ("Km_ADP", tuple(f"{m}_{p}_Km_ADP" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 0.030, 0.025, 0.008),
    ("Km_Pi", tuple(f"{m}_{p}_Km_Pi" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 2.0, 2.5, 0.5),
    ("PCr_rest", tuple(f"{m}_{p}_PCr_rest" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 29.0, 33.0, 2.0),
    ("Pi_rest", tuple(f"{m}_{p}_Pi_rest" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 3.0, 4.5, 0.5),
    ("V_gly_max", tuple(f"{m}_{p}_V_gly_max" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 22.0, 22.0, 4.0),
    ("Km_ADP_gly", tuple(f"{m}_{p}_Km_ADP_gly" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 0.065, 0.070, 0.020),
    ("Ki_lac_gly", tuple(f"{m}_{p}_Ki_lac_gly" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 26.0, 26.0, 3.0),
    ("k_lac_ox", tuple(f"{m}_{p}_k_lac_ox" for m in _ALL_MUSCLE_MODULES for p in ("Slow", "Fast")), 0.28, 0.25, 0.06),
    ("Km_MCT1", tuple(f"{m}_Km_MCT1" for m in _ALL_MUSCLE_MODULES), 4.4, 4.4, 0.6),
    ("Km_MCT4", tuple(f"{m}_Km_MCT4" for m in _ALL_MUSCLE_MODULES), 28.0, 28.0, 3.5),
    ("f_interstitial", tuple(f"{m}_f_interstitial" for m in _ALL_MUSCLE_MODULES), 0.16, 0.16, 0.025),
    ("k_mct4", ("k_mct4",), 0.40, 0.25, 0.08),
    ("k_mct1", ("k_mct1",), 0.55, 0.35, 0.10),
    ("Km_sys_lac", ("Km_sys_lac",), 4.0, 4.4, 0.6),
    ("H_k_clear", ("H_k_clear",), 0.35, 0.30, 0.08),
    ("O2_sat_normox", ("O2_sat_normox",), 0.80, 0.80, 0.06),
)

def fitness_z_to_quantile(z: float) -> float:
    """Convert standardized fitness z-score to population quantile in (0, 1)."""
    return float(norm.cdf(float(z)))


def quantile_to_fitness_z(q: float) -> float:
    """Convert population quantile in (0, 1) to standardized fitness z-score."""
    return float(norm.ppf(np.clip(float(q), 1e-4, 1.0 - 1e-4)))


def format_fitness_quantile(z: float) -> str:
    """Human-readable, label-free population percentile string for a fitness z-score."""
    pct = 100.0 * fitness_z_to_quantile(z)
    if pct >= 99.5:
        return f"p{pct:.1f} (z={z:+.1f})"
    if pct <= 0.5:
        return f"p{pct:.1f} (z={z:+.1f})"
    return f"p{pct:.0f} (z={z:+.1f})"


def _resolve_z(
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
) -> Optional[float]:
    if fitness_z is not None:
        return float(fitness_z)
    if fitness_quantile is not None:
        return quantile_to_fitness_z(fitness_quantile)
    return None


def _interp_primitive_prior(param: str, sex: str, z: float) -> Tuple[float, float]:
    """Smoothly interpolate (mean, sd) from models/priors.yaml leaves for continuous fitness_z.

    Uses piecewise-linear interpolation over the parameter's (z, mean/sd) nodes in priors.yaml,
    with gentle linear extrapolation at the endpoints so brentq inversions stay smooth and monotonic.
    """
    leaves = load_model_priors().get(param, [])
    sx = sex.strip().upper()
    pts = []
    any_z_pts = []
    for lp in leaves:
        tags = dict(kv.split("=", 1) for kv in lp.stratum_label.split(", ") if "=" in kv)
        if tags.get("sex") in (sx, "all"):
            if tags.get("z") in (None, "all"):
                any_z_pts.append((float(lp.mean), float(lp.sd_individual)))
            else:
                pts.append((float(tags["z"]), float(lp.mean), float(lp.sd_individual)))
    if not pts and any_z_pts:
        return any_z_pts[0]
    if not pts:
        raise ValueError(f"No leaf priors found for ({param}, sex={sex}) in models/priors.yaml")
    pts.sort(key=lambda t: t[0])
    zs = np.array([p[0] for p in pts], dtype=float)
    ms = np.array([p[1] for p in pts], dtype=float)
    sds = np.array([p[2] for p in pts], dtype=float)
    zf = float(z)
    if zf <= zs[0]:
        if len(zs) >= 2:
            slope = (ms[1] - ms[0]) / max(1e-9, zs[1] - zs[0])
            mu = float(ms[0] + slope * (zf - zs[0]))
        else:
            mu = float(ms[0])
        sd = float(sds[0])
    elif zf >= zs[-1]:
        if len(zs) >= 2:
            slope = (ms[-1] - ms[-2]) / max(1e-9, zs[-1] - zs[-2])
            mu = float(ms[-1] + slope * (zf - zs[-1]))
        else:
            mu = float(ms[-1])
        sd = float(sds[-1])
    else:
        mu = float(np.interp(zf, zs, ms))
        sd = float(np.interp(zf, zs, sds))
    return mu, sd


# Continuous latent biological curve parameterized by standardized fitness z-score z in [-2.5, +4.0]
# (z=-1 -> p16, z=0 -> p50, z=+1 -> p84, z=+2 -> p98, z=+3 -> p99.9).
def fitness_z_to_fick_latents(z: float) -> Tuple[float, float, float, float, float]:
    """Map continuous fitness z-score to (sv_per_ffm [mL/kg_FFM], bf_male, bf_female, mito_scale, hr_rest)."""
    zf = float(np.clip(z, -2.5, 4.0))
    sv_mu, _ = _interp_primitive_prior("sv_per_ffm_mL_kg", "all", zf)
    sv_per_ffm = float(np.clip(sv_mu, 1.25, 3.05))
    bf_m_pct, _ = _interp_primitive_prior("body_fat_pct", "M", zf)
    bf_f_pct, _ = _interp_primitive_prior("body_fat_pct", "F", zf)
    bf_m = float(np.clip(bf_m_pct / 100.0, 0.06, 0.35))
    bf_f = float(np.clip(bf_f_pct / 100.0, 0.12, 0.42))
    mito_ref, _ = _interp_primitive_prior("mitovd_pct", "all", 0.0)
    mito_val, _ = _interp_primitive_prior("mitovd_pct", "all", zf)
    mito_scale = float(np.clip(mito_val / max(1e-6, mito_ref), 0.55, 2.40))
    hr_rest = float(np.clip(64.0 - 6.0 * zf, 38.0, 88.0))
    return (sv_per_ffm, bf_m, bf_f, mito_scale, hr_rest)


def estimate_fitness_z_from_training(
    weekly_hours: float,
    training_years: float = 1.0,
) -> float:
    """Estimate continuous fitness_z from objective endurance training exposure.

    Anchors: 0 h/wk -> z=-1.0 (p16), ~2 h/wk -> z=+0.7 (p76), ~4 h/wk -> z=+1.3 (p90),
    ~8 h/wk & 3 yr -> z=+2.1 (p98), ~16+ h/wk & 6+ yr -> z=+3.0 (p99.9).
    """
    hrs = max(0.0, float(weekly_hours))
    yrs = max(0.0, float(training_years))
    if hrs <= 0.0:
        return -1.0
    vol_term = 3.25 * (np.log1p(hrs) / np.log1p(16.0))
    yr_bonus = 0.75 * (yrs / (2.0 + yrs))
    return float(np.clip(-1.0 + vol_term + yr_bonus, -1.0, 3.5))


def infer_fitness_z_from_vo2max(
    vo2max_rel: float,
    sex: str = "M",
    age_yr: float = 28.0,
) -> float:
    """Invert the continuous Fick VO2max_rel(sex, age_yr, z) expectation to recover fitness_z."""
    from scipy.optimize import brentq

    sx_l = sex.strip().lower()
    is_male = sx_l in {"m", "male"}
    age_f = float(age_yr)
    age_ex = max(0.0, age_f - 30.0)
    hr_max = float(np.clip(208.0 - 0.7 * age_f, 110.0, 225.0))
    hb = 15.0 if is_male else (13.4 if sx_l in {"f", "female"} else 14.2)
    sv_age = 1.0 - 0.0025 * age_ex

    def _expected_vo2(z: float) -> float:
        sv_b, bf_m, bf_f, mito_b, _ = fitness_z_to_fick_latents(z)
        bf_base = bf_m if is_male else (bf_f if sx_l in {"f", "female"} else 0.5 * (bf_m + bf_f))
        bf_shift = (0.0020 if z <= 0.25 else 0.0008) * age_ex
        ffm_frac = float(np.clip(1.0 - (bf_base + bf_shift), 0.45, 0.95))
        e_o2 = float(_mito_to_e_o2(mito_b))
        return sv_b * sv_age * ffm_frac * hr_max * (0.0134 * hb * 0.97) * e_o2

    target = float(vo2max_rel)
    if target <= _expected_vo2(-2.5):
        return -2.5
    if target >= _expected_vo2(4.0):
        return 4.0
    return float(brentq(lambda z: _expected_vo2(z) - target, -2.5, 4.0))

_FICK_SV_WITHIN_CV = 0.096
_FICK_BETWEEN_STUDY_TAU = 5.09


def _mito_to_e_o2(mito_scale):
    return np.clip(0.94 * mito_scale / (0.20 + mito_scale), 0.55, 0.92)


def sample_biophysical_prior(
    n: int,
    center: str = "model",
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Sample shared cellular/transport biophysical constants from published SEs.

    ``center="model"`` centers draws on the current ``main.ant`` / ``muscle.ant`` defaults;
    ``center="literature"`` centers draws on raw published means for overfitting/drift audits.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    if center not in {"model", "literature"}:
        raise ValueError("center must be 'model' or 'literature'")
    rng = np.random.default_rng(seed)
    draws: Dict[str, np.ndarray] = {}
    for name, targets, model_val, lit_mean, lit_se in _BIOPHYSICAL_SPECS:
        mu = model_val if center == "model" else lit_mean
        sd = mu * (lit_se / lit_mean)
        vals = rng.normal(mu, sd, size=n)
        if name == "O2_sat_normox":
            vals = np.clip(vals, 0.50, 0.96)
        else:
            vals = np.clip(vals, 0.25 * mu, 2.5 * mu)
        for target in targets:
            draws[target] = vals.copy()
    return draws


def _derive_hr_rest_fick(
    ffm_kg: np.ndarray,
    sv_max_ml: np.ndarray,
    hb: np.ndarray,
    hr_max: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Derive supine resting HR from Fick conservation (Q_rest / SV_rest) matching heart.ant.

    Resting VO2 (~4.0 mL/min/kg_FFM) divided by (CaO2 * resting O2 extraction) gives resting
    cardiac output; dividing by supine resting SV (~68% of SV_max) yields HR_rest, so the
    female > male offset (~5-6 bpm via lower Hb), fitness_z bradycardia (via higher sv_per_ffm),
    and realistic inter-individual SD (~9-11 bpm at z=0 narrowing to ~6.5-8 bpm at z=3) all
    emerge without hardcoded HR_rest lookup tables.
    """
    n = len(ffm_kg)
    vo2_rest = (0.0040 * ffm_kg) * np.clip(rng.normal(1.0, 0.07, size=n), 0.75, 1.30)
    e_o2_rest = np.clip(rng.normal(0.265, 0.020, size=n), 0.18, 0.36)
    cao2 = 0.0134 * hb * 0.97
    q_rest_l_min = vo2_rest / (cao2 * e_o2_rest)
    f_sv_rest = np.clip(rng.normal(0.68, 0.041, size=n), 0.50, 0.90)
    sv_rest_ml = np.maximum(20.0, sv_max_ml * f_sv_rest)
    return np.clip(1000.0 * q_rest_l_min / sv_rest_ml, 35.0, hr_max - 30.0)


def sample_fick_population_prior(
    n: int,
    sex: str = "all",
    age_yr: float = 28.0,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    body_mass_kg: Optional[float] = None,
    seed: int = 42,
) -> Dict[str, Dict[str, np.ndarray]]:
    """Generate joint anatomical/cardiac/muscle draws via the Fick convective O2 model.

    Returns ``{"parameter_samples": ..., "derived": ...}`` where ``parameter_samples``
    can be passed directly to :func:`simulate_acute_mc` with ``UseFickVO2max = 1.0``.
    """
    if n < 2:
        raise ValueError("n must be at least 2")
    z_resolved = _resolve_z(fitness_z=fitness_z, fitness_quantile=fitness_quantile)
    z_val = 0.0 if z_resolved is None else z_resolved
    sv_base, bf_m, bf_f, mito_base, hr_rest_base = fitness_z_to_fick_latents(z_val)
    sx = sex.strip().lower()
    if sx not in {"m", "male", "f", "female", "all"}:
        raise ValueError(f"Unknown sex: {sex}")

    rng = np.random.default_rng(seed)

    if sx == "all":
        is_male = rng.random(n) < 0.5
    else:
        is_male = np.full(n, sx in {"m", "male"})

    age_excess = max(0.0, float(age_yr) - 30.0)
    bf_age_shift = (0.0020 if z_val <= 0.25 else 0.0008) * age_excess
    hr_max = np.clip(rng.normal(208.0 - 0.7 * float(age_yr), 7.0, size=n), 110.0, 225.0)
    hb_m_mu, hb_m_sd = _interp_primitive_prior("hb_g_dl", "M", z_val)
    hb_f_mu, hb_f_sd = _interp_primitive_prior("hb_g_dl", "F", z_val)
    hb = np.clip(
        rng.normal(np.where(is_male, hb_m_mu, hb_f_mu), np.where(is_male, hb_m_sd, hb_f_sd), size=n),
        10.0,
        18.5,
    )
    _, bf_m_sd_pct = _interp_primitive_prior("body_fat_pct", "M", z_val)
    _, bf_f_sd_pct = _interp_primitive_prior("body_fat_pct", "F", z_val)
    bf_sd = np.where(is_male, bf_m_sd_pct / 100.0, bf_f_sd_pct / 100.0)
    ffm_frac = np.clip(1.0 - rng.normal(np.where(is_male, bf_m, bf_f) + bf_age_shift, bf_sd, size=n), 0.45, 0.95)

    if body_mass_kg is not None:
        mass = np.full(n, float(body_mass_kg), dtype=float)
    else:
        mass_m_mu, mass_m_sd = _interp_primitive_prior("body_mass_kg", "M", z_val)
        mass_f_mu, mass_f_sd = _interp_primitive_prior("body_mass_kg", "F", z_val)
        mass = np.clip(
            rng.normal(np.where(is_male, mass_m_mu, mass_f_mu), np.where(is_male, mass_m_sd, mass_f_sd), size=n),
            42.0,
            120.0,
        )
    ffm_kg = mass * ffm_frac

    age_sv_factor = 1.0 - 0.0025 * age_excess
    _, sv_sd_base = _interp_primitive_prior("sv_per_ffm_mL_kg", "all", z_val)
    sv_per_ffm = np.clip(rng.normal(sv_base * age_sv_factor, sv_sd_base * age_sv_factor, size=n), 0.7, 4.0)
    sv_max_ml = sv_per_ffm * ffm_kg
    sv_scale = sv_max_ml / 110.0
    hr_rest = _derive_hr_rest_fick(ffm_kg, sv_max_ml, hb, hr_max, rng)

    alpha_m_mu, alpha_m_sd = _interp_primitive_prior("alpha_slow_vl", "M", z_val)
    alpha_f_mu, alpha_f_sd = _interp_primitive_prior("alpha_slow_vl", "F", z_val)
    alpha_slow = np.clip(
        rng.normal(np.where(is_male, alpha_m_mu, alpha_f_mu), np.where(is_male, alpha_m_sd, alpha_f_sd), size=n),
        0.15,
        0.88,
    )
    mito_ref, _ = _interp_primitive_prior("mitovd_pct", "all", 0.0)
    _, mito_sd_pct = _interp_primitive_prior("mitovd_pct", "all", z_val)
    mito_scale = np.clip(rng.normal(mito_base, mito_sd_pct / max(1e-6, mito_ref), size=n), 0.45, 2.80)
    e_o2 = _mito_to_e_o2(mito_scale)

    sao2 = 0.97
    vo2_abs = sv_max_ml * hr_max * (0.0134 * hb * sao2) * e_o2 / 1000.0
    vo2_rel = 1000.0 * vo2_abs / mass

    # Anthropometric bone mineral density/content and tendon structural priors
    # jointly constrained by sex, age, FFM, and chronic mechanical loading (fitness_z).
    age_f = float(age_yr)
    age_post30 = max(0.0, age_f - 30.0)
    age_post50 = max(0.0, age_f - 50.0)
    bmd_mean_m = 1.29 - 0.0024 * age_post30 + 0.025 * z_val
    bmd_mean_f = 1.14 - 0.0010 * min(20.0, age_post30) - 0.0060 * age_post50 + 0.022 * z_val
    bmd_sd = np.where(is_male, 0.12, 0.09) * (1.0 + 0.004 * age_post30)
    bmd_g_cm2 = np.clip(rng.normal(np.where(is_male, bmd_mean_m, bmd_mean_f), bmd_sd, size=n), 0.65, 1.85)
    bmd_sex_ref = np.where(is_male, 1.29, 1.14)
    bmc_kg = np.clip(0.0485 * ffm_kg * (bmd_g_cm2 / bmd_sex_ref) * rng.normal(1.0, 0.06, size=n), 1.2, 5.5)
    bone_csa_scale = np.clip((bmc_kg / 3.07) ** (2.0 / 3.0), 0.55, 1.65)
    tendon_csa_mm2 = np.clip(65.4 * ((ffm_kg / 61.5) ** (2.0 / 3.0)) * rng.normal(1.0, 0.12, size=n), 35.0, 115.0)
    tendon_stiff_n_mm = np.clip(
        23.2 * (tendon_csa_mm2 / 65.4) * (1.0 + 0.06 * z_val) * rng.normal(1.0, 0.20, size=n),
        10.0,
        55.0,
    )

    params: Dict[str, np.ndarray] = {
        "UseFickVO2max": np.ones(n, dtype=float),
        "H_SV_max_mL": 110.0 * sv_scale,
        "H_HR_max": hr_max,
        "Hb_conc": hb,
        "E_O2_max": e_o2,
        "M_legs_alpha_slow": alpha_slow,
        "Bone_BMD_g_cm2": bmd_g_cm2,
        "Bone_BMC_kg": bmc_kg,
        "Bone_CSA_scale": bone_csa_scale,
        "Tendon_CSA_mm2": tendon_csa_mm2,
        "Tendon_stiffness_N_mm": tendon_stiff_n_mm,
    }
    for mod in _ALL_MUSCLE_MODULES:
        params[f"{mod}_mito_scale"] = mito_scale.copy()

    return {
        "parameter_samples": params,
        "derived": {
            "body_mass_kg": mass,
            "ffm_kg": ffm_kg,
            "ffm_frac": ffm_frac,
            "fat_mass_kg": mass - ffm_kg,
            "bone_bmc_kg": bmc_kg,
            "bone_bmd_g_cm2": bmd_g_cm2,
            "bone_csa_scale": bone_csa_scale,
            "tendon_csa_mm2": tendon_csa_mm2,
            "tendon_stiffness_N_mm": tendon_stiff_n_mm,
            "sv_per_ffm_mL_kg": sv_per_ffm,
            "sv_max_mL": sv_max_ml,
            "hr_max_bpm": hr_max,
            "hr_rest_bpm": hr_rest,
            "hb_g_dl": hb,
            "mito_scale": mito_scale,
            "alpha_slow_vl": alpha_slow,
            "vo2max_abs_L_min": vo2_abs,
            "vo2max_rel_mL_kg_min": vo2_rel,
        },
    }


def _fick_draw_to_main_init(
    *,
    sv_max_ml: float,
    hr_max_bpm: float,
    hr_rest_bpm: float,
    hb_g_dl: float,
    mito_scale: float,
    alpha_slow: float,
    ffm_kg: float,
    fat_mass_kg: float,
) -> Dict[str, float]:
    """Convert one conditioned Fick latent organ vector into a physical ``main.ant`` initial state."""
    sv_sc = float(np.clip(sv_max_ml / 110.0, 0.55, 2.25))
    mito_sc = float(np.clip(mito_scale, 0.45, 2.80))
    cap_per_fiber = 1.90 * (1.0 + 0.65 * (mito_sc - 1.0))
    init: Dict[str, float] = {
        "H_SV_max_mL": float(sv_max_ml),
        "H_HR_max": float(np.clip(hr_max_bpm, 110.0, 225.0)),
        "H_HR_rest": float(np.clip(hr_rest_bpm, 34.0, 105.0)),
        "Hb_conc": float(np.clip(hb_g_dl, 10.0, 18.5)),
        "B_PV_scale": float(np.clip(1.0 + 0.50 * (sv_sc - 1.0), 0.85, 1.38)),
        "B_RBCV_scale": float(np.clip(1.0 + 0.42 * (sv_sc - 1.0), 0.85, 1.32)),
        "FFM_kg": float(max(30.0, ffm_kg)),
        "Fat_Mass_kg": float(max(2.0, fat_mass_kg)),
    }
    for seg in ("legs", "lower_back", "upper_back", "arms"):
        init[f"M_{seg}_Slow_V_mito_um2"] = 274.5 * mito_sc
        init[f"M_{seg}_Fast_V_mito_um2"] = 112.5 * mito_sc
        init[f"M_{seg}_Cap_per_fiber"] = float(np.clip(cap_per_fiber, 0.90, 4.20))
        init[f"M_{seg}_alpha_slow"] = float(np.clip(alpha_slow, 0.15, 0.88))
    return init


def condition_fick_prior(
    n_out: int = 32,
    *,
    sex: Optional[str] = "all",
    age_yr: Optional[float] = None,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    body_mass_kg: Optional[float] = None,
    body_mass_sd: Optional[float] = None,
    vo2max_rel: Optional[float] = None,
    vo2max_rel_sd: Optional[float] = None,
    vo2max_abs: Optional[float] = None,
    vo2max_abs_sd: Optional[float] = None,
    hr_max_bpm: Optional[float] = None,
    hr_max_sd: float = 2.5,
    hr_rest_bpm: Optional[float] = None,
    hr_rest_sd: float = 2.5,
    alpha_slow_vl: Optional[float] = None,
    alpha_slow_sd: float = 0.03,
    n_pool: int = 8000,
    seed: int = 42,
) -> Dict[str, Any]:
    """Condition the primitive Fick organ prior space on known athlete/cohort observables via SIR.

    Shared central Bayesian conditioning engine for both the training planner and
    ``wob_literature`` cohort validation:
    1. Draws ``n_pool`` joint latent organ vectors from ``sample_fick_population_prior``
       (marginalizing over a broad ``fitness_z`` grid when fitness quantile is unknown).
    2. Computes Gaussian log-likelihoods against any provided composed/measured observables
       (``vo2max_rel``, ``vo2max_abs``, ``hr_max_bpm``, ``hr_rest_bpm``, ``alpha_slow_vl``,
       ``body_mass_kg``), preserving true central-vs-peripheral state ambiguity.
    3. Returns ``n_out`` systematically resampled ``main.ant`` initial-state dicts, a
       posterior-mean nominal ``main.ant`` initial state, posterior summaries, and ``ess``.
    """
    sx = "all" if sex is None else str(sex)
    age_val = 28.0 if age_yr is None else float(age_yr)
    z_target = _resolve_z(fitness_z=fitness_z, fitness_quantile=fitness_quantile)
    rng = np.random.default_rng(seed)

    # Build a diverse prior pool so conditioning has rich support even when observables pull across strata
    if z_target is None:
        z_strata = (-1.0, 0.0, 1.0, 2.0, 3.0)
    else:
        z_strata = (
            max(-1.5, z_target - 0.75),
            z_target,
            min(3.2, z_target + 0.75),
        )
    per_s = max(200, int(np.ceil(n_pool / len(z_strata))))
    pools = []
    for idx_s, zs in enumerate(z_strata):
        p = sample_fick_population_prior(
            n=per_s,
            sex=sx,
            age_yr=age_val,
            fitness_z=zs,
            body_mass_kg=body_mass_kg if (body_mass_kg is not None and body_mass_sd is None) else None,
            seed=int(seed + 97 * idx_s),
        )
        pools.append(p["derived"])

    keys = list(pools[0].keys())
    merged: Dict[str, np.ndarray] = {
        k: np.concatenate([d[k] for d in pools]) for k in keys
    }
    n_tot = len(merged["sv_max_mL"])
    log_w = np.zeros(n_tot, dtype=float)

    def _add_like(pred: np.ndarray, obs: Optional[float], sd: float) -> None:
        if obs is None:
            return
        s = max(float(sd), 1e-6)
        log_w[:] += -0.5 * ((pred - float(obs)) / s) ** 2

    if vo2max_rel is not None:
        v_sd = float(vo2max_rel_sd) if vo2max_rel_sd is not None else max(1.5, 0.035 * float(vo2max_rel))
        _add_like(merged["vo2max_rel_mL_kg_min"], vo2max_rel, v_sd)
    if vo2max_abs is not None:
        va_sd = float(vo2max_abs_sd) if vo2max_abs_sd is not None else max(0.10, 0.035 * float(vo2max_abs))
        _add_like(merged["vo2max_abs_L_min"], vo2max_abs, va_sd)
    if hr_max_bpm is not None:
        _add_like(merged["hr_max_bpm"], hr_max_bpm, hr_max_sd)
    if hr_rest_bpm is not None:
        _add_like(merged["hr_rest_bpm"], hr_rest_bpm, hr_rest_sd)
    if alpha_slow_vl is not None:
        _add_like(merged["alpha_slow_vl"], alpha_slow_vl, alpha_slow_sd)
    if body_mass_kg is not None and body_mass_sd is not None:
        _add_like(merged["body_mass_kg"], body_mass_kg, body_mass_sd)

    log_w -= float(np.max(log_w))
    w = np.exp(log_w)
    w_sum = float(np.sum(w))
    if w_sum <= 0.0 or not np.isfinite(w_sum):
        w = np.full(n_tot, 1.0 / n_tot, dtype=float)
    else:
        w /= w_sum
    ess = float(1.0 / max(float(np.sum(w * w)), 1e-12))

    # Systematic resampling for low-variance posterior draws
    cdf = np.cumsum(w)
    cdf[-1] = 1.0
    u0 = float(rng.random()) / max(1, int(n_out))
    u = u0 + np.arange(max(1, int(n_out)), dtype=float) / max(1, int(n_out))
    sel = np.searchsorted(cdf, u)
    sel = np.clip(sel, 0, n_tot - 1)

    posterior_draws: List[Dict[str, float]] = []
    for i in sel:
        posterior_draws.append(
            _fick_draw_to_main_init(
                sv_max_ml=float(merged["sv_max_mL"][i]),
                hr_max_bpm=float(hr_max_bpm) if hr_max_bpm is not None else float(merged["hr_max_bpm"][i]),
                hr_rest_bpm=float(hr_rest_bpm) if hr_rest_bpm is not None else float(merged["hr_rest_bpm"][i]),
                hb_g_dl=float(merged["hb_g_dl"][i]),
                mito_scale=float(merged["mito_scale"][i]),
                alpha_slow=float(alpha_slow_vl) if alpha_slow_vl is not None else float(merged["alpha_slow_vl"][i]),
                ffm_kg=float(merged["ffm_kg"][i]),
                fat_mass_kg=float(merged["fat_mass_kg"][i]),
            )
        )

    summary_keys = (
        "sv_max_mL",
        "hr_max_bpm",
        "hr_rest_bpm",
        "hb_g_dl",
        "mito_scale",
        "alpha_slow_vl",
        "ffm_kg",
        "fat_mass_kg",
        "body_mass_kg",
        "vo2max_rel_mL_kg_min",
        "vo2max_abs_L_min",
    )
    posterior_summary: Dict[str, Dict[str, float]] = {}
    for k in summary_keys:
        arr = merged[k]
        mu = float(np.sum(w * arr))
        var = float(np.sum(w * (arr - mu) ** 2))
        sd = float(np.sqrt(max(var, 0.0)))
        q_lo = float(np.quantile(arr[sel], 0.025))
        q_hi = float(np.quantile(arr[sel], 0.975))
        posterior_summary[k] = {
            "mean": mu,
            "sd": sd,
            "ci95_lo": q_lo,
            "ci95_hi": q_hi,
        }

    nominal_init = _fick_draw_to_main_init(
        sv_max_ml=posterior_summary["sv_max_mL"]["mean"],
        hr_max_bpm=float(hr_max_bpm) if hr_max_bpm is not None else posterior_summary["hr_max_bpm"]["mean"],
        hr_rest_bpm=float(hr_rest_bpm) if hr_rest_bpm is not None else posterior_summary["hr_rest_bpm"]["mean"],
        hb_g_dl=posterior_summary["hb_g_dl"]["mean"],
        mito_scale=posterior_summary["mito_scale"]["mean"],
        alpha_slow=float(alpha_slow_vl) if alpha_slow_vl is not None else posterior_summary["alpha_slow_vl"]["mean"],
        ffm_kg=posterior_summary["ffm_kg"]["mean"],
        fat_mass_kg=posterior_summary["fat_mass_kg"]["mean"],
    )

    return {
        "nominal_init": nominal_init,
        "posterior_draws": posterior_draws,
        "posterior_summary": posterior_summary,
        "ess": ess,
        "n_pool": n_tot,
    }


DERIVED_BIOLOGICAL_PRIORS = (
    "VO2max_rel",
    "VO2max_abs",
    "lean_mass_kg",
    "lbm_legs_kg",
    "HR_max",
    "HR_rest",
    "HR_50W",
    "sv_max_mL",
    "state3_resp",
    "MaxPower_rowing",
    "lp_1rm_kg",
    "leg_press_1rm_rel",
)

_DERIVED_UNITS = {
    "VO2max_rel": "mL/kg/min",
    "VO2max_abs": "L/min",
    "lean_mass_kg": "kg",
    "lbm_legs_kg": "kg",
    "HR_max": "bpm",
    "HR_rest": "bpm",
    "HR_50W": "bpm",
    "sv_max_mL": "mL/beat",
    "state3_resp": "pmol/s/mg",
    "MaxPower_rowing": "W",
    "lp_1rm_kg": "kg",
    "leg_press_1rm_rel": "lb/kg_ffm",
}


def resolve_derived_prior(
    param: str,
    sex: Optional[str] = "all",
    age_yr: Optional[float] = None,
    age_range: Optional[Tuple[float, float]] = None,
    body_mass_kg: Optional[float] = None,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    n_mc: int = 4000,
    seed: int = 42,
) -> PooledPrior:
    """Resolve a derived functional observable prior from the shared latent biological draw."""
    if param not in _DERIVED_UNITS:
        raise ValueError(f"Unsupported derived biological prior: {param}")
    sx = "all" if sex in (None, "all") else sex
    rng = np.random.default_rng(seed)

    if age_yr is not None:
        ages = np.full(n_mc, float(age_yr), dtype=float)
        age_tag = f"age={float(age_yr):.0f}"
    elif age_range is not None:
        lo_a, hi_a = float(age_range[0]), float(age_range[1])
        ages = rng.uniform(lo_a, hi_a, size=n_mc)
        age_tag = f"age={lo_a:.0f}-{hi_a:.0f}"
    else:
        ages = rng.uniform(20.0, 40.0, size=n_mc)
        age_tag = "age=all"

    z_resolved = _resolve_z(fitness_z=fitness_z, fitness_quantile=fitness_quantile)
    if z_resolved is not None:
        z_levels = (z_resolved,)
        q_tag = format_fitness_quantile(z_resolved)
    else:
        z_levels = (-1.0, 0.0, 1.0, 2.0, 3.0)
        q_tag = "all"

    per_c = max(2, n_mc // len(z_levels))
    chunks = []
    for idx, z_val in enumerate(z_levels):
        sv_base, bf_m, bf_f, mito_base, hr_rest_base = fitness_z_to_fick_latents(z_val)
        c_rng = np.random.default_rng(seed + 101 * idx)
        sub_ages = ages[idx * per_c : (idx + 1) * per_c]
        if len(sub_ages) < per_c:
            sub_ages = rng.choice(ages, size=per_c)
        sx_l = sx.strip().lower()
        if sx_l == "all":
            is_male = c_rng.random(per_c) < 0.5
        else:
            is_male = np.full(per_c, sx_l in {"m", "male"})

        age_excess = np.maximum(0.0, sub_ages - 30.0)
        bf_age_shift = (0.0020 if z_val <= 0.25 else 0.0008) * age_excess
        hr_max = np.clip(c_rng.normal(208.0 - 0.7 * sub_ages, 7.0), 110.0, 225.0)
        hb_m_mu, hb_m_sd = _interp_primitive_prior("hb_g_dl", "M", z_val)
        hb_f_mu, hb_f_sd = _interp_primitive_prior("hb_g_dl", "F", z_val)
        hb = np.clip(
            c_rng.normal(np.where(is_male, hb_m_mu, hb_f_mu), np.where(is_male, hb_m_sd, hb_f_sd)),
            10.0,
            18.5,
        )
        _, bf_m_sd_pct = _interp_primitive_prior("body_fat_pct", "M", z_val)
        _, bf_f_sd_pct = _interp_primitive_prior("body_fat_pct", "F", z_val)
        bf_sd = np.where(is_male, bf_m_sd_pct / 100.0, bf_f_sd_pct / 100.0)
        ffm_frac = np.clip(1.0 - c_rng.normal(np.where(is_male, bf_m, bf_f) + bf_age_shift, bf_sd), 0.45, 0.95)
        if body_mass_kg is not None:
            mass = np.full(per_c, float(body_mass_kg), dtype=float)
        else:
            mass_m_mu, mass_m_sd = _interp_primitive_prior("body_mass_kg", "M", z_val)
            mass_f_mu, mass_f_sd = _interp_primitive_prior("body_mass_kg", "F", z_val)
            mass = np.clip(
                c_rng.normal(np.where(is_male, mass_m_mu, mass_f_mu), np.where(is_male, mass_m_sd, mass_f_sd), size=per_c),
                42.0,
                120.0,
            )
        ffm_kg = mass * ffm_frac
        _, sv_sd_base = _interp_primitive_prior("sv_per_ffm_mL_kg", "all", z_val)
        age_sv_f = 1.0 - 0.0025 * age_excess
        sv_per_ffm = np.clip(
            c_rng.normal(sv_base * age_sv_f, sv_sd_base * age_sv_f, size=per_c),
            0.7,
            4.0,
        )
        sv_max_ml = sv_per_ffm * ffm_kg
        hr_rest = _derive_hr_rest_fick(ffm_kg, sv_max_ml, hb, hr_max, c_rng)
        alpha_m_mu, alpha_m_sd = _interp_primitive_prior("alpha_slow_vl", "M", z_val)
        alpha_f_mu, alpha_f_sd = _interp_primitive_prior("alpha_slow_vl", "F", z_val)
        alpha_slow = np.clip(
            c_rng.normal(
                np.where(is_male, alpha_m_mu, alpha_f_mu),
                np.where(is_male, alpha_m_sd, alpha_f_sd),
                size=per_c,
            ),
            0.15,
            0.88,
        )
        mito_ref, _ = _interp_primitive_prior("mitovd_pct", "all", 0.0)
        _, mito_sd_pct = _interp_primitive_prior("mitovd_pct", "all", z_val)
        mito = np.clip(c_rng.normal(mito_base, mito_sd_pct / max(1e-6, mito_ref), size=per_c), 0.45, 2.80)
        e_o2 = _mito_to_e_o2(mito)
        vo2_abs = sv_max_ml * hr_max * (0.0134 * hb * 0.97) * e_o2 / 1000.0

        if param == "VO2max_rel":
            vals_c = 1000.0 * vo2_abs / mass
        elif param == "VO2max_abs":
            vals_c = vo2_abs
        elif param == "body_mass_kg":
            vals_c = mass
        elif param == "body_fat_pct":
            vals_c = 100.0 * (1.0 - ffm_frac)
        elif param == "lean_mass_kg":
            vals_c = ffm_kg
        elif param == "lbm_legs_kg":
            vals_c = ffm_kg * np.clip(c_rng.normal(0.352, 0.022, size=per_c), 0.28, 0.42)
        elif param == "HR_max":
            vals_c = hr_max
        elif param == "HR_rest":
            vals_c = hr_rest
        elif param == "sv_max_mL":
            vals_c = sv_max_ml
        elif param == "HR_50W":
            vo2_rest = 0.0035 * mass
            vo2_50w = vo2_rest + 0.18 + 0.0105 * 50.0
            f_vo2r = np.clip((vo2_50w - vo2_rest) / np.maximum(0.4, vo2_abs - vo2_rest), 0.0, 1.0)
            f_hrr = np.clip(f_vo2r / 0.88, 0.0, 1.0)
            vals_c = hr_rest + (hr_max - hr_rest) * f_hrr
        elif param == "state3_resp":
            q_mito = np.clip(c_rng.normal(1.0, 0.16, size=per_c), 0.5, 1.6)
            vals_c = 605.0 * mito * q_mito
        elif param == "MaxPower_rowing":
            spec_pwr = np.clip(c_rng.normal(6.35, 0.45, size=per_c), 4.0, 9.0)
            vals_c = ffm_kg * spec_pwr * (1.0 + 0.25 * (0.50 - alpha_slow))
        elif param == "lp_1rm_kg":
            lbm_legs = ffm_kg * np.clip(c_rng.normal(0.352, 0.022, size=per_c), 0.28, 0.42)
            spec_force = np.clip(c_rng.normal(8.7, 1.8, size=per_c), 4.0, 16.0)
            vals_c = lbm_legs * spec_force
        else:  # leg_press_1rm_rel (45-deg sled, lb / kg FFM)
            lbm_legs = ffm_kg * np.clip(c_rng.normal(0.352, 0.022, size=per_c), 0.28, 0.42)
            spec_force = np.clip(c_rng.normal(8.7, 1.8, size=per_c), 4.0, 16.0)
            vals_c = (lbm_legs * spec_force * 1.95 * 2.20462) / ffm_kg
        chunks.append(vals_c)

    vals = np.concatenate(chunks)
    mean = float(np.mean(vals))
    sd_total = float(np.std(vals))
    lo = max(0.0, mean - 1.959964 * sd_total)
    hi = mean + 1.959964 * sd_total
    n_comp = (2 if sx == "all" else 1) * len(z_levels)
    return PooledPrior(
        param=param,
        unit=_DERIVED_UNITS[param],
        stratum_label=f"bio(sex={sx}, {age_tag}, {q_tag})",
        mean=mean,
        sd_individual=sd_total,
        tau2=0.0,
        n_studies=n_comp,
        n_total=n_comp,
        interval_95=(lo, hi),
    )


def resolve_fick_vo2max_prior(
    sex: Optional[str] = "all",
    age_yr: Optional[float] = None,
    age_range: Optional[Tuple[float, float]] = None,
    body_mass_kg: Optional[float] = None,
    fitness_z: Optional[float] = None,
    fitness_quantile: Optional[float] = None,
    n_mc: int = 4000,
    seed: int = 42,
) -> PooledPrior:
    """Return a mechanistic Fick pushforward ``PooledPrior`` for ``VO2max_rel``."""
    return resolve_derived_prior(
        "VO2max_rel",
        sex=sex,
        age_yr=age_yr,
        age_range=age_range,
        body_mass_kg=body_mass_kg,
        fitness_z=fitness_z,
        fitness_quantile=fitness_quantile,
        n_mc=n_mc,
        seed=seed,
    )


@dataclass(frozen=True)
class AcuteStep:
    power_w: float
    duration_min: float


@dataclass(frozen=True)
class AcuteObservation:
    step: int
    output: str
    value: float
    sd: float


def _weighted_interval(values: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order]) - 0.5 * weights[order]
    quantiles = np.interp([0.025, 0.16, 0.5, 0.84, 0.975], cumulative, ordered)
    return dict(zip(("ci95_lo", "ci68_lo", "median", "ci68_hi", "ci95_hi"), map(float, quantiles)))


def simulate_acute_mc(
    steps: Sequence[AcuteStep],
    parameter_samples: Mapping[str, Sequence[float]],
    observations: Sequence[AcuteObservation] = (),
    measurement_sd: Optional[Mapping[str, float]] = None,
    seed: int = 42,
) -> Dict:
    """Simulate joint model-parameter draws and optionally condition on step observations.

    Draws must already represent the caller's joint prior, including correlations.
    Unspecified parameters and initial states remain at their model defaults; include
    a rest step if a resting equilibration is needed. Parameter names are writable
    ``main.ant`` symbols. Observation errors are independent Gaussian SDs in the units
    of the selected output; they must include any appropriate model discrepancy.
    ``measurement_sd`` optionally
    adds independent Gaussian noise to *future* observations, separately from the
    latent model output. Each step begins at the preceding step's terminal state.

    Returns the simulated samples, prior and posterior weighted intervals, posterior
    weights and effective sample size. No empirical coverage is implied.
    """
    if not steps:
        raise ValueError("At least one step is required")
    for step in steps:
        if not np.isfinite(step.power_w) or step.power_w < 0:
            raise ValueError("Step power must be finite and nonnegative")
        if not np.isfinite(step.duration_min) or step.duration_min <= 0:
            raise ValueError("Step duration must be finite and positive")
    if not parameter_samples:
        raise ValueError("Provide joint parameter samples")
    samples = {key: np.asarray(value, dtype=float) for key, value in parameter_samples.items()}
    if any(arr.ndim != 1 or not np.all(np.isfinite(arr)) for arr in samples.values()):
        raise ValueError("Parameter samples must be finite one-dimensional arrays")
    sizes = {len(arr) for arr in samples.values()}
    if len(sizes) != 1 or next(iter(sizes)) < 2:
        raise ValueError("Parameter samples must have the same length of at least two")
    n = next(iter(sizes))
    reserved = {
        "GlobalPower", "UseSegmentPowers", "P_legs", "P_lower_back",
        "P_upper_back", "P_arms", "athlete_mito_scale",
    }
    if reserved.intersection(samples) or any("UseDirectDrive" in key for key in samples):
        raise ValueError("Step power and segment power controls cannot be sampled")
    for key, arr in samples.items():
        if key.endswith("_alpha_slow") and np.any((arr < 0) | (arr > 1)):
            raise ValueError(f"{key} must be a fraction in [0, 1]")
        if (key.endswith("_mito_scale") or key in {"VO2_max_cap", "H_SV_max_mL", "H_HR_rest", "H_HR_max"}) and np.any(arr <= 0):
            raise ValueError(f"{key} must be positive")
    for obs in observations:
        if not isinstance(obs.step, int) or not 0 <= obs.step < len(steps):
            raise ValueError("Observation step index is out of range")
        if obs.output not in ACUTE_OUTPUTS:
            raise ValueError(f"Unknown observation output: {obs.output}")
        if not np.isfinite(obs.value) or not np.isfinite(obs.sd) or obs.sd <= 0:
            raise ValueError("Observation values must be finite and SDs must be positive")
    noise = dict(measurement_sd or {})
    for key, sd in noise.items():
        if key not in ACUTE_OUTPUTS or not np.isfinite(sd) or sd < 0:
            raise ValueError(f"Invalid measurement SD for {key}")

    model = load_global_model()
    rest_hr = samples.get("H_HR_rest", np.full(n, float(model["H_HR_rest"])))
    max_hr = samples.get("H_HR_max", np.full(n, float(model["H_HR_max"])))
    if np.any(max_hr <= rest_hr):
        raise ValueError("Maximum heart rate must exceed resting heart rate")
    model.timeCourseSelections = ["time", *ACUTE_OUTPUTS]
    predicted = np.empty((n, len(steps), len(ACUTE_OUTPUTS)))
    for i in range(n):
        model.resetToOrigin()
        for key, arr in samples.items():
            if key == "H_HR_rest":
                continue
            model[key] = float(arr[i])
        time = 0.0
        for j, step in enumerate(steps):
            model["GlobalPower"] = float(step.power_w)
            end = time + float(step.duration_min)
            result = np.asarray(model.simulate(time, end, 2), dtype=float)
            predicted[i, j, :] = result[-1, 1:]
            time = end
    if not np.all(np.isfinite(predicted)):
        raise ValueError("Acute simulation produced non-finite output")

    log_weights = np.zeros(n)
    for obs in observations:
        column = ACUTE_OUTPUTS.index(obs.output)
        residual = (predicted[:, obs.step, column] - obs.value) / obs.sd
        log_weights -= 0.5 * residual * residual
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("Observation likelihood is non-finite")
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= np.sum(weights)
    ess = float(1.0 / np.sum(weights * weights))
    if observations and ess < max(2.0, 0.1 * n):
        warnings.warn(
            f"Low effective sample size ({ess:.1f}/{n}); posterior intervals may be unreliable",
            RuntimeWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(seed)
    future = predicted.copy()
    for key, sd in noise.items():
        column = ACUTE_OUTPUTS.index(key)
        future[:, :, column] += rng.normal(0.0, sd, size=(n, len(steps)))
    prior_weights = np.full(n, 1.0 / n)
    prior = []
    posterior = []
    for j in range(len(steps)):
        prior.append({key: _weighted_interval(future[:, j, k], prior_weights) for k, key in enumerate(ACUTE_OUTPUTS)})
        posterior.append({key: _weighted_interval(future[:, j, k], weights) for k, key in enumerate(ACUTE_OUTPUTS)})
    return {
        "outputs": ACUTE_OUTPUTS,
        "samples": predicted,
        "predictive_samples": future,
        "prior": prior,
        "posterior": posterior,
        "prior_parameters": {key: _weighted_interval(arr, prior_weights) for key, arr in samples.items()},
        "posterior_parameters": {key: _weighted_interval(arr, weights) for key, arr in samples.items()},
        "weights": weights,
        "effective_sample_size": ess,
    }
