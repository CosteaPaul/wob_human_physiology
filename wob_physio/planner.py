"""Per-Session (Daily) VO2max & Mitochondrial Training Plan Optimizer.

Uses ``models/adaptation.ant`` (daily ODE) and ``utils/priors.py`` (stratified
literature priors) to compute personalized day-by-day endurance training plans
from a discrete coach-grade session menu (``REST``, ``Z2_BASE``, ``Z3_TEMPO``,
``Z4_THRESHOLD``, ``Z5_VO2MAX``) — with NO hardcoded polarized bias: the ODE
itself chooses the optimal mix of sessions under physiological guardrails
(Pontzer energy ceiling, above-LT1 sympathetic/glycogen debt, severe-domain ROS
/ ``Q_mito``, and ``Overtraining_load``).

Also supports closed-loop daily feedback / receding-horizon replanning
(e.g. poor sleep score, dead legs, or missed session).
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple
import numpy as np
import pandas as pd

from wob_physio.model import SEGMENTS, load_global_model, MUSCLE_POOLS
from wob_physio.priors import condition_fick_prior, resolve_prior
from wob_physio.training import (
    TrainingPhase,
    TrainingProgram,
    resolve_initial_state,
    sample_adaptation_parameter_overrides,
    simulate_programs_batch,
    simulate_training_program,
)

# Reference untrained VO2max (mL/kg/min) corresponding to VO2_max_scale = 1.0
REF_VO2MAX_REL = 43.2

_CACHED_ADAPTATION_MODEL = None


def _get_adaptation_model(r_adapt=None):
    global _CACHED_ADAPTATION_MODEL
    if r_adapt is not None:
        return r_adapt
    if _CACHED_ADAPTATION_MODEL is None:
        _CACHED_ADAPTATION_MODEL = load_global_model()
    return _CACHED_ADAPTATION_MODEL


def _planner_tracked_keys(primary_seg: str) -> Tuple[str, ...]:
    return (
        "VO2_max_scale",
        "Modality_Vv_mito",
        "Maintained_Power_scale",
        "HR_rest",
        f"{primary_seg}_Q_mito",
        "Overtraining_load",
        "H_adrenergic_fatigue",
        "L_IGF1_rel",
        "L_T3_rel",
        "L_Liver_Glycogen_g",
        "B_legs_Bone_formation_rel",
        "Max_Bone_Damage",
        "Additive_Scope",
        "SusMS_chronic",
        "SusMS_ceiling",
        "Systemic_Adaptation_Eff",
    )


DAY_NAMES = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")

PLANNER_MODALITIES: Dict[str, Dict[str, Any]] = {
    "cycling": {
        "label": "Cycling (Erg / Road)",
        "modality": "cycling",
        "custom_shares": None,
        "primary_segment": "legs",
    },
    "rowing": {
        "label": "Rowing (Erg / On-Water)",
        "modality": "rowing",
        "custom_shares": None,
        "primary_segment": "legs",
    },
    "running": {
        "label": "Running (Road / Treadmill)",
        "modality": "cycling",
        "custom_shares": {"legs": 0.85, "lower_back": 0.10, "upper_back": 0.03, "arms": 0.02},
        "primary_segment": "legs",
    },
    "arm_crank": {
        "label": "Upper-Body / Arm Ergometer",
        "modality": "arm_crank",
        "custom_shares": None,
        "primary_segment": "arms",
    },
}

OBJECTIVE_PROFILES: Dict[str, Dict[str, Any]] = {
    "balanced": {
        "label": "Balanced VO2max + Mitochondria",
        "w_vo2": 0.45,
        "w_mito": 0.30,
        "w_power": 0.25,
        "description": "Balances central VO2max growth, local mitochondrial density, and sustainable power.",
    },
    "vo2max": {
        "label": "Maximize VO2max",
        "w_vo2": 0.70,
        "w_mito": 0.15,
        "w_power": 0.15,
        "description": "Prioritizes central O2 delivery (VO2max & stroke volume) while protecting mitochondrial quality.",
    },
    "mitochondria": {
        "label": "Maximize Mitochondrial Density",
        "w_vo2": 0.15,
        "w_mito": 0.70,
        "w_power": 0.15,
        "description": "Prioritizes Type I + Type II mitochondrial biogenesis (Vv_mito) and capillarity.",
    },
    "power": {
        "label": "Maximize Sustainable Power (Race / TT)",
        "w_vo2": 0.20,
        "w_mito": 0.20,
        "w_power": 0.60,
        "description": "Maximizes peak 30-min / 20-km sustainable power (VO2max + Mito + Capillarity + Q_mito freshness).",
    },
}

# Discrete, coach-grade session menu (prevents weird continuous ODE artifacts)
SESSION_MENU: Dict[str, Dict[str, Any]] = {
    "REST": {
        "label": "Rest / Recovery",
        "short": "REST",
        "intensity": 0.0,
        "dur_cap_min": 0.0,
        "dur_frac": 0.0,
        "rpe": "RPE 1–2 / 10",
        "workout": "Full rest or gentle mobility walk",
    },
    "Z2_BASE": {
        "label": "Z2 · Aerobic Base",
        "short": "Z2 Base",
        "intensity": 0.70,
        "dur_cap_min": 240.0,
        "dur_frac": 1.0,
        "rpe": "RPE 4–5 / 10",
        "workout": "Conversational steady aerobic endurance (<2 mM lactate)",
    },
    "Z3_TEMPO": {
        "label": "Z3 · Tempo / Sweet Spot",
        "short": "Z3 Tempo",
        "intensity": 0.77,
        "dur_cap_min": 90.0,
        "dur_frac": 0.85,
        "rpe": "RPE 6–7 / 10",
        "workout": "Sustained tempo or 2–3×15 min cruise intervals",
    },
    "Z4_THRESHOLD": {
        "label": "Z4 · Lactate Threshold",
        "short": "Z4 Threshold",
        "intensity": 0.81,
        "dur_cap_min": 75.0,
        "dur_frac": 0.80,
        "rpe": "RPE 7–8 / 10",
        "workout": "Threshold intervals (e.g. 3–4×10 min @ 3–4 mM lactate)",
    },
    "Z5_VO2MAX": {
        "label": "Z5 · VO2max Intervals",
        "short": "Z5 VO2max",
        "intensity": 0.91,
        "dur_cap_min": 32.0,  # Effective high-intensity work (e.g. 4-5x4 min + WU/CD = ~50-60m total)
        "dur_frac": 0.65,
        "rpe": "RPE 8.5–9 / 10",
        "workout": "4–5×4 min @ 90–95% HRmax (3 min easy) + 15m WU / 10m CD",
    },
}


@dataclass
class AthleteProfileInput:
    """Generic (twin-free) athlete inputs; any field left ``None`` uses stratified model priors."""

    sex: Optional[str] = None
    age_yr: Optional[float] = None
    fitness_z: Optional[float] = None
    fitness_quantile: Optional[float] = None
    vo2max_rel: Optional[float] = None
    hr_rest_bpm: Optional[float] = None
    hr_max_bpm: Optional[float] = None
    alpha_slow_vl: Optional[float] = None


@dataclass
class PlanConstraints:
    """Athlete's real-world training goal and schedule constraints."""

    modality_key: str = "cycling"
    objective_key: str = "balanced"
    total_weeks: int = 8
    max_sessions_per_week: int = 5
    max_session_min: int = 60
    include_taper: bool = True
    guardrail_strictness: str = "standard"  # "conservative" | "standard" | "aggressive"


@dataclass
class ResolvedAthletePriors:
    """Resolved parameter priors (measured vs. model stratum) for a generic athlete."""

    priors: Dict[str, Dict[str, Any]]
    fitness_z_effective: float
    quantile_label: str
    measured_count: int
    total_count: int
    table_rows: List[Dict[str, Any]]
    conditioned_fick: Optional[Dict[str, Any]] = None
    athlete_input: Optional[AthleteProfileInput] = None


@dataclass
class ComputedPlan:
    """Full output of ``compute_vo2max_plan``."""

    program: TrainingProgram
    nominal: Dict[str, Any]
    objective_score: float
    primary_segment: str
    weekly_templates: Dict[str, List[Tuple[str, float]]]  # phase -> 7x (session_key, dur_min)
    calendar_rows: List[Dict[str, Any]]
    phase_prescriptions: List[Dict[str, Any]]
    benchmarks: List[Dict[str, Any]]
    zone_distribution: Dict[str, float]
    warnings: List[str]
    priors: ResolvedAthletePriors
    constraints: PlanConstraints
    candidates: List[Dict[str, Any]] = field(default_factory=list)


def resolve_generic_athlete_priors(
    athlete_in: AthleteProfileInput,
    observations: Optional[List[Any]] = None,
) -> ResolvedAthletePriors:
    """Resolve measured vs. model group-prior distributions for a generic athlete."""
    specs = [
        ("VO2max_rel", "mL/kg/min", athlete_in.vo2max_rel),
        ("HR_rest", "bpm", athlete_in.hr_rest_bpm),
        ("HR_max", "bpm", athlete_in.hr_max_bpm),
        ("alpha_slow_vl", "fraction", athlete_in.alpha_slow_vl),
    ]

    priors: Dict[str, Dict[str, Any]] = {}
    rows: List[Dict[str, Any]] = []
    measured_count = 0

    for param, unit, measured_val in specs:
        if measured_val is not None:
            measured_count += 1
            fval = float(measured_val)
            priors[param] = {
                "mean": fval,
                "sd": 0.0,
                "interval_95": [fval, fval],
                "source": "Measured",
                "stratum": "Individual",
                "unit": unit,
            }
            rows.append({
                "Parameter": param,
                "Source": "Measured (SD = 0)",
                "Group": "Individual",
                "Mean": round(fval, 2),
                "Individual SD": 0.0,
                "95% Group Interval": f"[{fval:.2f}, {fval:.2f}]",
            })
        elif param == "HR_max" and athlete_in.age_yr is not None:
            tanaka_mean = 208.0 - 0.7 * float(athlete_in.age_yr)
            tanaka_sd = 10.0
            lo95 = tanaka_mean - 1.96 * tanaka_sd
            hi95 = tanaka_mean + 1.96 * tanaka_sd
            priors[param] = {
                "mean": tanaka_mean,
                "sd": tanaka_sd,
                "interval_95": [lo95, hi95],
                "source": "Age-Predicted (Tanaka)",
                "stratum": f"age={int(round(athlete_in.age_yr))} yr",
                "unit": unit,
            }
            rows.append({
                "Parameter": param,
                "Source": "Age-Predicted (Tanaka)",
                "Group": f"age={int(round(athlete_in.age_yr))} yr",
                "Mean": round(tanaka_mean, 1),
                "Individual SD": tanaka_sd,
                "95% Group Interval": f"[{lo95:.1f}, {hi95:.1f}]",
            })
        else:
            pr = resolve_prior(
                param,
                sex=athlete_in.sex,
                age_yr=athlete_in.age_yr,
                fitness_z=athlete_in.fitness_z,
                fitness_quantile=athlete_in.fitness_quantile,
                observations=observations,
            )
            if pr is not None:
                priors[param] = {
                    "mean": float(pr.mean),
                    "sd": float(pr.sd_individual),
                    "interval_95": [pr.ci95_lo, pr.ci95_hi],
                    "source": "Model Group Prior",
                    "stratum": pr.stratum_label,
                    "unit": unit,
                }
                fmt = ".3f" if unit == "fraction" else ".1f"
                rows.append({
                    "Parameter": param,
                    "Source": "Model Group Prior",
                    "Group": pr.stratum_label,
                    "Mean": round(float(pr.mean), 3 if unit == "fraction" else 2),
                    "Individual SD": round(float(pr.sd_individual), 3 if unit == "fraction" else 2),
                    "95% Group Interval": f"[{pr.ci95_lo:{fmt}}, {pr.ci95_hi:{fmt}}]",
                })
            else:
                fallback = {
                    "VO2max_rel": (43.2, 10.0),
                    "HR_rest": (62.0, 9.0),
                    "HR_max": (186.0, 12.0),
                    "alpha_slow_vl": (0.50, 0.14),
                }[param]
                lo95 = fallback[0] - 1.96 * fallback[1]
                hi95 = fallback[0] + 1.96 * fallback[1]
                priors[param] = {
                    "mean": fallback[0],
                    "sd": fallback[1],
                    "interval_95": [lo95, hi95],
                    "source": "Fallback Prior",
                    "stratum": "population",
                    "unit": unit,
                }
                rows.append({
                    "Parameter": param,
                    "Source": "Fallback Prior",
                    "Group": "population",
                    "Mean": fallback[0],
                    "Individual SD": fallback[1],
                    "95% Group Interval": f"[{lo95:.2f}, {hi95:.2f}]",
                })

    from wob_physio.acute import format_fitness_quantile, infer_fitness_z_from_vo2max, quantile_to_fitness_z

    z_eff = athlete_in.fitness_z
    if z_eff is None and athlete_in.fitness_quantile is not None:
        z_eff = quantile_to_fitness_z(athlete_in.fitness_quantile)
    if z_eff is None:
        if athlete_in.vo2max_rel is not None:
            z_eff = infer_fitness_z_from_vo2max(
                priors["VO2max_rel"]["mean"],
                sex=athlete_in.sex or "all",
                age_yr=athlete_in.age_yr if athlete_in.age_yr is not None else 28.0,
            )
        else:
            z_eff = 1.0
    z_eff = float(z_eff)
    q_lbl = format_fitness_quantile(z_eff)

    # Condition unbiopsied alpha_slow_vl on continuous fitness_z (Costill 1976; Tesch & Karlsson 1985)
    if athlete_in.alpha_slow_vl is None and z_eff >= 0.5:
        _zc = min(3.0, z_eff)
        _a_m = round(0.47 + 0.03 * _zc, 3)
        _a_sd = round(max(0.04, 0.065 - 0.008 * _zc), 3)
        _a_st = q_lbl
        _a_lo = _a_m - 1.96 * _a_sd
        _a_hi = _a_m + 1.96 * _a_sd
        priors["alpha_slow_vl"] = {
            "mean": _a_m,
            "sd": _a_sd,
            "interval_95": [_a_lo, _a_hi],
            "source": "Quantile-Conditioned Prior",
            "stratum": _a_st,
            "unit": "fraction",
        }
        for r_item in rows:
            if r_item["Parameter"] == "alpha_slow_vl":
                r_item["Source"] = "Quantile-Conditioned Prior"
                r_item["Group"] = _a_st
                r_item["Mean"] = _a_m
                r_item["Individual SD"] = _a_sd
                r_item["95% Group Interval"] = f"[{_a_lo:.3f}, {_a_hi:.3f}]"

    # Condition the primitive Fick organ prior space (SV_max, HR_max, Hb, V_mito, Cap, alpha_slow)
    # on all known/measured observables via forward-model SIR (shared central engine in wob_physio.acute).
    cond_fick = condition_fick_prior(
        n_out=64,
        sex=athlete_in.sex,
        age_yr=athlete_in.age_yr,
        fitness_z=athlete_in.fitness_z,
        fitness_quantile=athlete_in.fitness_quantile,
        vo2max_rel=athlete_in.vo2max_rel,
        hr_max_bpm=athlete_in.hr_max_bpm,
        hr_rest_bpm=athlete_in.hr_rest_bpm,
        alpha_slow_vl=athlete_in.alpha_slow_vl,
        seed=42,
    )
    ps = cond_fick["posterior_summary"]
    ess_val = float(cond_fick["ess"])
    for key_ps, lbl_ps, dec in (
        ("sv_max_mL", "SV_max (mL/beat)", 1),
        ("mito_scale", "Mito Volume Scale (× ref)", 2),
        ("hb_g_dl", "Hemoglobin (g/dL)", 2),
    ):
        if key_ps in ps:
            s_ps = ps[key_ps]
            rows.append({
                "Parameter": lbl_ps,
                "Source": f"Fick SIR Posterior (ESS={ess_val:.0f})",
                "Group": q_lbl,
                "Mean": round(s_ps["mean"], dec),
                "Individual SD": round(s_ps["sd"], dec),
                "95% Group Interval": f"[{s_ps['ci95_lo']:.{dec}f}, {s_ps['ci95_hi']:.{dec}f}]",
            })

    return ResolvedAthletePriors(
        priors=priors,
        fitness_z_effective=z_eff,
        quantile_label=q_lbl,
        measured_count=measured_count,
        total_count=len(specs),
        table_rows=rows,
        conditioned_fick=cond_fick,
        athlete_input=athlete_in,
    )


def build_initial_state_from_priors(
    resolved: ResolvedAthletePriors,
    vo2_rel: Optional[float] = None,
    hr_rest: Optional[float] = None,
    alpha_slow_vl: Optional[float] = None,
) -> Dict[str, float]:
    """Construct a physical ``main.ant`` initial-state override dict from conditioned Fick priors."""
    state = resolve_initial_state(fitness_z=resolved.fitness_z_effective)
    if resolved.conditioned_fick is not None and vo2_rel is None and hr_rest is None and alpha_slow_vl is None:
        state.update(resolved.conditioned_fick["nominal_init"])
        return state

    vo2_val = float(vo2_rel if vo2_rel is not None else resolved.priors["VO2max_rel"]["mean"])
    hr_val = float(hr_rest if hr_rest is not None else resolved.priors["HR_rest"]["mean"])
    hr_max_val = float(resolved.priors["HR_max"]["mean"])
    alpha_val = float(alpha_slow_vl if alpha_slow_vl is not None else resolved.priors["alpha_slow_vl"]["mean"])

    vo2_scale = float(np.clip(vo2_val / REF_VO2MAX_REL, 0.55, 2.15))
    state["VO2_max_scale"] = vo2_scale
    if resolved.fitness_z_effective <= 0.25:
        state["VO2_max_basal"] = vo2_scale
    else:
        r0 = min(1.30, 1.0 + 0.48 * max(0.0, vo2_scale - 1.0))
        state["VO2_max_basal"] = vo2_scale / r0
    state["SV_scale"] = float(np.clip(vo2_scale ** 0.88, 0.55, 2.15))
    state["SV_scale_basal"] = float(np.clip(state["VO2_max_basal"] ** 0.88, 0.55, 2.15))

    state["H_HR_max"] = float(np.clip(hr_max_val, 110.0, 225.0))
    state["HR_rest"] = float(np.clip(hr_val, 38.0, 100.0))
    state["HR_rest_basal"] = float(np.clip(hr_val, 38.0, 100.0))
    state["M_legs_alpha_slow"] = float(np.clip(alpha_val, 0.22, 0.82))
    return state


def intensity_to_zone_and_hr(
    intensity: float,
    hr_rest: float,
    hr_max: float,
    hr_uncertainty_bpm: float = 0.0,
) -> Dict[str, Any]:
    """Translate normalized ``aero_intensity`` [0, 1] into Karvonen HR range."""
    if intensity <= 0.0:
        return {"target_hr_bpm": round(hr_rest, 1), "hr_range_str": "Rest"}
    hrr = max(40.0, hr_max - hr_rest)
    target_hr = hr_rest + intensity * hrr
    lo_hr = max(hr_rest + 20.0, target_hr - 4.0)
    hi_hr = min(hr_max, target_hr + 4.0)
    hr_str = f"{int(round(lo_hr))}–{int(round(hi_hr))} bpm"
    if hr_uncertainty_bpm >= 5.0:
        hr_str += f" (±{int(round(hr_uncertainty_bpm))})"
    return {"target_hr_bpm": round(target_hr, 1), "hr_range_str": hr_str}


def _session_duration(session_key: str, max_session_min: float) -> float:
    spec = SESSION_MENU[session_key]
    if session_key == "REST":
        return 0.0
    if session_key == "Z5_VO2MAX":
        # Effective high-intensity work (e.g. 4-5x4m + WU/CD -> 24-30 min effective work in ODE)
        return float(min(spec["dur_cap_min"], max(22.0, round(max_session_min * 0.55))))
    return float(min(spec["dur_cap_min"], max(25.0, round(max_session_min * spec["dur_frac"] / 5.0) * 5.0)))


def _make_day_phase(
    day_label: str,
    session_key: str,
    dur_min: float,
    modality_key: str,
) -> TrainingPhase:
    mod_cfg = PLANNER_MODALITIES[modality_key]
    spec = SESSION_MENU[session_key]
    if session_key == "REST" or dur_min <= 0.0:
        return TrainingPhase(
            name=f"{day_label}: REST",
            weeks=1.0 / 7.0,
            modality=mod_cfg["modality"],
            custom_modality_shares=mod_cfg["custom_shares"],
            aerobic_sessions_per_week=0.0,
            aerobic_duration_min=0.0,
            aerobic_intensity=0.0,
            progressive_overload=True,
        )
    return TrainingPhase(
        name=f"{day_label}: {session_key}",
        weeks=1.0 / 7.0,
        modality=mod_cfg["modality"],
        custom_modality_shares=mod_cfg["custom_shares"],
        aerobic_sessions_per_week=7.0,
        aerobic_duration_min=float(dur_min),
        aerobic_intensity=float(spec["intensity"]),
        progressive_overload=True,
    )


def build_weekly_microcycle(
    n_sessions: int,
    n_hard: int,
    hard_key: str,
    filler_key: str,
    max_session_min: float,
    condensed_hard: bool = False,
) -> List[Tuple[str, float]]:
    """Construct a clean, well-spaced 7-day microcycle [(session_key, dur_min), ...]."""
    n_sess = int(np.clip(n_sessions, 1, 7))
    n_h = int(np.clip(n_hard, 0, n_sess))

    slot_orders = {
        1: [1],
        2: [1, 4],
        3: [0, 2, 5],
        4: [0, 2, 4, 5],
        5: [0, 1, 3, 4, 5],
        6: [0, 1, 2, 4, 5, 6],
        7: [0, 1, 2, 3, 4, 5, 6],
    }
    active_days = slot_orders[n_sess]

    if n_h == 0:
        hard_days = set()
    elif condensed_hard:
        hard_days = set(active_days[:n_h])
    else:
        if n_h == 1:
            hard_days = {active_days[0]}
        elif n_h == 2:
            hard_days = {active_days[0], active_days[max(1, len(active_days) // 2)]}
        elif n_h == 3:
            hard_days = {active_days[0], active_days[len(active_days) // 2], active_days[-1]}
        else:
            hard_days = set(active_days[:n_h])

    d_hard = _session_duration(hard_key, max_session_min)
    d_fill = _session_duration(filler_key, max_session_min)

    week: List[Tuple[str, float]] = []
    for d in range(7):
        if d not in active_days:
            week.append(("REST", 0.0))
        elif d in hard_days:
            week.append((hard_key, d_hard))
        else:
            week.append((filler_key, d_fill))
    return week


def _assemble_program_from_weeks(
    name: str,
    week_list: Sequence[List[Tuple[str, float]]],
    modality_key: str,
) -> TrainingProgram:
    phases: List[TrainingPhase] = []
    for w_idx, wk in enumerate(week_list, start=1):
        for d_idx, (s_key, dur) in enumerate(wk):
            phases.append(_make_day_phase(f"W{w_idx} {DAY_NAMES[d_idx]}", s_key, dur, modality_key))
    return TrainingProgram(name=name, phases=phases)


def _phase_week_split(total_weeks: int, include_taper: bool) -> Tuple[int, int, int]:
    taper_wk = 1 if (include_taper and total_weeks >= 5) else 0
    work_wk = max(2, total_weeks - taper_wk)
    if work_wk <= 3:
        return (0, work_wk, taper_wk)
    base_wk = max(2, int(round(work_wk * 0.45)))
    build_wk = max(1, work_wk - base_wk)
    return (base_wk, build_wk, taper_wk)


def _score_simulation(
    sim: Dict[str, Any],
    objective_key: str,
    primary_seg: str,
    guardrail_strictness: str,
) -> Tuple[float, Dict[str, float]]:
    obj = OBJECTIVE_PROFILES[objective_key]
    fc = sim["fold_changes"]
    fs = sim["final_state"]
    traj = sim["trajectory"]

    vo2_gain = float(fc["VO2_max_scale"]) - 1.0
    mito_gain = float(fc["Modality_Vv_mito"]) - 1.0
    pwr_gain = float(fc["Maintained_Power_scale"]) - 1.0
    raw_score = obj["w_vo2"] * vo2_gain + obj["w_mito"] * mito_gain + obj["w_power"] * pwr_gain

    max_ot = float(np.max(traj["Overtraining_load"]))
    end_ot = float(fs["Overtraining_load"])
    min_q = float(np.min(traj[f"{primary_seg}_Q_mito"]))
    end_q = float(fs[f"{primary_seg}_Q_mito"])
    max_scope_ratio = float(np.max(traj["Additive_Scope"] / np.maximum(1.0, traj["SusMS_ceiling"])))

    if guardrail_strictness == "conservative":
        ot_limit, end_q_floor = 0.25, 0.94
    elif guardrail_strictness == "aggressive":
        ot_limit, end_q_floor = 0.55, 0.86
    else:
        ot_limit, end_q_floor = 0.38, 0.91

    penalty = 0.0
    if max_ot > ot_limit:
        penalty += 0.65 * (max_ot - ot_limit)
    if end_ot > 0.20:
        penalty += 0.60 * (end_ot - 0.20)
    if end_q < end_q_floor:
        penalty += 0.90 * (end_q_floor - end_q)

    return raw_score - penalty, {
        "raw_score": raw_score,
        "penalty": penalty,
        "score": raw_score - penalty,
        "max_ot": max_ot,
        "end_ot": end_ot,
        "min_q": min_q,
        "end_q": end_q,
        "max_scope_ratio": max_scope_ratio,
    }


def _safe_simulate(
    program: TrainingProgram,
    r_adapt,
    fitness_z: float,
    initial_state: Dict[str, float],
    steps_per_day: int = 1,
    tracked_keys: Optional[Sequence[str]] = None,
) -> Optional[Dict[str, Any]]:
    try:
        return simulate_training_program(
            program,
            r_adapt=r_adapt,
            fitness_z=fitness_z,
            initial_state=initial_state,
            steps_per_day=steps_per_day,
            tracked_keys=tracked_keys,
            include_snapshots=False,
        )
    except RuntimeError:
        return None


def compute_vo2max_plan(
    athlete_in: AthleteProfileInput,
    constraints: PlanConstraints,
    observations: Optional[List[Any]] = None,
    r_adapt=None,
    workers: int = 0,
) -> ComputedPlan:
    """Optimize a day-by-day VO2max / mitochondrial-boosting training plan.

    Evaluates all clean combinations of ``(filler_zone in [Z2_BASE, Z3_TEMPO, Z4_THRESHOLD])``
    and ``(n_hard Z5_VO2MAX sessions/wk in [0, 1, 2, 3])`` across Base & Build phases —
    with ZERO hardcoded preference for Zone 2 so the ODE itself determines whether
    polarized (Z2 + Z5), threshold, or tempo wins for this athlete!
    """
    resolved = resolve_generic_athlete_priors(athlete_in, observations=observations)
    primary_seg = PLANNER_MODALITIES[constraints.modality_key]["primary_segment"]
    fast_keys = _planner_tracked_keys(primary_seg)
    r = _get_adaptation_model(r_adapt)
    init_state = build_initial_state_from_priors(resolved)

    base_wk, build_wk, taper_wk = _phase_week_split(constraints.total_weeks, constraints.include_taper)
    max_s = int(constraints.max_sessions_per_week)
    max_d = float(constraints.max_session_min)

    taper_sess = max(2, int(round(max_s * 0.60)))
    taper_week = build_weekly_microcycle(
        n_sessions=taper_sess,
        n_hard=1 if taper_sess >= 3 else 0,
        hard_key="Z5_VO2MAX",
        filler_key="Z2_BASE",
        max_session_min=max(25.0, round(max_d * 0.60 / 5.0) * 5.0),
    )

    fillers = ("Z2_BASE", "Z3_TEMPO", "Z4_THRESHOLD")
    max_hard_cand = min(3, max_s)

    best_score = -1e9
    best_choice = None
    candidates: List[Dict[str, Any]] = []

    _style_names = {
        "Z2_BASE": "Polarized (Z2 + Z5)",
        "Z3_TEMPO": "Tempo (Z3)",
        "Z4_THRESHOLD": "Threshold (Z4)",
    }

    cand_specs = []
    for filler in fillers:
        for h_base in range(0, min(2, max_hard_cand) + 1):
            for h_build in range(h_base, max_hard_cand + 1):
                w_base = build_weekly_microcycle(max_s, h_base, "Z5_VO2MAX", filler, max_d)
                w_build = build_weekly_microcycle(max_s, h_build, "Z5_VO2MAX", filler, max_d)
                weeks = [w_base] * base_wk + [w_build] * build_wk + ([taper_week] * taper_wk if taper_wk else [])
                prog = _assemble_program_from_weeks("Candidate Plan", weeks, constraints.modality_key)
                cand_specs.append((filler, h_base, h_build, w_base, w_build, weeks, prog))

    condensed_wk = build_weekly_microcycle(
        max_s, min(4, max_s), "Z5_VO2MAX", "Z2_BASE", max_d, condensed_hard=True
    )
    condensed_weeks = [condensed_wk] * (base_wk + build_wk + taper_wk)
    condensed_prog = _assemble_program_from_weeks(
        "Condensed HIIT (Back-to-Back Z5)", condensed_weeks, constraints.modality_key
    )

    all_progs = [sp[6] for sp in cand_specs] + [condensed_prog]
    all_sims = simulate_programs_batch(
        all_progs,
        fitness_z=resolved.fitness_z_effective,
        initial_state=init_state,
        steps_per_day=1,
        tracked_keys=fast_keys,
        include_snapshots=False,
        r_adapt=r_adapt,
        workers=workers,
    )
    sims = all_sims[:-1]
    condensed_sim = all_sims[-1]
    cand_sim_lookup: Dict[Tuple[str, int, int], Tuple[Dict[str, Any], Dict[str, float]]] = {}

    for (filler, h_base, h_build, w_base, w_build, weeks, prog), sim in zip(cand_specs, sims):
        if sim is None:
            continue
        sc, guard = _score_simulation(
            sim, constraints.objective_key, primary_seg, constraints.guardrail_strictness
        )
        cand_sim_lookup[(filler, h_base, h_build)] = (sim, guard)
        fc_c = sim["fold_changes"]
        is_pure_z2 = filler == "Z2_BASE" and h_base == 0 and h_build == 0
        style_lbl = "Pure Z2 (Base)" if is_pure_z2 else _style_names[filler]
        z5_tag = f"{h_build}×Z5" if h_base == h_build else f"{h_base}→{h_build}×Z5"
        plan_lbl = "Pure Z2" if is_pure_z2 else f"{SESSION_MENU[filler]['short']} + {z5_tag}"
        candidates.append({
            "plan_label": plan_lbl,
            "style": style_lbl,
            "filler": filler,
            "h_base": h_base,
            "h_build": h_build,
            "vo2_pct": round((float(fc_c["VO2_max_scale"]) - 1.0) * 100.0, 2),
            "mito_pct": round((float(fc_c["Modality_Vv_mito"]) - 1.0) * 100.0, 2),
            "power_pct": round((float(fc_c["Maintained_Power_scale"]) - 1.0) * 100.0, 2),
            "objective_pct": round(float(guard["raw_score"]) * 100.0, 2),
            "peak_ot": round(float(guard["max_ot"]), 3),
            "end_q_pct": round(float(guard["end_q"]) * 100.0, 1),
            "score": round(float(sc), 4),
            "is_selected": False,
        })
        if sc > best_score:
            best_score = sc
            best_choice = (filler, h_base, h_build, w_base, w_build, weeks, prog, sim, guard)

    assert best_choice is not None
    filler_opt, h_base_opt, h_build_opt, w_base_opt, w_build_opt, weeks_opt, opt_program, opt_nominal, opt_guard = best_choice
    opt_program.name = "Recommended Optimal Plan"

    # Capture a dense ~100-point (+ workout-peak) multi-organ ODE trace for the winning plan
    _trace_keys = (
        "B_lactate",
        f"M_{primary_seg}_Glycogen_mmol_kg_dw",
        "L_Liver_Glycogen_g",
        "L_Hepcidin_rel",
        "L_IGF1_rel",
        "H_adrenergic_fatigue",
        "H_SV_max_mL",
        f"M_{primary_seg}_V_mito_um2",
        "B_legs_Bone_formation_rel",
    )
    try:
        opt_dense = simulate_training_program(
            opt_program,
            r_adapt=r_adapt,
            fitness_z=resolved.fitness_z_effective,
            initial_state=init_state,
            steps_per_day=1,
            tracked_keys=fast_keys,
            include_snapshots=False,
            trace_keys=_trace_keys,
            trace_points=100,
        )
        if "trace" in opt_dense:
            opt_nominal["trace"] = opt_dense["trace"]
    except RuntimeError:
        pass

    # Mark selected plan and compute non-dominated Pareto fronts across the evaluated grid
    for _c in candidates:
        if _c["filler"] == filler_opt and _c["h_base"] == h_base_opt and _c["h_build"] == h_build_opt:
            _c["is_selected"] = True

    for _i, _ci in enumerate(candidates):
        _dom_strain = False
        _dom_vm = False
        for _j, _cj in enumerate(candidates):
            if _i == _j:
                continue
            if (
                _cj["objective_pct"] >= _ci["objective_pct"]
                and _cj["peak_ot"] <= _ci["peak_ot"]
                and (_cj["objective_pct"] > _ci["objective_pct"] or _cj["peak_ot"] < _ci["peak_ot"])
            ):
                _dom_strain = True
            if (
                _cj["vo2_pct"] >= _ci["vo2_pct"]
                and _cj["mito_pct"] >= _ci["mito_pct"]
                and (_cj["vo2_pct"] > _ci["vo2_pct"] or _cj["mito_pct"] > _ci["mito_pct"])
            ):
                _dom_vm = True
        _ci["is_pareto_strain"] = not _dom_strain
        _ci["is_pareto_vo2_mito"] = not _dom_vm

    weekly_templates: Dict[str, List[Tuple[str, float]]] = {}
    if base_wk > 0:
        weekly_templates["Phase 1: Base"] = w_base_opt
    weekly_templates["Phase 2: Build" if base_wk > 0 else "Main Build"] = w_build_opt
    if taper_wk > 0:
        weekly_templates["Phase 3: Taper"] = taper_week

    hr_rest = resolved.priors["HR_rest"]["mean"]
    hr_max = resolved.priors["HR_max"]["mean"]
    hr_unc = float(
        np.sqrt(
            (0.25 * resolved.priors["HR_rest"]["sd"]) ** 2
            + (0.75 * resolved.priors["HR_max"]["sd"]) ** 2
        )
    )

    calendar_rows: List[Dict[str, Any]] = []
    for ph_label, wk_tpl in weekly_templates.items():
        for d_idx, (s_key, dur) in enumerate(wk_tpl):
            spec = SESSION_MENU[s_key]
            hr_info = intensity_to_zone_and_hr(spec["intensity"], hr_rest, hr_max, hr_unc)
            calendar_rows.append({
                "Phase": ph_label,
                "Day": DAY_NAMES[d_idx],
                "Session": spec["short"],
                "Duration (min)": int(round(dur)) if dur > 0 else 0,
                "Intensity": f"{spec['intensity']*100:.0f}%" if spec["intensity"] > 0 else "—",
                "Target HR": hr_info["hr_range_str"],
                "RPE": spec["rpe"],
                "Workout": spec["workout"],
            })

    zone_mins: Dict[str, float] = {"Z2 Base": 0.0, "Z3/Z4 Threshold": 0.0, "Z5 VO2max": 0.0}
    total_mins = 0.0
    for wk in weeks_opt:
        for s_key, dur in wk:
            if s_key == "REST":
                continue
            total_mins += dur
            if s_key == "Z2_BASE":
                zone_mins["Z2 Base"] += dur
            elif s_key in ("Z3_TEMPO", "Z4_THRESHOLD"):
                zone_mins["Z3/Z4 Threshold"] += dur
            elif s_key == "Z5_VO2MAX":
                zone_mins["Z5 VO2max"] += dur
    zone_distribution = {
        k: round(100.0 * v / max(1.0, total_mins), 1) for k, v in zone_mins.items()
    }

    phase_prescriptions: List[Dict[str, Any]] = []
    wk_cursor = 1
    phase_counts = []
    if base_wk > 0:
        phase_counts.append(("Phase 1: Base", base_wk, w_base_opt))
    phase_counts.append(("Phase 2: Build" if base_wk > 0 else "Main Build", build_wk, w_build_opt))
    if taper_wk > 0:
        phase_counts.append(("Phase 3: Taper", taper_wk, taper_week))

    for ph_name, n_wk, wk_tpl in phase_counts:
        wk_end = wk_cursor + n_wk - 1
        active = [(k, d) for k, d in wk_tpl if k != "REST"]
        wk_hrs = sum(d for _, d in active) / 60.0
        counts: Dict[str, int] = {}
        for k, _ in active:
            counts[SESSION_MENU[k]["short"]] = counts.get(SESSION_MENU[k]["short"], 0) + 1
        mix_str = " + ".join(f"{cnt}× {lbl}" for lbl, cnt in counts.items())
        phase_prescriptions.append({
            "Phase": ph_name,
            "Weeks": f"Wk {wk_cursor}–{wk_end}" if wk_end > wk_cursor else f"Wk {wk_cursor}",
            "Sessions / wk": len(active),
            "Weekly Hours": round(wk_hrs, 1),
            "Weekly Session Mix": mix_str,
        })
        wk_cursor = wk_end + 1

    benchmarks: List[Dict[str, Any]] = []
    all_strats = [("Recommended Optimal Plan", opt_nominal, opt_guard)]
    for b_name, lookup_key in (
        ("Pure Zone-2 (HVT)", ("Z2_BASE", 0, 0)),
        ("Threshold-Heavy (THR)", ("Z4_THRESHOLD", 0, 0)),
    ):
        if lookup_key in cand_sim_lookup:
            b_sim, b_guard = cand_sim_lookup[lookup_key]
            all_strats.append((b_name, b_sim, b_guard))
    if condensed_sim is not None:
        _, c_guard = _score_simulation(
            condensed_sim, constraints.objective_key, primary_seg, constraints.guardrail_strictness
        )
        all_strats.append(("Condensed HIIT (Back-to-Back Z5)", condensed_sim, c_guard))

    for s_name, s_sim, s_guard in all_strats:
        fc = s_sim["fold_changes"]
        status = "✅ Safe / Sustainable"
        if s_guard["max_ot"] > 0.55 or s_guard["end_q"] < 0.85:
            status = "🔴 Overreaching / ROS Collapse"
        elif s_guard["max_ot"] > 0.35 or s_guard["end_q"] < 0.92:
            status = "🟡 High Fatigue / Tight Margin"
        benchmarks.append({
            "Strategy": s_name,
            "VO2max Δ (%)": (fc["VO2_max_scale"] - 1.0) * 100.0,
            "Mito Density Δ (%)": (fc["Modality_Vv_mito"] - 1.0) * 100.0,
            "Sust. Power Δ (%)": (fc["Maintained_Power_scale"] - 1.0) * 100.0,
            "End Q_mito": round(s_guard["end_q"], 2),
            "Peak Overtraining": round(s_guard["max_ot"], 2),
            "Status": status,
        })

    warnings: List[str] = []
    if opt_nominal["fold_changes"]["VO2_max_scale"] < 1.0:
        warnings.append(
            "The highest-scoring schedule still predicts a VO2max decline. "
            "Compare the alternatives and recovery markers before interpreting this plan."
        )
    elif opt_nominal["fold_changes"]["Modality_Vv_mito"] < 1.0:
        warnings.append(
            f"Maintenance deficit: {max_s}×{int(max_d)} min/wk is below the volume needed to expand a "
            f"'{resolved.quantile_label}' mitochondrial baseline; increasing session duration or frequency will help."
        )
    if resolved.measured_count == 0:
        warnings.append(
            "No direct athlete measurements provided (generic population mode). Confidence bands are wide; "
            "entering your Resting HR, Age, or estimated VO2max will narrow the forecast."
        )

    return ComputedPlan(
        program=opt_program,
        nominal=opt_nominal,
        objective_score=opt_guard["score"],
        primary_segment=primary_seg,
        weekly_templates=weekly_templates,
        calendar_rows=calendar_rows,
        phase_prescriptions=phase_prescriptions,
        benchmarks=benchmarks,
        zone_distribution=zone_distribution,
        warnings=warnings,
        priors=resolved,
        constraints=constraints,
        candidates=candidates,
    )


def replan_next_week_from_feedback(
    plan: ComputedPlan,
    checkin_week: int = 3,
    sleep_delta: int = 0,          # -10 (terrible) to +5 (great)
    session_feedback: str = "as_planned",  # "as_planned" | "felt_awful" | "skipped"
    r_adapt=None,
) -> Dict[str, Any]:
    """Closed-loop receding-horizon replanner (Model Predictive Control).

    Simulates up to ``checkin_week``, applies the athlete's real-world feedback
    perturbation (sleep deficit / dead legs / missed session) to ``Overtraining_load``
    and ``Q_mito``, and re-optimizes the upcoming 7 days from that exact perturbed state!
    """
    r = _get_adaptation_model(r_adapt)
    init_state = build_initial_state_from_priors(plan.priors)
    seg = plan.primary_segment
    max_s = int(plan.constraints.max_sessions_per_week)
    max_d = float(plan.constraints.max_session_min)

    day_idx = int(np.clip((checkin_week - 1) * 7, 0, max(0, len(plan.program.phases) - 7)))
    prefix_prog = TrainingProgram(name="prefix", phases=plan.program.phases[:day_idx])
    if day_idx > 0:
        sim_pre = simulate_training_program(
            prefix_prog,
            r_adapt=r,
            fitness_z=plan.priors.fitness_z_effective,
            initial_state=init_state,
            steps_per_day=1,
            include_snapshots=False,
        )
        state_now = dict(init_state)
        for k in ("H_adrenergic_fatigue", "L_IGF1_rel", "L_T3_rel", "VO2_max_scale", "HR_rest", "SV_scale", "SusMS_chronic", "Glycogen"):
            if k in sim_pre["final_state"]:
                state_now[k] = float(sim_pre["final_state"][k])
        for s in SEGMENTS:
            for attr in (
                *(f"M_{s}_{pool}_{field}" for pool in MUSCLE_POOLS for field in ("V_mito", "A_CSA")),
                f"M_{s}_Cap_ratio", f"M_{s}_Neural_drive",
            ):
                if attr in sim_pre["final_state"]:
                    state_now[attr] = float(sim_pre["final_state"][attr])
    else:
        state_now = dict(init_state)

    adr_before = float(state_now.get("H_adrenergic_fatigue", 0.0))
    igf1_before = float(state_now.get("L_IGF1_rel", 1.0))

    adr_bump = 0.0
    igf1_drop = 0.0
    if sleep_delta < 0:
        adr_bump += 0.030 * abs(sleep_delta)
        igf1_drop += 0.012 * abs(sleep_delta)
    elif sleep_delta > 0:
        adr_bump -= 0.015 * sleep_delta

    if session_feedback == "felt_awful":
        adr_bump += 0.22
        igf1_drop += 0.08
    elif session_feedback == "skipped":
        adr_bump -= 0.05

    adr_after = float(np.clip(adr_before + adr_bump, 0.0, 0.80))
    igf1_after = float(np.clip(igf1_before - igf1_drop, 0.55, 1.05))
    state_now["H_adrenergic_fatigue"] = adr_after
    state_now["L_IGF1_rel"] = igf1_after
    ot_before, ot_after = adr_before, adr_after
    q_before, q_after = igf1_before, igf1_after

    orig_phases = plan.program.phases[day_idx : day_idx + 7]
    orig_week: List[Tuple[str, float]] = []
    for ph in orig_phases:
        if ph.aerobic_sessions_per_week <= 0.0:
            orig_week.append(("REST", 0.0))
        else:
            best_k = min(
                ("Z2_BASE", "Z3_TEMPO", "Z4_THRESHOLD", "Z5_VO2MAX"),
                key=lambda k: abs(SESSION_MENU[k]["intensity"] - ph.aerobic_intensity),
            )
            orig_week.append((best_k, float(ph.aerobic_duration_min)))

    cand_weeks: List[List[Tuple[str, float]]] = []
    seen_weeks = set()
    for s_cnt in sorted({max(1, max_s - 2), max(2, max_s - 1), max_s}):
        for n_h in range(0, min(2, s_cnt) + 1):
            for filler in ("Z2_BASE", "Z3_TEMPO", "Z4_THRESHOLD"):
                week = build_weekly_microcycle(s_cnt, n_h, "Z5_VO2MAX", filler, max_d)
                for w in (
                    [week]
                    + (
                        [sorted(week, key=lambda day: day[0] != "REST")]
                        + ([ [("REST", 0.0), *week[1:]] ] if week[0][0] != "REST" else [])
                        if (ot_after > 0.28 or q_after < 0.90)
                        else []
                    )
                ):
                    key = tuple(w)
                    if key not in seen_weeks:
                        seen_weeks.add(key)
                        cand_weeks.append(w)

    tracked = _planner_tracked_keys(seg)
    progs_7d = [_assemble_program_from_weeks("Replan 7d", [cw], plan.constraints.modality_key) for cw in cand_weeks]
    sims_7d = simulate_programs_batch(
        progs_7d,
        fitness_z=plan.priors.fitness_z_effective,
        initial_state=state_now,
        steps_per_day=1,
        tracked_keys=tracked,
        include_snapshots=False,
        r_adapt=r_adapt,
    )

    best_sc = -1e9
    best_wk = orig_week
    best_sim = None
    for cand_wk, sim_7d in zip(cand_weeks, sims_7d):
        if sim_7d is None:
            continue
        sc, _ = _score_simulation(
            sim_7d, plan.constraints.objective_key, seg, plan.constraints.guardrail_strictness
        )
        end_adr = float(sim_7d["final_state"].get("H_adrenergic_fatigue", sim_7d["final_state"]["Overtraining_load"]))
        end_igf1 = float(sim_7d["final_state"].get("L_IGF1_rel", 1.0))
        mean_ex_scope = max(0.0, float(np.mean(sim_7d["trajectory"]["Additive_Scope"])) - 1.60)
        sc -= 0.35 * max(0.0, end_adr - 0.22) + 0.50 * max(0.0, 0.96 - end_igf1)
        sc -= 0.05 * max(0.0, ot_after - 0.30) * mean_ex_scope
        if sc > best_sc:
            best_sc = sc
            best_wk = cand_wk
            best_sim = sim_7d

    hr_rest = plan.priors.priors["HR_rest"]["mean"]
    hr_max = plan.priors.priors["HR_max"]["mean"]
    hr_unc = float(np.sqrt((0.25 * plan.priors.priors["HR_rest"]["sd"]) ** 2 + (0.75 * plan.priors.priors["HR_max"]["sd"]) ** 2))
    rows = []
    n_changed = 0
    for d_idx in range(min(7, len(orig_week))):
        ok, od = orig_week[d_idx]
        nk, nd = best_wk[d_idx]
        changed = (ok != nk) or (abs(od - nd) >= 5.0)
        if changed:
            n_changed += 1
        nspec = SESSION_MENU[nk]
        hr_info = intensity_to_zone_and_hr(nspec["intensity"], hr_rest, hr_max, hr_unc)
        rows.append({
            "Day": DAY_NAMES[d_idx],
            "Original Plan": f"{SESSION_MENU[ok]['short']} ({int(round(od))}m)" if od > 0 else "REST",
            "Adapted Plan": f"{nspec['short']} ({int(round(nd))}m)" if nd > 0 else "REST",
            "Adapted Target HR": hr_info["hr_range_str"],
            "Change": "🔄 Adjusted" if changed else "— Unchanged",
        })

    return {
        "ot_before": round(ot_before, 2),
        "ot_after": round(ot_after, 2),
        "q_before": round(q_before, 2),
        "q_after": round(q_after, 2),
        "end_ot": round(float(best_sim["final_state"].get("H_adrenergic_fatigue", ot_after)), 2) if best_sim else ot_after,
        "end_q": round(float(best_sim["final_state"].get("L_IGF1_rel", q_after)), 2) if best_sim else q_after,
        "n_changed": n_changed,
        "comparison_rows": rows,
    }


def run_plan_mc_uncertainty(
    plan: ComputedPlan,
    n_samples: int = 55,
    seed: int = 42,
    r_adapt=None,
) -> Dict[str, Any]:
    """Propagate baseline prior uncertainty + biological kinetic uncertainty through the daily plan."""
    r = _get_adaptation_model(r_adapt)
    base_defaults = None

    total_weeks = int(plan.constraints.total_weeks)
    weeks_grid = np.arange(0, total_weeks + 1, dtype=float)
    n_pts = len(weeks_grid)
    seg = plan.primary_segment

    tracked = [
        "VO2_max_scale",
        "Modality_Vv_mito",
        "Maintained_Power_scale",
        "HR_rest",
        f"{seg}_Q_mito",
        "Overtraining_load",
        "Additive_Scope",
        "SusMS_ceiling",
    ]

    vo2_pr = plan.priors.priors["VO2max_rel"]
    hr_pr = plan.priors.priors["HR_rest"]
    alpha_pr = plan.priors.priors["alpha_slow_vl"]

    def _build_draws(sample_baseline: bool, sample_kinetics: bool, n_mc: int, rng_seed: int) -> List[Dict[str, float]]:
        rng = np.random.default_rng(rng_seed)
        draws_list: List[Dict[str, float]] = []
        base_fick_draws: Optional[List[Dict[str, float]]] = None
        if sample_baseline and plan.priors.athlete_input is not None:
            ath = plan.priors.athlete_input
            cond = condition_fick_prior(
                n_out=n_mc,
                sex=ath.sex,
                age_yr=ath.age_yr,
                fitness_z=ath.fitness_z,
                fitness_quantile=ath.fitness_quantile,
                vo2max_rel=ath.vo2max_rel,
                hr_max_bpm=ath.hr_max_bpm,
                hr_rest_bpm=ath.hr_rest_bpm,
                alpha_slow_vl=ath.alpha_slow_vl,
                seed=rng_seed,
            )
            base_fick_draws = cond["posterior_draws"]
        nominal_state = build_initial_state_from_priors(plan.priors)

        for i_draw in range(n_mc):
            if base_fick_draws is not None:
                init_ovr = resolve_initial_state(fitness_z=plan.priors.fitness_z_effective)
                init_ovr.update(base_fick_draws[i_draw])
            else:
                init_ovr = dict(nominal_state)
            if sample_kinetics:
                k_ovr = sample_adaptation_parameter_overrides(rng, base_defaults, sample_alpha_slow=False)
                init_ovr.update(k_ovr)
            draws_list.append(init_ovr)
        return draws_list

    n_kin = max(16, n_samples // 2)
    full_draws = _build_draws(True, True, n_samples, seed)
    kin_draws = _build_draws(False, True, n_kin, seed + 101)
    all_draws = full_draws + kin_draws

    all_sims = simulate_programs_batch(
        [plan.program] * len(all_draws),
        fitness_z=plan.priors.fitness_z_effective,
        initial_states=all_draws,
        steps_per_day=1,
        tracked_keys=tracked,
        include_snapshots=False,
        r_adapt=r_adapt,
    )

    def _collect_trajs(sims_slice):
        trajs = {c: [] for c in tracked}
        vo2_rel_traj = []
        for sim in sims_slice:
            if sim is None:
                continue
            t_wk = sim["time_weeks"]
            for c in tracked:
                trajs[c].append(np.interp(weeks_grid, t_wk, sim["trajectory"][c]))
            vo2_rel_traj.append(trajs["VO2_max_scale"][-1] * REF_VO2MAX_REL)
        out_trajs = {c: np.asarray(trajs[c], dtype=float) for c in tracked}
        out_trajs["VO2max_rel"] = np.asarray(vo2_rel_traj, dtype=float)
        return out_trajs

    full_trajs = _collect_trajs(all_sims[: len(full_draws)])
    kin_trajs = _collect_trajs(all_sims[len(full_draws) :])

    rows = []
    for metric, mat in full_trajs.items():
        base_col = np.maximum(mat[:, 0:1], 1e-9)
        pct_mat = (mat / base_col - 1.0) * 100.0
        for w_idx, wk in enumerate(weeks_grid):
            v = mat[:, w_idx]
            vp = pct_mat[:, w_idx]
            rows.append({
                "metric": metric,
                "week": float(wk),
                "mean": float(np.mean(v)),
                "lo68": float(np.percentile(v, 16.0)),
                "hi68": float(np.percentile(v, 84.0)),
                "lo95": float(np.percentile(v, 2.5)),
                "hi95": float(np.percentile(v, 97.5)),
                "pct_mean": float(np.mean(vp)),
                "pct_lo68": float(np.percentile(vp, 16.0)),
                "pct_hi68": float(np.percentile(vp, 84.0)),
                "pct_lo95": float(np.percentile(vp, 2.5)),
                "pct_hi95": float(np.percentile(vp, 97.5)),
            })

    summary_df = pd.DataFrame(rows)

    def _end_stats(metric: str) -> Dict[str, float]:
        sub = summary_df[(summary_df["metric"] == metric) & (summary_df["week"] == float(total_weeks))].iloc[0]
        full_end = full_trajs[metric][:, -1]
        kin_end = kin_trajs[metric][:, -1]
        full_w95 = float(np.percentile(full_end, 97.5) - np.percentile(full_end, 2.5))
        kin_w95 = float(np.percentile(kin_end, 97.5) - np.percentile(kin_end, 2.5))
        reducible_pct = max(0.0, min(100.0, 100.0 * (1.0 - kin_w95 / max(full_w95, 1e-9))))
        return {
            "mean": float(sub["mean"]),
            "lo68": float(sub["lo68"]),
            "hi68": float(sub["hi68"]),
            "lo95": float(sub["lo95"]),
            "hi95": float(sub["hi95"]),
            "pct_mean": float(sub["pct_mean"]),
            "pct_lo68": float(sub["pct_lo68"]),
            "pct_hi68": float(sub["pct_hi68"]),
            "pct_lo95": float(sub["pct_lo95"]),
            "pct_hi95": float(sub["pct_hi95"]),
            "full_width95": full_w95,
            "kinetic_width95": kin_w95,
            "reducible_ci_pct": reducible_pct,
        }

    return {
        "summary_df": summary_df,
        "headlines": {
            "VO2max_rel": _end_stats("VO2max_rel"),
            "Modality_Vv_mito": _end_stats("Modality_Vv_mito"),
            "Maintained_Power_scale": _end_stats("Maintained_Power_scale"),
            "HR_rest": _end_stats("HR_rest"),
        },
        "weeks_grid": weeks_grid,
    }


def run_pareto_mc_uncertainty(
    plan: ComputedPlan,
    n_samples: int = 24,
    seed: int = 42,
    r_adapt=None,
) -> Dict[str, Any]:
    """Run paired Monte Carlo uncertainty on the Pareto-front plans (+ Pure Z2 & selected).

    Uses the exact same athlete draws across plans so both marginal 68% X/Y error bars
    (Peak Overtraining Strain vs. Objective Gain) and paired win-probabilities
    (``P(selected beats Pure Z2)``) are computed consistently.
    """
    r = _get_adaptation_model(r_adapt)
    base_defaults = None
    base_adr_clear = float(r["H_k_adr_clear_day"])

    vo2_pr = plan.priors.priors["VO2max_rel"]
    hr_pr = plan.priors.priors["HR_rest"]
    alpha_pr = plan.priors.priors["alpha_slow_vl"]

    # Pre-generate paired athlete draws from the central Fick SIR posterior + kinetic responder spread
    rng = np.random.default_rng(seed)
    sigma_ot = float(np.sqrt(np.log(1.0 + 0.15 ** 2)))
    mu_ot = -0.5 * sigma_ot * sigma_ot
    ath = plan.priors.athlete_input
    if ath is not None:
        cond_draws = condition_fick_prior(
            n_out=n_samples,
            sex=ath.sex,
            age_yr=ath.age_yr,
            fitness_z=ath.fitness_z,
            fitness_quantile=ath.fitness_quantile,
            vo2max_rel=ath.vo2max_rel,
            hr_max_bpm=ath.hr_max_bpm,
            hr_rest_bpm=ath.hr_rest_bpm,
            alpha_slow_vl=ath.alpha_slow_vl,
            seed=seed,
        )["posterior_draws"]
    else:
        cond_draws = [build_initial_state_from_priors(plan.priors) for _ in range(n_samples)]

    draws: List[Dict[str, float]] = []
    for base_draw in cond_draws:
        init_ovr = resolve_initial_state(fitness_z=plan.priors.fitness_z_effective)
        init_ovr.update(base_draw)
        k_ovr = sample_adaptation_parameter_overrides(rng, base_defaults, sample_alpha_slow=False)
        init_ovr.update(k_ovr)
        init_ovr["H_k_adr_clear_day"] = base_adr_clear * float(np.clip(rng.lognormal(mu_ot, sigma_ot), 0.65, 1.55))
        draws.append(init_ovr)

    # Pick unique target plans: Pareto front + selected + Pure Z2 baseline
    targets: List[Dict[str, Any]] = []
    seen_keys = set()
    for c in plan.candidates:
        is_z2 = c["filler"] == "Z2_BASE" and c["h_base"] == 0 and c["h_build"] == 0
        if c.get("is_pareto_strain") or c.get("is_selected") or is_z2:
            key = (c["filler"], c["h_base"], c["h_build"])
            if key not in seen_keys:
                seen_keys.add(key)
                targets.append(c)

    c_cons = plan.constraints
    base_wk, build_wk, taper_wk = _phase_week_split(c_cons.total_weeks, c_cons.include_taper)
    max_s = int(c_cons.max_sessions_per_week)
    max_d = float(c_cons.max_session_min)
    taper_sess = max(2, int(round(max_s * 0.60)))
    taper_week = build_weekly_microcycle(
        n_sessions=taper_sess,
        n_hard=1 if taper_sess >= 3 else 0,
        hard_key="Z5_VO2MAX",
        filler_key="Z2_BASE",
        max_session_min=max(25.0, round(max_d * 0.60 / 5.0) * 5.0),
    )

    seg = plan.primary_segment
    fast_keys = _planner_tracked_keys(seg)
    obj = OBJECTIVE_PROFILES[c_cons.objective_key]

    frontier_rows: List[Dict[str, Any]] = []
    obj_draws_by_key: Dict[Tuple[str, int, int], np.ndarray] = {}
    selected_key: Optional[Tuple[str, int, int]] = None
    z2_key: Optional[Tuple[str, int, int]] = None

    batch_progs: List[TrainingProgram] = []
    batch_inits: List[Dict[str, float]] = []
    target_meta: List[Tuple[Dict[str, Any], Tuple[str, int, int]]] = []
    for c in targets:
        key = (c["filler"], int(c["h_base"]), int(c["h_build"]))
        if c.get("is_selected"):
            selected_key = key
        if c["filler"] == "Z2_BASE" and c["h_base"] == 0 and c["h_build"] == 0:
            z2_key = key

        w_base = build_weekly_microcycle(max_s, key[1], "Z5_VO2MAX", key[0], max_d)
        w_build = build_weekly_microcycle(max_s, key[2], "Z5_VO2MAX", key[0], max_d)
        weeks = [w_base] * base_wk + [w_build] * build_wk + ([taper_week] * taper_wk if taper_wk else [])
        prog = _assemble_program_from_weeks(c["plan_label"], weeks, c_cons.modality_key)
        target_meta.append((c, key))
        for init_ovr in draws:
            batch_progs.append(prog)
            batch_inits.append(init_ovr)

    batch_sims = simulate_programs_batch(
        batch_progs,
        fitness_z=plan.priors.fitness_z_effective,
        initial_states=batch_inits,
        steps_per_day=1,
        tracked_keys=fast_keys,
        include_snapshots=False,
        r_adapt=r_adapt,
    )

    for t_idx, (c, key) in enumerate(target_meta):
        sims_slice = batch_sims[t_idx * n_samples : (t_idx + 1) * n_samples]
        obj_vals = np.full(n_samples, np.nan, dtype=float)
        ot_vals = np.full(n_samples, np.nan, dtype=float)
        for idx, sim in enumerate(sims_slice):
            if sim is None:
                continue
            fc = sim["fold_changes"]
            raw = (
                obj["w_vo2"] * (float(fc["VO2_max_scale"]) - 1.0)
                + obj["w_mito"] * (float(fc["Modality_Vv_mito"]) - 1.0)
                + obj["w_power"] * (float(fc["Maintained_Power_scale"]) - 1.0)
            ) * 100.0
            obj_vals[idx] = raw
            ot_vals[idx] = float(np.max(sim["trajectory"]["Overtraining_load"]))

        obj_draws_by_key[key] = obj_vals
        valid = np.isfinite(obj_vals) & np.isfinite(ot_vals)
        if not np.any(valid):
            continue
        ov = obj_vals[valid]
        otv = ot_vals[valid]
        frontier_rows.append({
            **c,
            "obj_lo68": round(float(np.percentile(ov, 16.0)), 2),
            "obj_hi68": round(float(np.percentile(ov, 84.0)), 2),
            "ot_lo68": round(float(np.percentile(otv, 16.0)), 3),
            "ot_hi68": round(float(np.percentile(otv, 84.0)), 3),
        })

    prob_beats_z2: Optional[float] = None
    paired_diff_lo68: Optional[float] = None
    paired_diff_hi68: Optional[float] = None
    if selected_key is not None and z2_key is not None and selected_key != z2_key:
        s_arr = obj_draws_by_key.get(selected_key)
        z_arr = obj_draws_by_key.get(z2_key)
        if s_arr is not None and z_arr is not None:
            both = np.isfinite(s_arr) & np.isfinite(z_arr)
            if np.any(both):
                diff = s_arr[both] - z_arr[both]
                prob_beats_z2 = float(np.mean(diff > 0.0) * 100.0)
                paired_diff_lo68 = float(np.percentile(diff, 16.0))
                paired_diff_hi68 = float(np.percentile(diff, 84.0))

    return {
        "frontier_rows": frontier_rows,
        "prob_selected_beats_z2": prob_beats_z2,
        "paired_diff_lo68": paired_diff_lo68,
        "paired_diff_hi68": paired_diff_hi68,
    }


def format_plan_markdown(plan: ComputedPlan, mc: Dict[str, Any]) -> str:
    """Render a clean, portable Markdown per-session training plan for download."""
    hl = mc["headlines"]
    mod_label = PLANNER_MODALITIES[plan.constraints.modality_key]["label"]
    obj_label = OBJECTIVE_PROFILES[plan.constraints.objective_key]["label"]
    zd = plan.zone_distribution

    lines = [
        f"# Per-Session VO2max & Mitochondrial Training Plan ({plan.constraints.total_weeks} Weeks)",
        "",
        f"- **Modality:** {mod_label}",
        f"- **Objective:** {obj_label}",
        f"- **Schedule Budget:** Up to {plan.constraints.max_sessions_per_week} sessions/wk × {plan.constraints.max_session_min} min",
        f"- **Emergent Intensity Distribution:** Z2 Base `{zd['Z2 Base']}%` · Z3/Z4 Threshold `{zd['Z3/Z4 Threshold']}%` · Z5 VO2max `{zd['Z5 VO2max']}%`",
        f"- **Effective Fitness Quantile:** `{plan.priors.quantile_label}` ({plan.priors.measured_count}/{plan.priors.total_count} traits directly measured)",
        "",
        "## Projected Outcomes (Mean / 95% CI)",
        f"- **VO2max:** {hl['VO2max_rel']['mean']:.1f} mL/kg/min ({hl['VO2max_rel']['pct_mean']:+.1f}%, 95% CI: {hl['VO2max_rel']['pct_lo95']:+.1f}% to {hl['VO2max_rel']['pct_hi95']:+.1f}%)",
        f"- **Mitochondrial Density (`Vv_mito`):** {hl['Modality_Vv_mito']['pct_mean']:+.1f}% (95% CI: {hl['Modality_Vv_mito']['pct_lo95']:+.1f}% to {hl['Modality_Vv_mito']['pct_hi95']:+.1f}%)",
        f"- **Sustainable Power:** {hl['Maintained_Power_scale']['pct_mean']:+.1f}% (95% CI: {hl['Maintained_Power_scale']['pct_lo95']:+.1f}% to {hl['Maintained_Power_scale']['pct_hi95']:+.1f}%)",
        f"- **Resting HR:** {hl['HR_rest']['mean']:.1f} bpm (95% CI: {hl['HR_rest']['lo95']:.1f}–{hl['HR_rest']['hi95']:.1f} bpm)",
        "",
        "## Phase Summary",
        "",
        "| Phase | Weeks | Sessions/wk | Weekly Hours | Session Mix |",
        "| :--- | :--- | :---: | :---: | :--- |",
    ]
    for row in plan.phase_prescriptions:
        lines.append(
            f"| {row['Phase']} | {row['Weeks']} | {row['Sessions / wk']} | {row['Weekly Hours']} h | {row['Weekly Session Mix']} |"
        )
    lines.extend([
        "",
        "## Weekly Per-Session Calendar",
        "",
        "| Phase | Day | Session | Duration | Intensity | Target HR | Workout |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :--- |",
    ])
    for row in plan.calendar_rows:
        lines.append(
            f"| {row['Phase']} | {row['Day']} | {row['Session']} | {row['Duration (min)']} min | "
            f"{row['Intensity']} | {row['Target HR']} | {row['Workout']} |"
        )
    if plan.warnings:
        lines.extend(["", "## Notes & Caveats"])
        for w in plan.warnings:
            lines.append(f"- {w}")
    return "\n".join(lines) + "\n"
