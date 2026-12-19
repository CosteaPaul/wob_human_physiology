"""Multi-week Training Program encoder & Antimony adaptation bridge.

Connects a structured ``TrainingProgram`` (endurance modality, frequency, session
duration, intensity, progressive overload, and per-muscle heavy resistance training)
to the slow-timescale Antimony ODE model ``models/adaptation.ant`` (time unit = 1 day),
and transfers the resulting adapted physiological state into:
1. The fast-timescale metabolic Antimony model (``models/main.ant``)
2. The MuJoCo ``AthleteProfile`` musculoskeletal twin (``utils/athlete_twin.py``)
"""

from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from wob_physio.model import SEGMENTS, load_adaptation_model, load_global_model, MUSCLE_POOLS
from wob_physio.acute import AcuteStep
from wob_physio.session import (
    BED_REST_STEPS,
    HABITUAL_DAILY_STEPS,
    integrate_session,
    load_session_model,
    measure_acute_vo2max,
    simulate_acute_turnover,
)

if TYPE_CHECKING:
    from utils.athlete_twin import AthleteProfile


MODALITY_SHARES: Dict[str, Dict[str, float]] = {
    "rowing": {"legs": 0.48, "lower_back": 0.22, "upper_back": 0.18, "arms": 0.12},
    "cycling": {"legs": 0.90, "lower_back": 0.06, "upper_back": 0.02, "arms": 0.02},
    "arm_crank": {"legs": 0.05, "lower_back": 0.10, "upper_back": 0.35, "arms": 0.50},
    "rest": {"legs": 0.0, "lower_back": 0.0, "upper_back": 0.0, "arms": 0.0},
    "bed_rest": {"legs": 0.0, "lower_back": 0.0, "upper_back": 0.0, "arms": 0.0},
}

# Standard baseline cohort categories for initializing literature studies and athletes
# when individual biopsy/VO2max baselines are categorized only by training status:
COHORT_BASELINES: Dict[str, Dict[str, float]] = {
    "individual_reported": {
        "V_mito": 1.00,
        "A_CSA": 1.00,
        "Cap_ratio": 1.00,
        "VO2_max_scale": 1.00,
        "Q_mito": 1.00,
    },
    "sedentary": {
        "V_mito": 0.92,
        "A_CSA": 0.95,
        "Cap_ratio": 0.94,
        "VO2_max_scale": 0.92,
        "Q_mito": 1.00,
    },
    "untrained": {
        "V_mito": 1.00,
        "A_CSA": 1.00,
        "Cap_ratio": 1.00,
        "VO2_max_scale": 1.00,
        "Q_mito": 1.00,
    },
    "recreationally_active": {
        "V_mito": 1.15,
        "A_CSA": 1.04,
        "Cap_ratio": 1.10,
        "VO2_max_scale": 1.08,
        "Q_mito": 1.02,
    },
    "trained": {
        "V_mito": 1.45,
        "A_CSA": 1.12,
        "Cap_ratio": 1.30,
        "VO2_max_scale": 1.20,
        "Q_mito": 1.10,
    },
    "elite": {
        "V_mito": 1.65,
        "A_CSA": 1.12,
        "Cap_ratio": 1.48,
        "VO2_max_scale": 1.48,
        "Q_mito": 1.24,
    },
}


def _load_athlete_mapping(athlete: Any) -> Any:
    """Accept an AthleteProfile/object, dict, or JSON path without importing mujoco/athlete_twin."""
    if isinstance(athlete, (str, os.PathLike, Path)):
        with open(athlete, "r", encoding="utf-8") as f:
            return json.load(f)
    return athlete


def _athlete_attr(prof: Any, key: str, default: Any = None) -> Any:
    if prof is None:
        return default
    if isinstance(prof, dict):
        val = prof.get(key, default)
    else:
        val = getattr(prof, key, default)
    return default if val is None else val


def fitness_z_to_adaptation_baseline(z: float) -> Dict[str, float]:
    """Map continuous fitness z-score z in [-2.5, +4.0] to adaptation.ant baseline state scales."""
    zf = float(np.clip(z, -2.5, 4.0))
    v_mito = float(np.clip(np.exp(0.175 * zf), 0.70, 2.20))
    a_csa = float(np.clip(1.0 + 0.045 * zf, 0.85, 1.20))
    cap = float(np.clip(1.0 + 0.65 * (v_mito - 1.0), 0.75, 1.85))
    vo2_sc = float(np.clip(1.0 + 0.13 * zf + 0.01 * max(0.0, zf) ** 2, 0.70, 1.80))
    q_mito = float(np.clip(1.0 + 0.025 * max(0.0, zf) ** 2, 0.90, 1.35))
    return {
        "V_mito": v_mito,
        "A_CSA": a_csa,
        "Cap_ratio": cap,
        "VO2_max_scale": vo2_sc,
        "Q_mito": q_mito,
    }


def resolve_initial_state(
    cohort: Optional[str] = None,
    athlete: Optional[Any] = None,
    overrides: Optional[Dict[str, float]] = None,
    fitness_z: Optional[float] = None,
) -> Dict[str, float]:
    """Build a complete initial state dictionary for ``models/adaptation.ant`` from a
    continuous ``fitness_z`` (or legacy cohort category ``'sedentary'``, ``'untrained'``,
    ``'recreationally_active'``, ``'trained'``, ``'elite'``), an athlete dict/object
    (or path to ``athletes/*.json``), and optional parameter overrides.
    """
    prof = _load_athlete_mapping(athlete) if athlete is not None else None
    if fitness_z is None and prof is not None:
        fz_attr = _athlete_attr(prof, "fitness_z")
        if fz_attr is not None:
            fitness_z = float(fz_attr)
        elif _athlete_attr(prof, "weekly_training_hours") is not None:
            from wob_physio.acute import estimate_fitness_z_from_training

            fitness_z = estimate_fitness_z_from_training(
                float(_athlete_attr(prof, "weekly_training_hours")),
                float(_athlete_attr(prof, "training_years", 1.0)),
            )

    if fitness_z is not None:
        preset = fitness_z_to_adaptation_baseline(fitness_z)
    else:
        if prof is not None and cohort is None:
            cohort = _athlete_attr(prof, "fitness_cohort", "recreationally_active")
        if cohort is None:
            cohort = "untrained"
        if cohort not in COHORT_BASELINES:
            raise ValueError(f"Unknown cohort {cohort!r}; expected one of {list(COHORT_BASELINES)}")
        preset = COHORT_BASELINES[cohort]
    state: Dict[str, float] = {
        "VO2_max_scale": float(preset["VO2_max_scale"]),
    }
    for seg in SEGMENTS:
        csa = float(preset["A_CSA"])
        if prof is not None:
            s_attr = _athlete_attr(prof, f"strength_{seg}")
            if s_attr is not None:
                csa = float(s_attr)
        v_m = float(preset["V_mito"]) * csa
        cap = float(preset["Cap_ratio"])
        if prof is not None:
            m_attr = _athlete_attr(prof, f"mito_scale_{seg}")
            if m_attr is not None:
                # mito_scale_<seg> is mitochondrial volume density Vv_mito = V_mito / A_CSA
                v_m = float(m_attr) * csa
                cap = 1.0 + 0.65 * (float(m_attr) - 1.0)
        for pool in MUSCLE_POOLS:
            prefix = f"M_{seg}_{pool}_"
            state[prefix + "V_mito"] = v_m
            state[prefix + "V_mito_basal"] = csa
            state[prefix + "A_CSA"] = csa
            state[prefix + "A_CSA_basal"] = csa
        state[f"M_{seg}_Cap_ratio"] = cap
        q_basal = float(preset.get("Q_mito", 1.0))
        state[f"{seg}_Q_mito"] = q_basal
        state[f"M_{seg}_Q_mito_basal"] = q_basal

    vo2_sc = _athlete_attr(prof, "vo2_max_scale")
    if vo2_sc is not None:
        state["VO2_max_scale"] = float(vo2_sc)
    hr_rest = _athlete_attr(prof, "hr_rest_bpm")
    if hr_rest is not None:
        state["HR_rest"] = float(hr_rest)
        state["HR_rest_basal"] = float(hr_rest)
    sv_sc = _athlete_attr(prof, "sv_scale")
    if sv_sc is not None:
        state["SV_scale"] = float(sv_sc)
        state["SV_scale_basal"] = float(sv_sc)

    mass_kg = _athlete_attr(prof, "body_mass_kg")
    if mass_kg is None:
        mass_kg = _athlete_attr(prof, "mass_kg")
    bf_pct = _athlete_attr(prof, "body_fat_pct")
    if mass_kg is not None:
        m_val = float(mass_kg)
        bf_val = float(bf_pct) if bf_pct is not None else 18.0
        bf_frac = min(0.55, max(0.05, bf_val / 100.0))
        state["FFM_0_kg"] = m_val * (1.0 - bf_frac)
        state["Fat_Mass_kg"] = m_val * bf_frac

    if overrides:
        for k, v in overrides.items():
            if k.endswith("_alpha_slow") and not 0 <= float(v) <= 1:
                raise ValueError(f"{k} must be a fraction in [0, 1]")
            state[k] = float(v)
    if "VO2_max_basal" not in (overrides or {}):
        v0 = float(state["VO2_max_scale"])
        r0 = 1.0 + 0.48 * max(0.0, v0 - 1.0)
        state["VO2_max_basal"] = v0 / r0
    if "SV_scale" not in state:
        state["SV_scale"] = float(np.clip(float(state["VO2_max_scale"]) ** 0.88, 0.55, 2.15))
    if "SV_scale_basal" not in state:
        state["SV_scale_basal"] = float(np.clip(float(state["VO2_max_basal"]) ** 0.88, 0.55, 2.15))
    return state


@dataclass
class TrainingPhase:
    """A block of training lasting ``weeks`` weeks (or ``days`` days if specified).

    Parameters
    ----------
    name : str
        Descriptive label (e.g., ``"Hoppeler 1985 6-wk cycling"``).
    weeks : float
        Duration of this phase in weeks (converted to ``7 * weeks`` days).
    modality : str
        Aerobic modality key in ``MODALITY_SHARES`` (``'rowing'``, ``'cycling'``,
        ``'arm_crank'``, ``'rest'``) or custom via ``custom_modality_shares``.
    aerobic_sessions_per_week : float
        Number of endurance sessions per week (e.g. 5.0 in Hoppeler et al. 1985).
    aerobic_duration_min : float
        Duration per endurance session in minutes (e.g. 30.0 in Hoppeler et al. 1985).
    aerobic_intensity : float
        Normalized exercise intensity in ``[0, 1]`` (e.g. ``0.78`` for 85-90% HRmax / 4 mM lactate).
    progressive_overload : bool
        If True, workload scales up as local aerobic capacity adapts so relative intensity
        stays clamped (as in Hoppeler et al. 1985); if False, absolute wattage is fixed.
    resistance_load : Dict[str, float]
        Per-segment heavy resistance load fraction of 1RM in ``[0, 1]`` (e.g. ``{"legs": 0.85}``).
    resistance_sets_norm : Dict[str, float]
        Per-segment normalized heavy resistance volume (``1.0`` = standard 3x/wk 5-6 sets/session).
    custom_modality_shares : Optional[Dict[str, float]]
        Optional explicit per-segment aerobic work shares summing to 1.0.
    """

    name: str = "Training Block"
    weeks: float = 6.0
    modality: str = "rowing"
    aerobic_sessions_per_week: float = 0.0
    aerobic_duration_min: float = 30.0
    aerobic_intensity: float = 0.0
    progressive_overload: bool = True
    resistance_load: Dict[str, float] = field(default_factory=dict)
    resistance_sets_norm: Dict[str, float] = field(default_factory=dict)
    custom_modality_shares: Optional[Dict[str, float]] = None
    sleep_opportunity_h: float = 8.0
    antioxidant_supp: float = 0.0
    energy_intake_delta_kcal: float = 0.0
    power_watts: Optional[float] = None
    direct_session: bool = False
    work_sec: Optional[float] = None
    rest_sec: Optional[float] = None
    reps: Optional[int] = None

    def __post_init__(self) -> None:
        if not isinstance(self.direct_session, bool):
            raise ValueError("direct_session must be a boolean")
        if self.work_sec is None and self.rest_sec is None and self.reps is None:
            return
        if (self.work_sec is None or not np.isfinite(self.work_sec) or self.work_sec <= 0
                or self.rest_sec is None or not np.isfinite(self.rest_sec) or self.rest_sec < 0
                or type(self.reps) is not int or self.reps < 1):
            raise ValueError("Intervals require positive work_sec, nonnegative rest_sec and integer reps >= 1")
        self.direct_session = True

    def session_steps(self, power_w: float) -> List[AcuteStep]:
        if self.work_sec is None:
            return [AcuteStep(power_w, self.aerobic_duration_min)]
        assert self.reps is not None and self.rest_sec is not None
        steps = []
        for i in range(self.reps):
            if i and self.rest_sec:
                steps.append(AcuteStep(0.0, self.rest_sec / 60.0))
            steps.append(AcuteStep(power_w, self.work_sec / 60.0))
        return steps

    @property
    def duration_days(self) -> float:
        return float(self.weeks) * 7.0

    def modality_shares(self) -> Dict[str, float]:
        if self.custom_modality_shares is not None:
            return dict(self.custom_modality_shares)
        return dict(MODALITY_SHARES.get(self.modality, MODALITY_SHARES["rowing"]))


@dataclass
class TrainingProgram:
    """Multi-phase training program over one or more blocks (e.g. training + detraining).

    Each paper in ``literature/<paper_id>/`` defines its own training protocol directly
    inside its local ``numbers.yaml`` (and/or ``test_paper.py``) and constructs a
    ``TrainingProgram`` via ``TrainingProgram.from_dict(...)`` so paper-specific protocols
    never live in shared utility code.
    """

    name: str
    phases: List[TrainingPhase]

    @classmethod
    def from_dict(cls, spec: Dict[str, Any]) -> "TrainingProgram":
        """Construct a ``TrainingProgram`` from a YAML/JSON dictionary specification."""
        phases = [
            TrainingPhase(
                name=str(p.get("name", f"Phase {i+1}")),
                weeks=float(p.get("weeks", 0.0)),
                modality=str(p.get("modality", "rowing")),
                aerobic_sessions_per_week=float(p.get("aerobic_sessions_per_week", 0.0)),
                aerobic_duration_min=float(p.get("aerobic_duration_min", 30.0)),
                aerobic_intensity=float(p.get("aerobic_intensity", 0.0)),
                progressive_overload=bool(p.get("progressive_overload", True)),
                resistance_load=dict(p.get("resistance_load") or {}),
                resistance_sets_norm=dict(p.get("resistance_sets_norm") or {}),
                custom_modality_shares=(
                    dict(p["custom_modality_shares"]) if p.get("custom_modality_shares") else None
                ),
                sleep_opportunity_h=float(
                    p.get("sleep_opportunity_h", spec.get("sleep_opportunity_h", 8.0))
                ),
                antioxidant_supp=float(
                    p.get("antioxidant_supp", spec.get("antioxidant_supp", 0.0))
                ),
                energy_intake_delta_kcal=float(
                    p.get("energy_intake_delta_kcal", spec.get("energy_intake_delta_kcal", 0.0))
                ),
                power_watts=(float(p["power_watts"]) if p.get("power_watts") is not None else None),
                direct_session=p.get("direct_session", False),
                work_sec=p.get("work_sec"),
                rest_sec=p.get("rest_sec"),
                reps=p.get("reps"),
            )
            for i, p in enumerate(spec.get("phases", []))
        ]
        return cls(name=str(spec.get("name", "Training Program")), phases=phases)


def _reset_roadrunner_pristine(r_adapt) -> None:
    r_adapt.resetToOrigin()
    fit = getattr(r_adapt, "_multiscale_fit", None)
    if fit is not None:
        from wob_physio.multiscale import apply_multiscale_fit

        apply_multiscale_fit(r_adapt, fit)


_DEFAULT_TRACKED_KEYS: Tuple[str, ...] = tuple(
    [
        "VO2_max_scale",
        "VO2_max_cap",
        "VO2_max_rel",
        "SV_scale",
        "HR_rest",
        "HR_sleep",
        "Nocturnal_Repair_Heat",
        "SMR_rel",
        "Sleep_eff",
        "Sleep_duration_h",
        "Sleep_duration_rel",
        "sleep_opportunity_h",
        "antioxidant_supp",
        "ros_biogen_eff",
        "Total_MaxPower",
        "WholeBody_Muscle_CSA_scale",
        "WholeBody_FFM_scale",
        "Body_Mass_kg",
        "FFM_kg",
        "Delta_FFM_kg",
        "Fat_Mass_kg",
        "BF_pct",
        "BMR_kcal_day",
        "TDEE_kcal_day",
        "Modality_Vv_mito",
        "Modality_AeroCap",
        "Maintained_Power_scale",
        "SusMS_ceiling",
        "Additive_Scope",
        "SusMS",
        "Overtraining_load",
        "Systemic_Adaptation_Eff",
    ]
    + [
        k
        for seg in SEGMENTS
        for k in (
            f"M_{seg}_Slow_V_mito",
            f"M_{seg}_alpha_slow",
            f"M_{seg}_slow_area_fraction",
            f"M_{seg}_Fast_V_mito",
            f"M_{seg}_Slow_A_CSA",
            f"M_{seg}_Fast_A_CSA",
            f"M_{seg}_Slow_V_mito_norm",
            f"M_{seg}_Fast_V_mito_norm",
            f"M_{seg}_A_CSA_total",
            f"M_{seg}_Neural_drive",
            f"{seg}_Strength_1RM",
            f"M_{seg}_V_mito_total",
            f"{seg}_Vv_mito",
            f"{seg}_Q_mito",
            f"M_{seg}_Cap_ratio",
            f"M_{seg}_Cap_density",
            f"{seg}_MaxPower",
            f"{seg}_AeroCap",
        )
    ]
)


def _prepare_session(slow, fast, phase: TrainingPhase) -> None:
    pools = MUSCLE_POOLS
    state = {key: float(slow[key]) for key in ("VO2_max_cap", "SV_scale", "HR_rest")}
    for seg in SEGMENTS:
        state[f"M_{seg}_Cap_density"] = float(slow[f"M_{seg}_Cap_ratio"])
        for pool in pools:
            for attr in ("V_mito", "A_CSA"):
                key = f"M_{seg}_{pool}_{attr}"
                state[key] = float(slow[key])
    apply_adaptation_to_metabolic_model(state, fast)
    for seg in SEGMENTS:
        fast[f"M_{seg}_antioxidant_supp"] = phase.antioxidant_supp
        fast[f"M_{seg}_alpha_slow"] = slow[f"M_{seg}_alpha_slow"]
        for pool in pools:
            key = f"M_{seg}_{pool}_v_mito_unit"
            fast[key] = fast[f"init({key})"] * slow[f"{seg}_Q_mito"]


def _session_inputs(slow, fast, phase: TrainingPhase, power_w: float) -> Dict[str, float]:
    _prepare_session(slow, fast, phase)
    impulses = integrate_session(fast, phase.session_steps(power_w), phase.modality_shares())
    frequency = phase.aerobic_sessions_per_week / 7.0
    # Slow synthesis rates use a 30-minute reference session per day.
    dose = frequency / 30.0
    reserve = fast["H_HR_max"] - fast["H_HR_rest"]
    if reserve <= 0:
        raise ValueError("Maximum heart rate must exceed resting heart rate")
    recovery = impulses["recovery_o2_l"]
    inputs = {
        "direct_session": 1.0,
        "work_o2_l_day": frequency * (impulses["total_VO2_flux"] - recovery),
        "recovery_o2_l_day": frequency * recovery,
        "hr_reserve_dose": dose * impulses["HR"] / reserve,
        "glycolytic_dose": 0.0,
    }
    for seg in SEGMENTS:
        prefix = f"M_{seg}_"
        alpha = slow[prefix + "slow_area_fraction"]
        weights = (("Slow", alpha), ("Fast", 1.0 - alpha))
        for pool, weight in weights:
            cell = prefix + pool + "_"
            glycolysis = max(0.0, impulses[cell + "v_gly"]) / fast[cell + "V_gly_max"]
            inputs["glycolytic_dose"] += slow[seg + "_w_mass"] * weight * dose * glycolysis
            inputs[cell + "biogen_dose"] = dose * max(0.0, impulses[cell + "S_cell_biogen"])
            for target, source in (("remodel_dose", "S_cell_q_remodel"),
                                   ("damage_dose", "J_ROS_excess"), ("force_dose", "f_force")):
                value = weight * dose * max(0.0, impulses[cell + source])
                inputs[prefix + target] = inputs.get(prefix + target, 0.0) + value
    return inputs


def simulate_training_program(
    program: TrainingProgram,
    r_adapt=None,
    cohort: Optional[str] = None,
    athlete: Optional[Any] = None,
    initial_state: Optional[Dict[str, float]] = None,
    steps_per_day: int = 4,
    tracked_keys: Optional[Sequence[str]] = None,
    include_snapshots: bool = True,
    fitness_z: Optional[float] = None,
    session_update_days: float = 7.0,
) -> Dict[str, Any]:
    """Simulate a ``TrainingProgram`` through ``models/adaptation.ant``.

    Initializes the athlete's baseline state from continuous ``fitness_z``,
    ``athlete`` (``AthleteProfile`` or JSON path), and/or explicit ``initial_state`` overrides.
    """
    if r_adapt is None:
        r_adapt = load_adaptation_model()
    else:
        _reset_roadrunner_pristine(r_adapt)

    resolved_init = resolve_initial_state(
        cohort=cohort,
        athlete=athlete,
        overrides=initial_state,
        fitness_z=fitness_z,
    )
    if resolved_init:
        r_adapt.setValues(list(resolved_init.keys()), [float(v) for v in resolved_init.values()])

    # Initialize evaluation readout weights from the first active movement phase
    first_eval_shares = dict(MODALITY_SHARES["rowing"])
    for ph in program.phases:
        sh = ph.modality_shares()
        if sum(sh.values()) > 0.01:
            first_eval_shares = sh
            break
    for seg in SEGMENTS:
        r_adapt[f"eval_w_{seg}"] = float(first_eval_shares.get(seg, 0.0))

    keys_tuple = tuple(tracked_keys) if tracked_keys is not None else _DEFAULT_TRACKED_KEYS
    if getattr(r_adapt, "_cached_tc_keys", None) != keys_tuple:
        r_adapt.timeCourseSelections = ["time", *keys_tuple]
        r_adapt._cached_tc_keys = keys_tuple

    # Bulk C++ initial readout of all selected columns in one SWIG call
    init_vals = np.asarray(r_adapt.getSelectedValues(), dtype=float)[1:]
    init_row = np.empty((1, 1 + len(keys_tuple)), dtype=float)
    init_row[0, 0] = 0.0
    init_row[0, 1:] = init_vals
    blocks: List[np.ndarray] = [init_row]
    phase_snapshots: List[Dict[str, Any]] = []

    # When phase_snapshots are not requested, coalesce consecutive fixed-wattage phases with identical stimulus
    if not include_snapshots and len(program.phases) > 1:
        exec_phases: List[Tuple[TrainingPhase, float]] = []
        for ph in program.phases:
            d = ph.duration_days
            if d <= 0:
                continue
            if exec_phases:
                prev_ph, prev_d = exec_phases[-1]
                if (
                    not ph.progressive_overload
                    and not prev_ph.progressive_overload
                    and not ph.direct_session and not prev_ph.direct_session
                    and ph.modality == prev_ph.modality
                    and ph.custom_modality_shares == prev_ph.custom_modality_shares
                    and ph.aerobic_intensity == prev_ph.aerobic_intensity
                    and ph.power_watts == prev_ph.power_watts
                    and (ph.aerobic_duration_min or 0.0) == (prev_ph.aerobic_duration_min or 0.0)
                    and (ph.aerobic_sessions_per_week or 0.0) == (prev_ph.aerobic_sessions_per_week or 0.0)
                    and ph.resistance_load == prev_ph.resistance_load
                    and ph.resistance_sets_norm == prev_ph.resistance_sets_norm
                    and ph.sleep_opportunity_h == prev_ph.sleep_opportunity_h
                    and ph.antioxidant_supp == prev_ph.antioxidant_supp
                    and ph.energy_intake_delta_kcal == prev_ph.energy_intake_delta_kcal
                ):
                    exec_phases[-1] = (prev_ph, prev_d + d)
                    continue
            exec_phases.append((ph, d))
    else:
        exec_phases = [(ph, ph.duration_days) for ph in program.phases]

    current_eval_shares = first_eval_shares
    prev_rload: Optional[Dict[str, float]] = None
    prev_rsets: Optional[Dict[str, float]] = None
    prev_sys: Optional[Tuple[float, float, float]] = None

    t_cur = 0.0
    last_vals = init_vals
    fast = getattr(r_adapt, "_session_model", None)
    session_inputs: Dict[str, float] = {}
    for phase, days in exec_phases:
        if session_inputs:
            r_adapt.setValues(list(session_inputs), [0.0] * len(session_inputs))
            session_inputs = {}
        shares = phase.modality_shares()
        share_sum = sum(shares.values())
        if share_sum > 0.01 and shares != current_eval_shares:
            current_eval_shares = shares
            for seg in SEGMENTS:
                r_adapt[f"eval_w_{seg}"] = float(current_eval_shares.get(seg, 0.0))

        if phase.resistance_load != prev_rload:
            for seg in SEGMENTS:
                r_adapt[f"resist_load_{seg}"] = float(phase.resistance_load.get(seg, 0.0))
            prev_rload = phase.resistance_load
        if phase.resistance_sets_norm != prev_rsets:
            for seg in SEGMENTS:
                r_adapt[f"resist_sets_{seg}"] = float(phase.resistance_sets_norm.get(seg, 0.0))
            prev_rsets = phase.resistance_sets_norm

        sys_cfg = (float(phase.sleep_opportunity_h), float(phase.antioxidant_supp), float(phase.energy_intake_delta_kcal))
        if sys_cfg != prev_sys:
            r_adapt.sleep_opportunity_h = sys_cfg[0]
            r_adapt.antioxidant_supp = sys_cfg[1]
            r_adapt.energy_intake_delta_kcal = sys_cfg[2]
            prev_sys = sys_cfg

        a_int = float(phase.aerobic_intensity)
        a_dur = float(phase.aerobic_duration_min or 0.0)
        if phase.work_sec is not None and phase.reps is not None:
            a_dur = phase.work_sec * phase.reps / 60.0
        a_swk = float(phase.aerobic_sessions_per_week or 0.0)
        has_power = phase.power_watts is not None and phase.power_watts > 0.0
        is_active = (has_power or a_int > 0.0) and a_dur > 0.0 and a_swk > 0.0 and share_sum > 0.01

        if not is_active:
            for seg in SEGMENTS:
                r_adapt[f"P_{seg}"] = 0.0
            r_adapt.session_min = 0.0
            r_adapt.sessions_per_day = 0.0
            if days > 0:
                n_pts = max(2, int(round(days * steps_per_day)) + 1)
                sim = np.asarray(r_adapt.simulate(t_cur, t_cur + days, n_pts), dtype=float)
                blocks.append(sim[1:, :])
                last_vals = sim[-1, 1:]
                t_cur += days
        else:
            sess_per_day = a_swk / 7.0
            dur_norm = sess_per_day * (a_dur / 30.0)
            int_ceil = 1.0 / ((1.0 + 0.14 * max(0.0, dur_norm - 0.50)) ** 0.45)
            int_eff = a_int if phase.direct_session else min(a_int, int_ceil)
            r_adapt.session_min = a_dur
            r_adapt.sessions_per_day = sess_per_day

            if not phase.direct_session and (has_power or not phase.progressive_overload):
                p_tot_w = float(phase.power_watts) if has_power else int_eff * float(r_adapt["P_ref_modality_W"])
                for seg in SEGMENTS:
                    r_adapt[f"P_{seg}"] = float(shares.get(seg, 0.0)) * p_tot_w
                if days > 0:
                    n_pts = max(2, int(round(days * steps_per_day)) + 1)
                    sim = np.asarray(r_adapt.simulate(t_cur, t_cur + days, n_pts), dtype=float)
                    blocks.append(sim[1:, :])
                    last_vals = sim[-1, 1:]
                    t_cur += days
            else:
                rem = days
                cadence = float(session_update_days) if phase.direct_session else 1.0
                if cadence <= 0.0:
                    raise ValueError("session_update_days must be positive")
                while rem > 1e-9:
                    step_d = min(cadence, rem)
                    reference = "P_struct_modality_W" if phase.progressive_overload else "P_ref_modality_W"
                    p_tot_w = float(phase.power_watts) if has_power else int_eff * float(r_adapt[reference])
                    if phase.direct_session:
                        if fast is None:
                            fast = load_session_model()
                            r_adapt._session_model = fast
                        session_inputs = _session_inputs(r_adapt, fast, phase, p_tot_w)
                        r_adapt.setValues(list(session_inputs), list(session_inputs.values()))
                    for seg in SEGMENTS:
                        r_adapt[f"P_{seg}"] = float(shares.get(seg, 0.0)) * p_tot_w
                    n_pts = max(2, int(round(step_d * steps_per_day)) + 1)
                    sim = np.asarray(r_adapt.simulate(t_cur, t_cur + step_d, n_pts), dtype=float)
                    blocks.append(sim[1:, :])
                    last_vals = sim[-1, 1:]
                    t_cur += step_d
                    rem -= step_d

        if include_snapshots:
            snap = {k: float(last_vals[idx]) for idx, k in enumerate(keys_tuple)}
            snap["phase_name"] = phase.name
            snap["time_days"] = t_cur
            snap["time_weeks"] = t_cur / 7.0
            phase_snapshots.append(snap)

    mat = np.vstack(blocks) if len(blocks) > 1 else init_row
    t_arr = mat[:, 0]
    init_snapshot = {k: float(init_vals[idx]) for idx, k in enumerate(keys_tuple)}
    final_state = {k: float(last_vals[idx]) for idx, k in enumerate(keys_tuple)}
    fold_changes = {
        k: float(last_vals[idx]) / max(float(init_vals[idx]), 1e-9)
        for idx, k in enumerate(keys_tuple)
    }
    return {
        "program_name": program.name,
        "cohort": cohort or (_athlete_attr(athlete, "fitness_cohort") if athlete is not None else "untrained") or "untrained",
        "initial_state": init_snapshot,
        "time_days": t_arr,
        "time_weeks": t_arr / 7.0,
        "trajectory": {k: mat[:, idx + 1] for idx, k in enumerate(keys_tuple)},
        "final_state": final_state,
        "fold_changes": fold_changes,
        "phase_snapshots": phase_snapshots,
    }


# Literature-derived relative parameter uncertainty (CV = sigma / mean) for Monte Carlo
# propagation of model parameter uncertainty in models/adaptation.ant:
ADAPTATION_PARAM_UNCERTAINTY_CV: Dict[str, float] = {
    "k_mito_syn": 0.16,      # Mitochondrial biogenesis rate (Hoppeler 1985 / Howald 1985)
    "k_mito_decay": 0.15,    # Mitochondrial turnover / mitophagy rate (Henriksson 1977)
    "k_csa_syn": 0.18,       # Myofibrillar hypertrophy synthesis rate (Luthi 1986 / Moesgaard 2026)
    "k_csa_decay": 0.18,     # Myofibrillar atrophy decay rate (Seaborne 2018)
    "k_cap_syn": 0.16,       # Angiogenesis rate (Hoppeler 1985)
    "k_cap_decay": 0.16,     # Capillary regression rate
    "k_neural_syn": 0.22,    # Neural motor-skill / firing rate 1RM gain (Moritani & deVries 1979)
    "k_neural_decay": 0.20,  # Neural detraining rate
    "k_aero_neural": 0.25,   # High-intensity aerobic coupling to 1RM neural recruitment
    "k_vo2_syn": 0.16,       # Systemic VO2max adaptation rate (Henriksson 1977 / Hoppeler 1985)
    "k_vo2_decay": 0.16,     # Systemic VO2max decay rate
    "f_muscle_FFM": 0.15,    # Active locomotor muscle share of whole-body DXA FFM (~0.25 +/- 0.038)
    "alpha_slow": 0.18,      # Individual fiber-type composition uncertainty when unbiopsied (~0.50 +/- 0.09)
}


def _tissue_keys(seg):
    for pool in MUSCLE_POOLS:
        for tissue in ("mito", "csa"):
            yield f"M_{seg}_{pool}_k_{tissue}_syn"
            yield f"M_{seg}_{pool}_k_{tissue}_decay"


def sample_adaptation_parameter_overrides(
    rng: np.random.Generator,
    base_defaults: Dict[str, float],
    cv_spec: Optional[Dict[str, float]] = None,
    sample_alpha_slow: bool = True,
) -> Dict[str, float]:
    """Draw one random set of ``models/adaptation.ant`` rate constants from log-normal
    priors centered on the nominal model parameters.
    """
    cvs = dict(ADAPTATION_PARAM_UNCERTAINTY_CV)
    if cv_spec:
        cvs.update(cv_spec)

    def _lognormal_mult(cv: float) -> float:
        if cv <= 0.0:
            return 1.0
        sigma = float(np.sqrt(np.log(1.0 + cv * cv)))
        mu = -0.5 * sigma * sigma
        return float(rng.lognormal(mean=mu, sigma=sigma))

    # Draw systemic multipliers + muscle-shared kinetic multipliers
    m_mito_syn = _lognormal_mult(cvs["k_mito_syn"])
    m_mito_dec = _lognormal_mult(cvs["k_mito_decay"])
    m_csa_syn = _lognormal_mult(cvs["k_csa_syn"])
    m_csa_dec = _lognormal_mult(cvs["k_csa_decay"])
    m_cap_syn = _lognormal_mult(cvs["k_cap_syn"])
    m_cap_dec = _lognormal_mult(cvs["k_cap_decay"])
    m_neur_syn = _lognormal_mult(cvs["k_neural_syn"])
    m_neur_dec = _lognormal_mult(cvs["k_neural_decay"])
    m_aero_neur = _lognormal_mult(cvs["k_aero_neural"])
    m_vo2_syn = _lognormal_mult(cvs["k_vo2_syn"])
    m_vo2_dec = _lognormal_mult(cvs["k_vo2_decay"])
    m_ffm = _lognormal_mult(cvs["f_muscle_FFM"])

    sampled: Dict[str, float] = {
        "k_vo2_syn": base_defaults["k_vo2_syn"] * m_vo2_syn,
        "k_vo2_decay": base_defaults["k_vo2_decay"] * m_vo2_dec,
        "f_muscle_FFM": float(np.clip(base_defaults["f_muscle_FFM"] * m_ffm, 0.14, 0.38)),
    }
    if "k_vo2_stretch" in base_defaults:
        sampled["k_vo2_stretch"] = base_defaults["k_vo2_stretch"] * m_vo2_syn

    for seg in SEGMENTS:
        for pool in MUSCLE_POOLS:
            for tissue, syn, decay in (("mito", m_mito_syn, m_mito_dec), ("csa", m_csa_syn, m_csa_dec)):
                prefix = f"M_{seg}_{pool}_k_{tissue}_"
                key = prefix + "syn"
                sampled[key] = base_defaults[key] * syn
                sampled[prefix + "decay"] = base_defaults[prefix + "decay"] * decay
        sampled[f"M_{seg}_k_cap_syn"] = base_defaults[f"M_{seg}_k_cap_syn"] * m_cap_syn
        sampled[f"M_{seg}_k_cap_decay"] = base_defaults[f"M_{seg}_k_cap_decay"] * m_cap_dec
        sampled[f"M_{seg}_k_neural_syn"] = base_defaults[f"M_{seg}_k_neural_syn"] * m_neur_syn
        sampled[f"M_{seg}_k_neural_decay"] = base_defaults[f"M_{seg}_k_neural_decay"] * m_neur_dec
        sampled[f"M_{seg}_k_aero_neural"] = base_defaults[f"M_{seg}_k_aero_neural"] * m_aero_neur
        if sample_alpha_slow:
            base_a = base_defaults[f"M_{seg}_alpha_slow"]
            a_draw = rng.normal(loc=base_a, scale=base_a * cvs["alpha_slow"])
            sampled[f"M_{seg}_alpha_slow"] = float(np.clip(a_draw, 0.25, 0.80))

    return sampled


DEFAULT_MEASUREMENT_CV: Dict[str, float] = {
    "VO2_max_scale": 0.045,        # Day-to-day + metabolic cart VO2peak test-retest CV (~4.5%)
    "legs_Vv_mito": 0.14,          # Biopsy State 3 respiration / TEM MitoVD assay + sampling CV (~14%)
    "M_legs_A_CSA_total": 0.04,    # Ultrasound/MRI/biopsy fiber CSA measurement CV (~4%)
    "M_legs_Slow_A_CSA": 0.08,     # Type I fiber CSA biopsy sampling CV (~8%)
    "M_legs_Fast_A_CSA": 0.08,     # Type II fiber CSA biopsy sampling CV (~8%)
    "legs_Strength_1RM": 0.055,    # 1RM leg press test-retest CV (~5.5%)
    "WholeBody_FFM_scale": 0.018,  # DXA fat-free mass test-retest CV (~1.8%)
}


def pit_ks_test(
    observed_values: Sequence[float],
    sample_distributions: Sequence[Sequence[float]],
) -> Dict[str, Any]:
    """Probability Integral Transform (PIT) Kolmogorov-Smirnov goodness-of-fit test.

    For each observation ``y_i`` and its corresponding MC predictive sample array ``S_i``,
    computes the mid-rank PIT value ``u_i = (#{s <= y_i} + 0.5) / (len(S_i) + 1)``.
    Under a well-calibrated predictive distribution (neither biased, too narrow, nor too wide),
    ``u_i ~ Uniform(0, 1)``. Returns ``ks_stat``, ``p_value``, ``pit_values``, and ``coverage_95``.
    """
    from scipy.stats import kstest

    pit_vals: List[float] = []
    in_95 = 0
    for y_obs, samples in zip(observed_values, sample_distributions):
        arr = np.asarray(samples, dtype=float)
        u = (float(np.sum(arr <= y_obs)) + 0.5) / (len(arr) + 1.0)
        pit_vals.append(u)
        lo, hi = float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))
        if lo <= y_obs <= hi:
            in_95 += 1

    ks_res = kstest(pit_vals, "uniform")
    return {
        "n": len(pit_vals),
        "ks_stat": float(ks_res.statistic),
        "p_value": float(ks_res.pvalue),
        "coverage_95": float(in_95 / len(pit_vals)) if pit_vals else 0.0,
        "pit_values": pit_vals,
    }


def _lognormal_multiplier(rng: np.random.Generator, cv: float) -> float:
    if cv <= 0.0:
        return 1.0
    sigma = float(np.sqrt(np.log(1.0 + cv * cv)))
    mu = -0.5 * sigma * sigma
    return float(rng.lognormal(mean=mu, sigma=sigma))


def simulate_training_program_mc(
    program: TrainingProgram,
    r_adapt=None,
    cohort: Optional[str] = None,
    athlete: Optional[Any] = None,
    initial_state: Optional[Dict[str, float]] = None,
    n_samples: int = 100,
    seed: int = 42,
    steps_per_day: int = 1,
    cv_spec: Optional[Dict[str, float]] = None,
    baseline_cv_spec: Optional[Dict[str, float]] = None,
    measurement_cv_spec: Optional[Dict[str, float]] = None,
) -> Dict[str, Any]:
    """Run nominal simulation plus ``n_samples`` Monte Carlo draws over model parameter
    uncertainty in ``models/adaptation.ant``.

    Optionally propagates ``baseline_cv_spec`` (uncertainty in ``initial_state`` when
    baseline is noisy or only known at the stratum level) and ``measurement_cv_spec``
    (assay / day-to-day observation noise on predicted fold changes).

    Returns the nominal result dict augmented with ``mc_fold_ci`` mapping each tracked
    readout key to ``{"mean", "median", "std", "ci95_lo", "ci95_hi", "ci68_lo", "ci68_hi", "samples"}``.
    """
    if r_adapt is None:
        r_adapt = load_adaptation_model()

    # 1. Run nominal point-estimate simulation
    nominal = simulate_training_program(
        program,
        r_adapt=r_adapt,
        cohort=cohort,
        athlete=athlete,
        initial_state=initial_state,
        steps_per_day=steps_per_day,
    )

    # Record nominal default kinetic parameters once
    _reset_roadrunner_pristine(r_adapt)
    param_keys = ["k_vo2_syn", "k_vo2_stretch", "k_vo2_decay", "f_muscle_FFM"]
    for seg in SEGMENTS:
        param_keys.extend([
            f"M_{seg}_alpha_slow",
                        *_tissue_keys(seg),
            f"M_{seg}_k_cap_syn",
            f"M_{seg}_k_cap_decay",
            f"M_{seg}_k_neural_syn",
            f"M_{seg}_k_neural_decay",
            f"M_{seg}_k_aero_neural",
        ])
    base_defaults = {k: float(r_adapt[k]) for k in param_keys}

    # Don't overwrite alpha_slow if caller explicitly passed it in initial_state
    caller_sets_alpha = bool(
        initial_state and any(k.endswith("_alpha_slow") for k in initial_state)
    )

    rng = np.random.default_rng(seed)
    tracked_keys = list(nominal["fold_changes"].keys())
    n_phases = len(nominal["phase_snapshots"])
    samples_matrix: Dict[str, List[float]] = {k: [] for k in tracked_keys}
    phase_samples: List[Dict[str, List[float]]] = [
        {k: [] for k in tracked_keys} for _ in range(n_phases)
    ]
    init_snap = nominal["initial_state"]

    for _ in range(n_samples):
        p_draw = sample_adaptation_parameter_overrides(
            rng,
            base_defaults=base_defaults,
            cv_spec=cv_spec,
            sample_alpha_slow=not caller_sets_alpha,
        )
        merged_overrides = dict(p_draw)
        if initial_state:
            init_draw_ovr = dict(initial_state)
            if baseline_cv_spec:
                # Group-level multipliers keep coupled basal/current pairs coherent
                grp_mults = {
                    grp: _lognormal_multiplier(rng, float(cv))
                    for grp, cv in baseline_cv_spec.items()
                }
                for k, val in init_draw_ovr.items():
                    if k in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults[k]
                    elif "VO2_max" in k and "VO2_max" in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults["VO2_max"]
                    elif "V_mito" in k and "V_mito" in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults["V_mito"]
                    elif "A_CSA" in k and "A_CSA" in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults["A_CSA"]
                    elif "Cap_ratio" in k and "Cap_ratio" in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults["Cap_ratio"]
                    elif "Neural_drive" in k and "Neural_drive" in grp_mults:
                        init_draw_ovr[k] = float(val) * grp_mults["Neural_drive"]
            merged_overrides.update(init_draw_ovr)

        sim_draw = simulate_training_program(
            program,
            r_adapt=r_adapt,
            cohort=cohort,
            athlete=athlete,
            initial_state=merged_overrides,
            steps_per_day=steps_per_day,
        )
        init_draw = sim_draw["initial_state"]
        for k in tracked_keys:
            fold_val = float(sim_draw["fold_changes"][k])
            if measurement_cv_spec and k in measurement_cv_spec:
                # Fold change = Post / Pre; both Pre and Post carry independent assay noise (~sqrt(2) * CV)
                fold_val *= _lognormal_multiplier(rng, float(measurement_cv_spec[k]) * float(np.sqrt(2.0)))
            samples_matrix[k].append(fold_val)
            base_v = max(float(init_draw.get(k, init_snap.get(k, 1.0))), 1e-9)
            for p_idx in range(n_phases):
                p_fold = float(sim_draw["phase_snapshots"][p_idx][k]) / base_v
                if measurement_cv_spec and k in measurement_cv_spec:
                    p_fold *= _lognormal_multiplier(rng, float(measurement_cv_spec[k]) * float(np.sqrt(2.0)))
                phase_samples[p_idx][k].append(p_fold)

    mc_fold_ci: Dict[str, Dict[str, Any]] = {}
    for k in tracked_keys:
        arr = np.array(samples_matrix[k], dtype=float)
        mc_fold_ci[k] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0,
            "ci95_lo": float(np.percentile(arr, 2.5)),
            "ci95_hi": float(np.percentile(arr, 97.5)),
            "ci68_lo": float(np.percentile(arr, 16.0)),
            "ci68_hi": float(np.percentile(arr, 84.0)),
            "samples": arr.tolist(),
        }

    mc_phase_fold_ci: List[Dict[str, Dict[str, Any]]] = []
    for p_idx in range(n_phases):
        p_ci: Dict[str, Dict[str, Any]] = {}
        for k in tracked_keys:
            arr_p = np.array(phase_samples[p_idx][k], dtype=float)
            p_ci[k] = {
                "mean": float(np.mean(arr_p)),
                "median": float(np.median(arr_p)),
                "std": float(np.std(arr_p, ddof=1)) if len(arr_p) > 1 else 0.0,
                "ci95_lo": float(np.percentile(arr_p, 2.5)),
                "ci95_hi": float(np.percentile(arr_p, 97.5)),
                "ci68_lo": float(np.percentile(arr_p, 16.0)),
                "ci68_hi": float(np.percentile(arr_p, 84.0)),
                "samples": arr_p.tolist(),
            }
        mc_phase_fold_ci.append(p_ci)

    nominal["mc_fold_ci"] = mc_fold_ci
    nominal["mc_phase_fold_ci"] = mc_phase_fold_ci
    return nominal


def apply_adaptation_to_metabolic_model(
    adaptation_state: Dict[str, Any],
    r_fast=None,
):
    """Apply an adapted state (from ``simulate_training_program``) to ``models/main.ant``.

    Transfers whole-muscle or paired ``V_mito_scale`` and ``A_CSA`` (so ``N_mito``
    reflects ``V_mito / A_CSA`` including hypertrophy dilution and ``EffectiveMaxPower``
    reflects myofibrillar CSA), updates the whole-body reference muscle ``M``, and
    updates central ``VO2_max_cap``.
    """
    state = adaptation_state.get("final_state", adaptation_state)
    if r_fast is None:
        r_fast = load_global_model()
    else:
        r_fast.resetAll()

    r_fast.athlete_mito_scale = 1.0
    r_fast.VO2_max_cap = float(state["VO2_max_cap"])
    if "SV_scale" in state:
        r_fast.H_SV_scale = float(state["SV_scale"])
    if "BV_scale" in state:
        r_fast.BV_scale = float(state["BV_scale"])

    # Update each of the 4 segment muscles
    weights = {"legs": 0.48, "lower_back": 0.22, "upper_back": 0.18, "arms": 0.12}
    for pool in MUSCLE_POOLS:
        for source, target in (("V_mito", "V_mito_scale"), ("A_CSA", "A_CSA")):
            total = 0.0
            for seg, weight in weights.items():
                value = float(state[f"M_{seg}_{pool}_{source}"])
                r_fast[f"M_{seg}_{pool}_{target}"] = value
                total += weight * value
            r_fast[f"M_{pool}_{target}"] = total
    for seg in SEGMENTS:
        key = f"M_{seg}_alpha_slow"
        if key in state:
            r_fast[key] = float(state[key])
        cap_key = f"M_{seg}_Cap_density"
        if cap_key in state:
            r_fast[cap_key] = float(state[cap_key])

    return r_fast


def apply_adaptation_to_athlete_profile(
    profile: "AthleteProfile",
    adaptation_state: Dict[str, Any],
) -> "AthleteProfile":
    """Return a new ``AthleteProfile`` (or dict) with segment strength multipliers scaled
    by each muscle's adapted myofibrillar cross-sectional area (``A_CSA_total``).
    """
    state = adaptation_state.get("final_state", adaptation_state)
    if isinstance(profile, dict):
        out = dict(profile)
        for seg in SEGMENTS:
            out[f"strength_{seg}"] = float(out.get(f"strength_{seg}", 1.0)) * float(state[f"M_{seg}_A_CSA_total"])
        return out  # type: ignore[return-value]
    return replace(
        profile,
        strength_legs=float(profile.strength_legs) * float(state["M_legs_A_CSA_total"]),
        strength_lower_back=float(profile.strength_lower_back) * float(state["M_lower_back_A_CSA_total"]),
        strength_upper_back=float(profile.strength_upper_back) * float(state["M_upper_back_A_CSA_total"]),
        strength_arms=float(profile.strength_arms) * float(state["M_arms_A_CSA_total"]),
    )


def _modality_ref_max_power_w(model, shares: Mapping[str, float]) -> float:
    """Compute whole-body power at which the limiting active segment hits EffectiveMaxPower."""
    limits = [
        float(model[f"M_{seg}_EffectiveMaxPower"]) / float(sh)
        for seg, sh in shares.items()
        if float(sh) > 0.05
    ]
    if not limits:
        return sum(float(model[f"M_{seg}_EffectiveMaxPower"]) for seg in SEGMENTS)
    return float(min(limits))


def _build_resistance_bout_steps(
    model,
    resistance_load: Mapping[str, float],
    resistance_sets_norm: Mapping[str, float],
) -> List[Tuple[float, float, Dict[str, float], float]]:
    """Translate heavy resistance loads/sets into slow, high-tension acute contractions in main.ant."""
    steps: List[Tuple[float, float, Dict[str, float], float]] = []
    zero_shares = {seg: 0.0 for seg in SEGMENTS}
    for seg in SEGMENTS:
        load = float(resistance_load.get(seg, 0.0))
        sets_norm = float(resistance_sets_norm.get(seg, 0.0))
        if load <= 0.0 or sets_norm <= 0.0:
            continue
        seg_max = float(model[f"M_{seg}_EffectiveMaxPower"])
        seg_shares = {s: (1.0 if s == seg else 0.0) for s in SEGMENTS}
        n_sets = max(1, int(round(6.0 * sets_norm)))
        pw = max(0.0, min(1.0, load)) * seg_max
        for i in range(n_sets):
            if i > 0:
                steps.append((0.0, 2.5, zero_shares, 0.0))
            steps.append((pw, 20.0 / 60.0, seg_shares, 0.05))
    return steps


def _build_acute_day_protocols(
    model,
    phase: TrainingPhase,
) -> List[Tuple[float, Tuple[Any, ...]]]:
    """Build weighted daily step protocols (summing to 1.0) for one acute TrainingPhase."""
    if phase.modality == "bed_rest":
        return [(1.0, BED_REST_STEPS)]

    shares = phase.modality_shares()
    share_sum = sum(shares.values())
    a_int = float(phase.aerobic_intensity)
    a_dur = float(phase.aerobic_duration_min or 0.0)
    if phase.work_sec is not None and phase.reps is not None:
        a_dur = phase.work_sec * phase.reps / 60.0
    a_swk = float(phase.aerobic_sessions_per_week or 0.0)
    has_power = phase.power_watts is not None and phase.power_watts > 0.0
    has_aero = (has_power or a_int > 0.0) and a_dur > 0.0 and a_swk > 0.0 and share_sum > 0.01

    aero_steps: List[Tuple[float, float, Dict[str, float], float]] = []
    f_aero = 0.0
    if has_aero:
        power_w = (
            float(phase.power_watts)
            if has_power
            else a_int * _modality_ref_max_power_w(model, shares)
        )
        # Dynamic aerobic ergometry operates near optimal concentric shortening velocity (~0.35 Vmax),
        # yielding low cross-bridge tension (Hill force-velocity) and high Fenn-effect ATP turnover.
        aero_steps = [
            (s.power_w, s.duration_min, shares, 0.35 if s.power_w > 0.0 else 0.0)
            for s in phase.session_steps(power_w)
        ]
        f_aero = min(1.0, max(0.0, a_swk / 7.0))

    res_steps = _build_resistance_bout_steps(
        model, phase.resistance_load, phase.resistance_sets_norm
    )
    f_res = (3.0 / 7.0) if res_steps else 0.0

    if not aero_steps and not res_steps:
        return [(1.0, HABITUAL_DAILY_STEPS)]

    zero_shares = {seg: 0.0 for seg in SEGMENTS}
    raw: List[Tuple[float, Tuple[Any, ...]]] = []
    if aero_steps and res_steps:
        f_both = f_aero * f_res
        f_a_only = f_aero * (1.0 - f_res)
        f_r_only = f_res * (1.0 - f_aero)
        f_rest = (1.0 - f_aero) * (1.0 - f_res)
        if f_both > 1e-9:
            raw.append((f_both, (*HABITUAL_DAILY_STEPS, *aero_steps, (0.0, 180.0, zero_shares), *res_steps)))
        if f_a_only > 1e-9:
            raw.append((f_a_only, (*HABITUAL_DAILY_STEPS, *aero_steps)))
        if f_r_only > 1e-9:
            raw.append((f_r_only, (*HABITUAL_DAILY_STEPS, *res_steps)))
        if f_rest > 1e-9:
            raw.append((f_rest, HABITUAL_DAILY_STEPS))
    elif aero_steps:
        raw.append((f_aero, (*HABITUAL_DAILY_STEPS, *aero_steps)))
        if 1.0 - f_aero > 1e-9:
            raw.append((1.0 - f_aero, HABITUAL_DAILY_STEPS))
    else:
        raw.append((f_res, (*HABITUAL_DAILY_STEPS, *res_steps)))
        if 1.0 - f_res > 1e-9:
            raw.append((1.0 - f_res, HABITUAL_DAILY_STEPS))
    return raw


def simulate_acute_training_program(
    program: TrainingProgram,
    model=None,
    *,
    initial_state: Optional[Mapping[str, float]] = None,
    chunk_days: float = 7.0,
    measure_vo2max: bool = True,
    use_fick: bool = True,
    vo2max_shares: Optional[Mapping[str, float]] = None,
    fio2_mod: float = 1.0,
    t_core_c: float = 37.0,
    t_muscle_c: float = 37.0,
    body_mass_kg: Optional[float] = None,
) -> Dict[str, Any]:
    """Run a multi-phase ``TrainingProgram`` directly in ``models/main.ant`` (zero ``adaptation.ant``).

    Drives live cellular mitochondrial turnover (``V_mito``), myofibrillar CSA turnover
    (``A_CSA`` via mechanotransduction ``S_cell_mtor``), and intrinsic quality (``Q_mito``)
    through ``simulate_acute_turnover`` across endurance, interval, heavy resistance,
    habitual detraining (``modality="rest"``), and continuous unloading (``modality="bed_rest"``)
    phases, and optionally evaluates emergent maximal oxygen uptake via ``measure_acute_vo2max``
    at baseline and after each phase.
    """
    if chunk_days <= 0.0:
        raise ValueError("`chunk_days` must be positive")

    r = load_global_model() if model is None else model

    eval_shares: Mapping[str, float] = vo2max_shares or MODALITY_SHARES["rowing"]
    if vo2max_shares is None:
        for ph in program.phases:
            sh = ph.modality_shares()
            if sum(sh.values()) > 0.01:
                eval_shares = sh
                break

    # Initialize baseline snapshot from main.ant
    init_res = simulate_acute_turnover(
        model=r,
        days=0.0,
        day_protocols=[(1.0, BED_REST_STEPS)],
        initial_state=initial_state,
    )
    cur_state: Dict[str, float] = dict(init_res["final_state"])
    if initial_state:
        for k, v in initial_state.items():
            if k not in cur_state:
                cur_state[k] = float(v)

    def _attach_vo2(snap: Dict[str, float]) -> Dict[str, Any]:
        out: Dict[str, Any] = dict(snap)
        if measure_vo2max:
            vm = measure_acute_vo2max(
                model=r,
                shares=eval_shares,
                state=snap,
                fio2_mod=fio2_mod,
                t_core_c=t_core_c,
                t_muscle_c=t_muscle_c,
                use_fick=use_fick,
                body_mass_kg=body_mass_kg,
            )
            out["VO2_max_l_min"] = float(vm["vo2_max_l_min"])
            if vm["vo2_max_rel_ml_kg_min"] is not None:
                out["VO2_max_rel_ml_kg_min"] = float(vm["vo2_max_rel_ml_kg_min"])
            out["demand_to_supply_ratio"] = float(vm["demand_to_supply_ratio"])
            out["bottleneck"] = str(vm["bottleneck"])
            out["hr_peak_bpm"] = float(vm["hr_peak_bpm"])
        return out

    init_snap = _attach_vo2(cur_state)
    phase_snapshots: List[Dict[str, Any]] = []
    t_days = 0.0

    for phase in program.phases:
        days = float(phase.duration_days)
        for seg in SEGMENTS:
            cur_state[f"M_{seg}_antioxidant_supp"] = float(phase.antioxidant_supp)

        if days > 0.0:
            needs_overload = (
                phase.progressive_overload
                and phase.modality != "bed_rest"
                and phase.power_watts is None
                and (
                    (phase.aerobic_intensity > 0.0 and phase.aerobic_sessions_per_week > 0.0)
                    or bool(phase.resistance_load)
                )
            )
            if needs_overload:
                rem = days
                while rem > 1e-9:
                    dt = min(float(chunk_days), rem)
                    # Synchronize r to cur_state so EffectiveMaxPower reflects adapted CSA
                    simulate_acute_turnover(
                        model=r, days=0.0, day_protocols=[(1.0, BED_REST_STEPS)], initial_state=cur_state
                    )
                    day_protos = _build_acute_day_protocols(r, phase)
                    step_res = simulate_acute_turnover(
                        model=r,
                        days=dt,
                        day_protocols=day_protos,
                        chunk_days=dt,
                        initial_state=cur_state,
                    )
                    cur_state.update(step_res["final_state"])
                    rem -= dt
            else:
                simulate_acute_turnover(
                    model=r, days=0.0, day_protocols=[(1.0, BED_REST_STEPS)], initial_state=cur_state
                )
                day_protos = _build_acute_day_protocols(r, phase)
                step_res = simulate_acute_turnover(
                    model=r,
                    days=days,
                    day_protocols=day_protos,
                    chunk_days=chunk_days,
                    initial_state=cur_state,
                )
                cur_state.update(step_res["final_state"])
            t_days += days

        psnap = _attach_vo2(cur_state)
        psnap["phase_name"] = phase.name
        psnap["time_days"] = t_days
        psnap["time_weeks"] = t_days / 7.0
        phase_snapshots.append(psnap)

    final_snap = phase_snapshots[-1] if phase_snapshots else init_snap
    fold_changes: Dict[str, float] = {}
    for k, v_fin in final_snap.items():
        v_init = init_snap.get(k)
        if isinstance(v_fin, (int, float)) and isinstance(v_init, (int, float)) and v_init > 1e-9:
            fold_changes[k] = float(v_fin) / float(v_init)

    return {
        "program_name": program.name,
        "initial_state": init_snap,
        "final_state": final_snap,
        "fold_changes": fold_changes,
        "phase_snapshots": phase_snapshots,
        "duration_days": t_days,
        "duration_weeks": t_days / 7.0,
    }
