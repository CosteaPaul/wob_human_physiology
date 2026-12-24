"""Multi-week Training Program encoder & unified ``main.ant`` simulation bridge.

Connects a structured ``TrainingProgram`` (endurance modality, frequency, session
duration, intensity, progressive overload, and per-muscle heavy resistance training)
directly to the mechanistic Antimony ODE model ``models/main.ant`` via SBML Events
(``wob_physio.events``), and transfers the resulting adapted physiological state into
the MuJoCo ``AthleteProfile`` musculoskeletal twin (``utils/athlete_twin.py``).
"""

import concurrent.futures
from dataclasses import dataclass, field, replace
import json
import os
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Mapping, Optional, Sequence, Tuple
import numpy as np

from wob_physio.model import SEGMENTS, load_global_model, MUSCLE_POOLS
from wob_physio.acute import AcuteStep
from wob_physio.session import (
    BED_REST_STEPS,
    HABITUAL_DAILY_STEPS,
    integrate_session,
    load_session_model,
    measure_acute_vo2max,
    measure_sustainable_power,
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
    work_sec: Optional[float] = None
    rest_sec: Optional[float] = None
    reps: Optional[int] = None

    def __post_init__(self) -> None:
        if self.work_sec is None and self.rest_sec is None and self.reps is None:
            return
        if (self.work_sec is None or not np.isfinite(self.work_sec) or self.work_sec <= 0
                or self.rest_sec is None or not np.isfinite(self.rest_sec) or self.rest_sec < 0
                or type(self.reps) is not int or self.reps < 1):
            raise ValueError("Intervals require positive work_sec, nonnegative rest_sec and integer reps >= 1")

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
                work_sec=p.get("work_sec"),
                rest_sec=p.get("rest_sec"),
                reps=p.get("reps"),
            )
            for i, p in enumerate(spec.get("phases", []))
        ]
        return cls(name=str(spec.get("name", "Training Program")), phases=phases)


def _translate_legacy_init_to_main(
    resolved_init: Mapping[str, float],
    program: TrainingProgram,
) -> Dict[str, float]:
    """Translate cohort/athlete/legacy initial_state keys into physical ``main.ant`` states."""
    out: Dict[str, float] = {}
    # Apply phase-level systemic boundary conditions from the first phase if uniform
    if program.phases:
        ph0 = program.phases[0]
        if float(ph0.antioxidant_supp) > 0.0:
            for seg in SEGMENTS:
                out[f"M_{seg}_antioxidant_supp"] = float(ph0.antioxidant_supp)
        if abs(float(ph0.energy_intake_delta_kcal)) > 1e-6:
            out["energy_intake_delta_kcal"] = float(ph0.energy_intake_delta_kcal)

    if not resolved_init:
        return out

    # Direct physical keys pass straight through; legacy scale keys convert to physical units
    if "SV_scale" in resolved_init and "H_SV_max_mL" not in resolved_init:
        sv_sc = float(resolved_init["SV_scale"])
        out["H_SV_max_mL"] = 110.0 * sv_sc
        out["B_PV_scale"] = float(np.clip(1.0 + 0.50 * (sv_sc - 1.0), 0.85, 1.35))
        out["B_RBCV_scale"] = float(np.clip(1.0 + 0.42 * (sv_sc - 1.0), 0.85, 1.30))
    elif "VO2_max_scale" in resolved_init and "H_SV_max_mL" not in resolved_init:
        v_sc = float(resolved_init["VO2_max_scale"])
        out["H_SV_max_mL"] = 110.0 * float(np.clip(v_sc ** 0.88, 0.55, 2.15))
        out["B_PV_scale"] = float(np.clip(1.0 + 0.50 * (v_sc - 1.0), 0.85, 1.35))
        out["B_RBCV_scale"] = float(np.clip(1.0 + 0.42 * (v_sc - 1.0), 0.85, 1.30))
    if "HR_rest" in resolved_init and "H_HR_rest" not in resolved_init:
        out["H_HR_rest"] = float(resolved_init["HR_rest"])
    if "FFM_0_kg" in resolved_init and "FFM_kg" not in resolved_init:
        out["FFM_kg"] = float(resolved_init["FFM_0_kg"])
    if "Fat_Mass_kg" in resolved_init:
        out["Fat_Mass_kg"] = float(resolved_init["Fat_Mass_kg"])
    if "antioxidant_supp" in resolved_init:
        for seg in SEGMENTS:
            out[f"M_{seg}_antioxidant_supp"] = float(resolved_init["antioxidant_supp"])

    for seg in SEGMENTS:
        if f"M_{seg}_alpha_slow" in resolved_init:
            out[f"M_{seg}_alpha_slow"] = float(resolved_init[f"M_{seg}_alpha_slow"])
        if f"M_{seg}_Cap_ratio" in resolved_init and f"M_{seg}_Cap_per_fiber" not in resolved_init:
            out[f"M_{seg}_Cap_per_fiber"] = 1.90 * float(resolved_init[f"M_{seg}_Cap_ratio"])
        if f"M_{seg}_Neural_drive" in resolved_init:
            out[f"M_{seg}_Neural_drive"] = float(resolved_init[f"M_{seg}_Neural_drive"])
        for pool in MUSCLE_POOLS:
            v_ref = 274.5 if pool == "Slow" else 112.5
            vm_k = f"M_{seg}_{pool}_V_mito"
            csa_k = f"M_{seg}_{pool}_A_CSA"
            if vm_k in resolved_init and f"M_{seg}_{pool}_V_mito_um2" not in resolved_init:
                out[f"M_{seg}_{pool}_V_mito_um2"] = v_ref * float(resolved_init[vm_k])
            if csa_k in resolved_init and f"M_{seg}_{pool}_Fiber_CSA_um2" not in resolved_init:
                out[f"M_{seg}_{pool}_Fiber_CSA_um2"] = 4500.0 * float(resolved_init[csa_k])

    # Pass through any native main.ant physical keys & turnover rate overrides
    _LEGACY_ONLY = {
        "VO2_max_scale", "VO2_max_basal", "SV_scale", "SV_scale_basal", "HR_rest",
        "FFM_0_kg", "antioxidant_supp",
    }
    for k, v in resolved_init.items():
        if k in _LEGACY_ONLY or k.endswith(("_V_mito", "_V_mito_basal", "_A_CSA", "_A_CSA_basal", "_Cap_ratio", "_Cap_basal")):
            continue
        out[k] = float(v)
    return out


def _augment_main_state_compat(
    raw: Mapping[str, float],
    *,
    vo2_l_min: float,
    sust_p_w: float,
    base_p_w: float,
    base_ffm_kg: float,
    eval_shares: Mapping[str, float],
) -> Dict[str, float]:
    """Attach backward-compatible derived keys alongside physical ``main.ant`` readouts."""
    st: Dict[str, float] = {k: float(v) for k, v in raw.items() if isinstance(v, (int, float, np.floating))}
    st["VO2_max_cap"] = float(vo2_l_min)
    st["VO2_max_scale"] = float(vo2_l_min) / 3.2
    bm = float(st.get("Body_Mass_kg", 75.0))
    st["VO2_max_rel"] = 1000.0 * float(vo2_l_min) / max(30.0, bm)
    st["SV_scale"] = float(st.get("H_SV_max_mL", 110.0)) / 110.0
    st["HR_rest"] = float(st.get("H_HR_rest", 60.0))
    st["Maintained_Power_W"] = float(sust_p_w)
    st["Maintained_Power_scale"] = float(sust_p_w) / max(1.0, float(base_p_w))
    st["Sleep_duration_rel"] = float(st.get("Sleep_duration_h", 7.5)) / 7.5

    ffm = float(st.get("FFM_kg", base_ffm_kg))
    st["Delta_FFM_kg"] = ffm - float(base_ffm_kg)
    st["WholeBody_FFM_scale"] = ffm / max(1.0, float(base_ffm_kg))

    seg_w = {"legs": 0.56, "lower_back": 0.17, "upper_back": 0.16, "arms": 0.11}
    wb_csa = 0.0
    mod_vv = 0.0
    mod_vv_cs = 0.0
    sh_sum = max(1e-9, sum(float(eval_shares.get(s, 0.0)) for s in SEGMENTS))
    for seg in SEGMENTS:
        sv = float(st.get(f"M_{seg}_Slow_V_mito_um2", 274.5))
        fv = float(st.get(f"M_{seg}_Fast_V_mito_um2", 112.5))
        sc = float(st.get(f"M_{seg}_Slow_Fiber_CSA_um2", 4500.0))
        fc = float(st.get(f"M_{seg}_Fast_Fiber_CSA_um2", 4500.0))
        csa_tot = float(st.get(f"M_{seg}_Fiber_CSA_um2", 0.5 * (sc + fc))) / 4500.0
        vm_tot = float(st.get(f"M_{seg}_V_mito_um2", 0.5 * (sv + fv))) / 193.5
        vv = float(st.get(f"M_{seg}_Vv_mito_pct", 4.30)) / 4.30
        vv_cs = float(st.get(f"M_{seg}_Vv_mito_CS_pct", 4.30)) / 4.30
        cap_f = float(st.get(f"M_{seg}_Cap_per_fiber", 1.90))
        csa_um2 = max(500.0, float(st.get(f"M_{seg}_Fiber_CSA_um2", 4500.0)))
        s_1rm = float(st.get(f"M_{seg}_Strength_1RM_scale", csa_tot))
        alpha_s = float(st.get(f"M_{seg}_alpha_slow", 0.5))
        slow_area = (alpha_s * sc) / max(1.0, alpha_s * sc + (1.0 - alpha_s) * fc)

        st[f"M_{seg}_Slow_V_mito"] = sv / 274.5
        st[f"M_{seg}_Fast_V_mito"] = fv / 112.5
        st[f"M_{seg}_Slow_A_CSA"] = sc / 4500.0
        st[f"M_{seg}_Fast_A_CSA"] = fc / 4500.0
        st[f"M_{seg}_A_CSA_total"] = csa_tot
        st[f"M_{seg}_V_mito_total"] = vm_tot
        st[f"M_{seg}_slow_area_fraction"] = slow_area
        st[f"{seg}_Vv_mito"] = vv
        st[f"{seg}_Vv_mito_CS"] = vv_cs
        st[f"{seg}_Q_mito"] = float(st.get(f"M_{seg}_Slow_Q_mito", 1.0))
        st[f"M_{seg}_Cap_ratio"] = cap_f / 1.90
        st[f"M_{seg}_Cap_density"] = (cap_f / csa_um2) / (1.90 / 4500.0)
        st[f"{seg}_Strength_1RM"] = s_1rm
        st[f"{seg}_MaxPower"] = csa_tot
        st[f"{seg}_AeroCap"] = vv * csa_tot
        wb_csa += seg_w[seg] * csa_tot
        w_m = float(eval_shares.get(seg, 0.0)) / sh_sum
        mod_vv += w_m * vv
        mod_vv_cs += w_m * vv_cs

    st["WholeBody_Muscle_CSA_scale"] = wb_csa
    st["Total_MaxPower"] = wb_csa
    st["Modality_Vv_mito"] = mod_vv
    st["Modality_Vv_mito_CS"] = mod_vv_cs
    st["Modality_AeroCap"] = mod_vv * wb_csa
    return st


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
    base_metrics: Optional[Tuple[float, float]] = None,
    trace_keys: Optional[Sequence[str]] = None,
    trace_points: int = 0,
) -> Dict[str, Any]:
    """Simulate a ``TrainingProgram`` directly on ``models/main.ant`` via SBML Events.

    Compiles all endurance, interval, resistance, rest, and bed-rest phases into an
    ``EventSchedule`` and integrates ``models/main.ant`` continuously, then evaluates
    emergent VO2max and sustainable power directly from the acute tissue states.
    """
    from wob_physio.events import EventSchedule, simulate_event_schedule

    resolved_init = resolve_initial_state(
        cohort=cohort,
        athlete=athlete,
        overrides=initial_state,
        fitness_z=fitness_z,
    )
    main_init = _translate_legacy_init_to_main(resolved_init, program)

    # Identify evaluation modality shares from the first active movement phase
    eval_shares = dict(MODALITY_SHARES["rowing"])
    for ph in program.phases:
        sh = ph.modality_shares()
        if sum(sh.values()) > 0.01:
            eval_shares = sh
            break

    sched = EventSchedule.from_training_program(program)
    ev_res = simulate_event_schedule(
        sched,
        initial_state=main_init,
        use_fick=True,
        trace_keys=trace_keys,
        trace_points=trace_points,
    )

    m_eval = load_global_model()
    raw_init = ev_res["initial_state"]
    base_ffm = float(raw_init.get("FFM_kg", 60.0))
    if base_metrics is not None:
        base_vo2, base_p = float(base_metrics[0]), float(base_metrics[1])
    else:
        base_vo2 = float(measure_acute_vo2max(model=m_eval, shares=eval_shares, state=raw_init, use_fick=True)["vo2_max_l_min"])
        base_p = float(measure_sustainable_power(model=m_eval, shares=eval_shares, state=raw_init, use_fick=True)["sustainable_power_w"])

    init_snapshot = _augment_main_state_compat(
        raw_init, vo2_l_min=base_vo2, sust_p_w=base_p, base_p_w=base_p, base_ffm_kg=base_ffm, eval_shares=eval_shares
    )

    phase_snapshots: List[Dict[str, Any]] = []
    active_phases = [ph for ph in program.phases if ph.duration_days > 0]
    t_cum_days = 0.0
    if include_snapshots:
        for ph, raw_snap in zip(active_phases, ev_res["phase_snapshots"]):
            t_cum_days += float(ph.duration_days)
            v_ph = float(measure_acute_vo2max(model=m_eval, shares=eval_shares, state=raw_snap, use_fick=True)["vo2_max_l_min"])
            p_ph = float(measure_sustainable_power(model=m_eval, shares=eval_shares, state=raw_snap, use_fick=True)["sustainable_power_w"])
            snap = _augment_main_state_compat(
                raw_snap, vo2_l_min=v_ph, sust_p_w=p_ph, base_p_w=base_p, base_ffm_kg=base_ffm, eval_shares=eval_shares
            )
            snap["phase_name"] = ph.name
            snap["time_days"] = t_cum_days
            snap["time_weeks"] = t_cum_days / 7.0
            phase_snapshots.append(snap)
        final_state = dict(phase_snapshots[-1]) if phase_snapshots else dict(init_snapshot)
    else:
        raw_fin = ev_res["final_state"]
        v_fin = float(measure_acute_vo2max(model=m_eval, shares=eval_shares, state=raw_fin, use_fick=True)["vo2_max_l_min"])
        p_fin = float(measure_sustainable_power(model=m_eval, shares=eval_shares, state=raw_fin, use_fick=True)["sustainable_power_w"])
        final_state = _augment_main_state_compat(
            raw_fin, vo2_l_min=v_fin, sust_p_w=p_fin, base_p_w=base_p, base_ffm_kg=base_ffm, eval_shares=eval_shares
        )
        t_cum_days = sum(float(ph.duration_days) for ph in active_phases)

    keys_tuple = tuple(tracked_keys) if tracked_keys is not None else tuple(init_snapshot.keys())
    fold_changes: Dict[str, float] = {}
    for k in keys_tuple:
        if k in init_snapshot and k in final_state and isinstance(init_snapshot[k], (int, float)):
            fold_changes[k] = float(final_state[k]) / max(float(init_snapshot[k]), 1e-9)

    # Compact phase-boundary trajectory arrays for compatibility with plotting callers
    traj_snaps = [init_snapshot, *(phase_snapshots if phase_snapshots else [final_state])]
    t_arr = np.array([0.0] + [float(s.get("time_days", t_cum_days)) for s in traj_snaps[1:]], dtype=float)
    trajectory = {
        k: np.array([float(s.get(k, 0.0)) for s in traj_snaps], dtype=float)
        for k in keys_tuple
        if isinstance(init_snapshot.get(k, 0.0), (int, float))
    }

    out = {
        "program_name": program.name,
        "cohort": cohort or (_athlete_attr(athlete, "fitness_cohort") if athlete is not None else "untrained") or "untrained",
        "initial_state": init_snapshot,
        "time_days": t_arr,
        "time_weeks": t_arr / 7.0,
        "trajectory": trajectory,
        "final_state": final_state,
        "fold_changes": fold_changes,
        "phase_snapshots": phase_snapshots,
    }
    if "trace" in ev_res:
        out["trace"] = ev_res["trace"]
    return out


def _batch_program_worker(args):
    prog, fitness_z, initial_state, steps_per_day, tracked_keys, include_snapshots, base_metrics = args
    try:
        return simulate_training_program(
            prog,
            r_adapt=None,
            fitness_z=fitness_z,
            initial_state=initial_state,
            steps_per_day=steps_per_day,
            tracked_keys=tracked_keys,
            include_snapshots=include_snapshots,
            base_metrics=base_metrics,
        )
    except RuntimeError:
        return None


def simulate_programs_batch(
    programs: Sequence[TrainingProgram],
    *,
    fitness_z: Optional[float] = None,
    initial_state: Optional[Dict[str, float]] = None,
    initial_states: Optional[Sequence[Optional[Dict[str, float]]]] = None,
    steps_per_day: int = 1,
    tracked_keys: Optional[Sequence[str]] = None,
    include_snapshots: bool = False,
    r_adapt=None,
    workers: int = 0,
) -> List[Optional[Dict[str, Any]]]:
    """Evaluate a batch of ``TrainingProgram``s in parallel using the warm ``load_cached_roadrunner`` cache.

    Warms the on-disk/in-memory RoadRunner snapshot once before spawning workers and
    pre-computes shared baseline VO2max / sustainable-power metrics when all programs
    share the same initial state and evaluation modality. Pass ``initial_states``
    (same length as ``programs``) for Monte Carlo ensembles with per-draw overrides.
    """
    if not programs:
        return []
    if initial_states is not None and len(initial_states) != len(programs):
        raise ValueError("initial_states must match programs length")

    # Warm the shared RoadRunner snapshot cache once before fanning out across workers
    m_eval = load_global_model()

    # Pre-compute shared baseline (VO2max, sustainable_power) once for identical initial states
    base_metrics: Optional[Tuple[float, float]] = None
    if initial_states is None:
        first_shares = None
        for ph in programs[0].phases:
            sh = ph.modality_shares()
            if sum(sh.values()) > 0.01:
                first_shares = sh
                break
        if first_shares is not None:
            resolved_init = resolve_initial_state(overrides=initial_state, fitness_z=fitness_z)
            main_init = _translate_legacy_init_to_main(resolved_init, programs[0])
            from wob_physio.events import DEFAULT_EVENT_READOUTS, _apply_initial, _snapshot

            m_eval.resetAll()
            _apply_initial(m_eval, main_init, use_fick=True)
            raw_init = _snapshot(m_eval, DEFAULT_EVENT_READOUTS)
            base_vo2 = float(measure_acute_vo2max(model=m_eval, shares=first_shares, state=raw_init, use_fick=True)["vo2_max_l_min"])
            base_p = float(measure_sustainable_power(model=m_eval, shares=first_shares, state=raw_init, use_fick=True)["sustainable_power_w"])
            base_metrics = (base_vo2, base_p)

    per_init = list(initial_states) if initial_states is not None else [initial_state] * len(programs)
    n_workers = min(12, os.cpu_count() or 1) if workers == 0 else max(1, int(workers))
    if n_workers > 1 and r_adapt is None and len(programs) > 1:
        worker_args = [
            (p, fitness_z, init_s, steps_per_day, tracked_keys, include_snapshots, base_metrics)
            for p, init_s in zip(programs, per_init)
        ]
        with concurrent.futures.ProcessPoolExecutor(max_workers=min(n_workers, len(programs))) as pool:
            return list(pool.map(_batch_program_worker, worker_args))

    out: List[Optional[Dict[str, Any]]] = []
    for p, init_s in zip(programs, per_init):
        try:
            out.append(
                simulate_training_program(
                    p,
                    r_adapt=r_adapt,
                    fitness_z=fitness_z,
                    initial_state=init_s,
                    steps_per_day=steps_per_day,
                    tracked_keys=tracked_keys,
                    include_snapshots=include_snapshots,
                    base_metrics=base_metrics,
                )
            )
        except RuntimeError:
            out.append(None)
    return out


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
    base_defaults: Optional[Dict[str, float]] = None,
    cv_spec: Optional[Dict[str, float]] = None,
    sample_alpha_slow: bool = True,
) -> Dict[str, float]:
    """Draw one random set of ``models/main.ant`` turnover rate constants from log-normal
    priors centered on the nominal model parameters.
    """
    cvs = dict(ADAPTATION_PARAM_UNCERTAINTY_CV)
    if cv_spec:
        cvs.update(cv_spec)

    if base_defaults is None:
        r = load_global_model()
        base_defaults = {}
        for k in ("H_k_sv_syn_act_day", "H_k_sv_deg_day", "B_k_pv_syn_day", "B_k_rbc_crit_day"):
            try:
                base_defaults[k] = float(r[k])
            except Exception:
                pass
        for seg in SEGMENTS:
            for k in (f"M_{seg}_alpha_slow", f"M_{seg}_k_cap_syn_act_day", f"M_{seg}_k_cap_deg_day",
                      f"M_{seg}_k_neural_syn_act_day", f"M_{seg}_k_neural_deg_day"):
                try:
                    base_defaults[k] = float(r[k])
                except Exception:
                    pass
            for pool in MUSCLE_POOLS:
                for attr in ("k_mito_syn_act_day", "k_mito_deg_day", "k_csa_syn_act_day", "k_csa_deg_day"):
                    k = f"M_{seg}_{pool}_{attr}"
                    try:
                        base_defaults[k] = float(r[k])
                    except Exception:
                        pass

    def _lognormal_mult(cv: float) -> float:
        if cv <= 0.0:
            return 1.0
        sigma = float(np.sqrt(np.log(1.0 + cv * cv)))
        mu = -0.5 * sigma * sigma
        return float(rng.lognormal(mean=mu, sigma=sigma))

    m_mito_syn = _lognormal_mult(cvs["k_mito_syn"])
    m_mito_dec = _lognormal_mult(cvs["k_mito_decay"])
    m_csa_syn = _lognormal_mult(cvs["k_csa_syn"])
    m_csa_dec = _lognormal_mult(cvs["k_csa_decay"])
    m_cap_syn = _lognormal_mult(cvs["k_cap_syn"])
    m_cap_dec = _lognormal_mult(cvs["k_cap_decay"])
    m_neur_syn = _lognormal_mult(cvs["k_neural_syn"])
    m_neur_dec = _lognormal_mult(cvs["k_neural_decay"])
    m_vo2_syn = _lognormal_mult(cvs["k_vo2_syn"])
    m_vo2_dec = _lognormal_mult(cvs["k_vo2_decay"])

    sampled: Dict[str, float] = {}
    for k, mult in (
        ("H_k_sv_syn_act_day", m_vo2_syn),
        ("H_k_sv_deg_day", m_vo2_dec),
        ("B_k_pv_syn_day", m_vo2_syn),
        ("B_k_rbc_crit_day", m_vo2_syn),
    ):
        if k in base_defaults:
            sampled[k] = base_defaults[k] * mult

    for seg in SEGMENTS:
        for pool in MUSCLE_POOLS:
            for attr, mult in (
                ("k_mito_syn_act_day", m_mito_syn),
                ("k_mito_deg_day", m_mito_dec),
                ("k_csa_syn_act_day", m_csa_syn),
                ("k_csa_deg_day", m_csa_dec),
            ):
                k = f"M_{seg}_{pool}_{attr}"
                if k in base_defaults:
                    sampled[k] = base_defaults[k] * mult
        for attr, mult in (
            ("k_cap_syn_act_day", m_cap_syn),
            ("k_cap_deg_day", m_cap_dec),
            ("k_neural_syn_act_day", m_neur_syn),
            ("k_neural_deg_day", m_neur_dec),
        ):
            k = f"M_{seg}_{attr}"
            if k in base_defaults:
                sampled[k] = base_defaults[k] * mult
        if sample_alpha_slow and f"M_{seg}_alpha_slow" in base_defaults:
            base_a = base_defaults[f"M_{seg}_alpha_slow"]
            a_draw = rng.normal(loc=base_a, scale=base_a * cvs["alpha_slow"])
            sampled[f"M_{seg}_alpha_slow"] = float(np.clip(a_draw, 0.25, 0.80))

    return sampled


DEFAULT_MEASUREMENT_CV: Dict[str, float] = {
    "VO2_max_scale": 0.045,        # Day-to-day + metabolic cart VO2peak test-retest CV (~4.5%)
    "legs_Vv_mito": 0.14,          # Biopsy State 3 respiration / TEM MitoVD assay + sampling CV (~14%)
    "legs_Vv_mito_CS": 0.14,       # Citrate synthase activity proxy (1:1 with Vv_mito; CS-vs-TEM bias left explicit)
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
    # 1. Run nominal point-estimate simulation directly on main.ant
    nominal = simulate_training_program(
        program,
        cohort=cohort,
        athlete=athlete,
        initial_state=initial_state,
        steps_per_day=steps_per_day,
    )

    # Record nominal default turnover parameters from main.ant once
    r_base = load_global_model()
    base_defaults: Dict[str, float] = {}
    for k in ("H_k_sv_syn_act_day", "H_k_sv_deg_day", "B_k_pv_syn_day", "B_k_rbc_crit_day"):
        try:
            base_defaults[k] = float(r_base[k])
        except Exception:
            pass
    for seg in SEGMENTS:
        for k in (f"M_{seg}_alpha_slow", f"M_{seg}_k_cap_syn_act_day", f"M_{seg}_k_cap_deg_day",
                  f"M_{seg}_k_neural_syn_act_day", f"M_{seg}_k_neural_deg_day"):
            try:
                base_defaults[k] = float(r_base[k])
            except Exception:
                pass
        for pool in MUSCLE_POOLS:
            for attr in ("k_mito_syn_act_day", "k_mito_deg_day", "k_csa_syn_act_day", "k_csa_deg_day"):
                k = f"M_{seg}_{pool}_{attr}"
                try:
                    base_defaults[k] = float(r_base[k])
                except Exception:
                    pass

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
        r_fast.H_SV_max_mL = 110.0 * float(state["SV_scale"])
    if "BV_scale" in state:
        r_fast.BV_scale = float(state["BV_scale"])

    # Update each of the 4 segment muscles (converting adaptation.ant scales to physical um^2 & cap/fiber)
    weights = {"legs": 0.48, "lower_back": 0.22, "upper_back": 0.18, "arms": 0.12}
    for pool in MUSCLE_POOLS:
        v_ref = 274.5 if pool == "Slow" else 112.5
        for source, target, ref in (("V_mito", "V_mito_um2", v_ref), ("A_CSA", "Fiber_CSA_um2", 4500.0)):
            total = 0.0
            for seg, weight in weights.items():
                value = ref * float(state[f"M_{seg}_{pool}_{source}"])
                r_fast[f"M_{seg}_{pool}_{target}"] = value
                total += weight * value
            r_fast[f"M_{pool}_{target}"] = total
    for seg in SEGMENTS:
        key = f"M_{seg}_alpha_slow"
        if key in state:
            r_fast[key] = float(state[key])
        cap_key = f"M_{seg}_Cap_ratio"
        if cap_key in state:
            r_fast[f"M_{seg}_Cap_per_fiber"] = 1.90 * float(state[cap_key])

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
    cohort: Optional[str] = None,
    initial_state: Optional[Mapping[str, float]] = None,
    chunk_days: float = 3.5,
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
    (``A_CSA`` via mechanotransduction ``S_cell_mtor``), intrinsic quality (``Q_mito``),
    circulating plasma/erythrocyte blood volume (``B_PV_scale``, ``B_RBCV_scale``), and
    eccentric ventricular remodeling (``H_SV_scale``) through ``simulate_acute_turnover``
    across endurance, interval, heavy resistance, habitual detraining (``modality="rest"``),
    and continuous unloading (``modality="bed_rest"``) phases, and optionally evaluates
    emergent maximal oxygen uptake via ``measure_acute_vo2max`` at baseline and after each phase.
    """
    if chunk_days <= 0.0:
        raise ValueError("`chunk_days` must be positive")

    r = load_global_model() if model is None else model

    merged_init: Dict[str, float] = {}
    if cohort is not None:
        if cohort not in COHORT_BASELINES:
            raise ValueError(f"Unknown cohort {cohort!r}; expected one of {list(COHORT_BASELINES)}")
        preset = COHORT_BASELINES[cohort]
        v_sc = float(preset["VO2_max_scale"])
        pv0 = float(np.clip(1.0 + 0.50 * (v_sc - 1.0), 0.85, 1.35))
        rbc0 = float(np.clip(1.0 + 0.42 * (v_sc - 1.0), 0.85, 1.30))
        bv0 = 0.58 * pv0 + 0.42 * rbc0
        f_bv0 = max(0.40, (1.0 + 0.90 * (bv0 - 1.0)) / (1.0 + 0.15 * max(0.0, bv0 - 1.0)))
        merged_init["B_PV_scale"] = pv0
        merged_init["B_RBCV_scale"] = rbc0
        merged_init["H_SV_max_mL"] = 110.0 * float(np.clip((v_sc ** 0.92) / f_bv0, 0.55, 2.0))
        csa0 = float(preset["A_CSA"])
        vm0 = float(preset["V_mito"]) * csa0
        cap0 = float(preset["Cap_ratio"])
        q0 = float(preset.get("Q_mito", 1.0))
        for seg in SEGMENTS:
            merged_init[f"M_{seg}_Cap_per_fiber"] = 1.90 * cap0
            for pool in MUSCLE_POOLS:
                v_ref = 274.5 if pool == "Slow" else 112.5
                merged_init[f"M_{seg}_{pool}_V_mito_um2"] = v_ref * vm0
                merged_init[f"M_{seg}_{pool}_Fiber_CSA_um2"] = 4500.0 * csa0
                merged_init[f"M_{seg}_{pool}_Q_mito"] = q0
    if initial_state:
        for k, v in initial_state.items():
            merged_init[k] = float(v)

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
        initial_state=merged_init or None,
    )
    cur_state: Dict[str, float] = dict(init_res["final_state"])
    for k, v in merged_init.items():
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
            out["SV_max_ml"] = float(vm["sv_max_ml"])
            out["Q_max_l_min"] = float(vm["q_max_l_min"])
            out["HR_rest_bpm"] = float(vm["hr_rest_bpm"])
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
