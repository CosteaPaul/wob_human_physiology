"""Formalized 'event + power' schedules compiled into SBML Events on main.ant.

Eliminates dual-model (adaptation.ant <-> session.py) swapping: any continuous,
interval, rest, or multi-phase training program compiles once into SBML Events
and integrates continuously in a single stiff CVODE call.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Sequence, Tuple

import numpy as np

from wob_physio.acute import sample_biophysical_prior
from wob_physio.model import MUSCLE_POOLS, SEGMENTS, load_global_model

DEFAULT_EVENT_READOUTS: Tuple[str, ...] = (
    *(
        f"M_{seg}_{pool}_{attr}"
        for seg in SEGMENTS
        for pool in MUSCLE_POOLS
        for attr in ("V_mito_um2", "Fiber_CSA_um2", "Vv_mito_pct", "Q_mito")
    ),
    *(
        f"M_{seg}_{attr}"
        for seg in SEGMENTS
        for attr in (
            "alpha_slow",
            "V_mito_um2",
            "Fiber_CSA_um2",
            "Vv_mito_pct",
            "Vv_mito_CS_pct",
            "Cap_per_fiber",
            "Glycogen_mmol_kg_dw",
            "Neural_drive",
            "Strength_1RM_scale",
            "MyoPS_FSR_pct_h",
            "Muscle_collagen_FSR_pct_h",
        )
    ),
    *(
        f"T_{seg}_{attr}"
        for seg in SEGMENTS
        for attr in ("Tendon_stiffness_N_mm", "Tendon_CSA_mm2", "strain_pct", "Tendon_collagen_FSR_pct_h")
    ),
    *(
        f"B_{seg}_{attr}"
        for seg in SEGMENTS
        for attr in ("BMD_g_cm2", "Bone_damage", "strain_ue", "Bone_formation_rel", "Bone_resorption_rel")
    ),
    "L_Liver_Glycogen_g",
    "L_IGF1_rel",
    "L_T3_rel",
    "L_Hepcidin_rel",
    "L_Sex_Steroid_rel",
    "Max_Bone_Damage",
    "Max_Bone_Strain_ue",
    "Body_Glycogen_mmol_kg_dw",
    "Overtraining_load",
    "Systemic_Adaptation_Eff",
    "FFM_kg",
    "Fat_Mass_kg",
    "Body_Mass_kg",
    "BF_pct",
    "BMR_kcal_day",
    "Additive_Scope",
    "SusMS",
    "SusMS_chronic",
    "SusMS_ceiling",
    "TDEE_kcal_day",
    "B_PV_scale",
    "B_RBCV_scale",
    "B_BV_dyn",
    "B_Hb_ratio",
    "H_SV_max_mL",
    "H_SV_mL",
    "H_SV_rest_mL",
    "H_HR_rest",
    "H_adrenergic_fatigue",
    "Nocturnal_Repair_Heat",
    "SMR_rel",
    "HR_sleep",
    "Sleep_eff",
    "Sleep_duration_h",
)

# Default CV on structural turnover / remodeling rates in main.ant submodels
# (used when sampling undefined acute longitudinal uncertainty).
TURNOVER_PARAM_CV: Dict[str, float] = {
    "k_mito_syn_act_day": 0.25,
    "k_mito_deg_day": 0.15,
    "k_csa_syn_act_day": 0.25,
    "k_pv_syn_day": 0.20,
    "k_rbc_crit_day": 0.20,
    "k_sv_syn_act_day": 0.25,
}

# Default CV on undefined structural/systemic baseline & decay parameters in main.ant
# (intentionally exposed so PIT KS tests can reveal double-counting vs TURNOVER_PARAM_CV).
STRUCTURAL_PARAM_CV: Dict[str, float] = {
    "H_SV_base_mL": 0.12,
    "H_HR_max": 0.06,
    "Hb_conc": 0.08,
    "H_E_O2_active": 0.04,
    "B_f_pv0": 0.05,
    "f_sv_bedrest": 0.06,
    "f_mito_bedrest": 0.08,
    "k_sv_deg_day": 0.20,
    "k_pv_deg_day": 0.15,
    "k_rbc_deg_day": 0.15,
    "alpha_slow": 0.16,
    "Cap_per_fiber": 0.12,
    "k_etc_ros": 0.20,
    "k_cell_scav": 0.20,
}

# Habitual daily ambulatory + postural ADL blocks on non-bed-rest days:
#   30 min @ 60 W whole-body walking + 1.5 min brief daily lifting/stairs (ADL load)
#   so normal ambulatory life holds A_CSA ~ 1.0 without bed-rest atrophy.
_HABITUAL_DAY_POWER_W = 60.0
_HABITUAL_DAY_MIN = 30.0
_HABITUAL_ADL_LOAD = 0.80
_HABITUAL_ADL_MIN = 0.35
_HABITUAL_DAY_OFFSET_MIN = 480.0  # 08:00 local offset within each 24 h day
_SEG_MAX_POWER_W = {"legs": 216.0, "lower_back": 90.0, "upper_back": 81.0, "arms": 63.0}


def _structural_targets(model) -> Dict[str, Tuple[str, ...]]:
    """Map structural/systemic parameter groups to live SBML parameter IDs in main.ant."""
    ids = set(model.getGlobalParameterIds())
    out: Dict[str, Tuple[str, ...]] = {}
    for key, cands in (
        ("H_SV_base_mL", ("H_SV_ref_mL",)),
        ("H_HR_max", ("H_HR_max",)),
        ("Hb_conc", ("Hb_conc",)),
        ("H_E_O2_active", ("H_E_O2_active",)),
        ("B_f_pv0", ("B_f_pv0",)),
        ("f_sv_bedrest", ("H_f_sv_bedrest", "f_sv_bedrest")),
        ("k_sv_deg_day", ("H_k_sv_deg_day", "k_sv_deg_day")),
        ("k_pv_deg_day", ("B_k_pv_deg_day", "k_pv_deg_day")),
        ("k_rbc_deg_day", ("B_k_rbc_deg_day", "k_rbc_deg_day")),
    ):
        found = tuple(c for c in cands if c in ids)
        if found:
            out[key] = found
    for key in ("f_mito_bedrest", "k_etc_ros", "k_cell_scav"):
        targets = tuple(
            f"M_{seg}_{pool}_{key}"
            for seg in SEGMENTS
            for pool in MUSCLE_POOLS
            if f"M_{seg}_{pool}_{key}" in ids
        )
        if targets:
            out[key] = targets
    for key in ("alpha_slow", "Cap_per_fiber"):
        targets = tuple(
            f"M_{seg}_{key}"
            for seg in SEGMENTS
            if f"M_{seg}_{key}" in ids
        )
        if targets:
            out[key] = targets
    return out


def _turnover_targets(model) -> Dict[str, Tuple[str, ...]]:
    """Map turnover parameter groups to live SBML parameter IDs in main.ant."""
    ids = set(model.getGlobalParameterIds())
    out: Dict[str, Tuple[str, ...]] = {}
    for key in ("k_mito_syn_act_day", "k_mito_deg_day", "k_csa_syn_act_day"):
        targets = tuple(
            f"M_{seg}_{pool}_{key}"
            for seg in SEGMENTS
            for pool in MUSCLE_POOLS
            if f"M_{seg}_{pool}_{key}" in ids
        )
        if targets:
            out[key] = targets
    for key, cand in (
        ("k_pv_syn_day", ("B_k_pv_syn_day", "k_pv_syn_day")),
        ("k_rbc_crit_day", ("B_k_rbc_crit_day", "k_rbc_crit_day")),
        ("k_sv_syn_act_day", ("H_k_sv_syn_act_day", "k_sv_syn_act_day")),
    ):
        found = tuple(c for c in cand if c in ids)
        if found:
            out[key] = found
    return out


_VALID_SCALE_MODES = ("fixed", "aerobic", "strength")


@dataclass(frozen=True)
class PowerEvent:
    """Instantaneous change in prescribed segment mechanical powers (W) at ``time_min``.

    ``scale_mode`` controls whether non-zero powers are held fixed to baseline (``"fixed"``)
    or scaled live inside the SBML event as aerobic capacity (``"aerobic"``) or muscle CSA
    (``"strength"``) adapts (closed-loop progressive overload).
    """

    time_min: float
    powers: Dict[str, float] = field(default_factory=dict)
    scale_mode: str = "fixed"

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_min) or self.time_min < 0.0:
            raise ValueError(f"PowerEvent.time_min must be finite and >= 0, got {self.time_min}")
        if self.scale_mode not in _VALID_SCALE_MODES:
            raise ValueError(f"Unknown scale_mode {self.scale_mode!r}; expected one of {_VALID_SCALE_MODES}")
        for seg, val in self.powers.items():
            if seg not in SEGMENTS:
                raise ValueError(f"Unknown segment {seg!r}; expected one of {SEGMENTS}")
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Power for segment {seg!r} must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class RepeatingEvent:
    """Periodic power transition baked into 1 SBML timer event instead of N copies.

    At each trigger ``time >= next_t`` (while ``remaining > 0``), assigns ``powers``
    (optionally scaled live by ``scale_mode`` for closed-loop progressive overload)
    and advances ``next_t = next_t + period_min`` (and decrements ``remaining``).
    Keeps LLVM compile time O(1) even for 6–12 month daily schedules.
    """

    first_time_min: float
    period_min: float
    count: int
    powers: Dict[str, float] = field(default_factory=dict)
    scale_mode: str = "fixed"

    def __post_init__(self) -> None:
        if not np.isfinite(self.first_time_min) or self.first_time_min < 0.0:
            raise ValueError(f"RepeatingEvent.first_time_min must be finite and >= 0, got {self.first_time_min}")
        if not np.isfinite(self.period_min) or self.period_min <= 0.0:
            raise ValueError(f"RepeatingEvent.period_min must be positive, got {self.period_min}")
        if type(self.count) is not int or self.count < 1:
            raise ValueError(f"RepeatingEvent.count must be an integer >= 1, got {self.count}")
        if self.scale_mode not in _VALID_SCALE_MODES:
            raise ValueError(f"Unknown scale_mode {self.scale_mode!r}; expected one of {_VALID_SCALE_MODES}")
        for seg, val in self.powers.items():
            if seg not in SEGMENTS:
                raise ValueError(f"Unknown segment {seg!r}; expected one of {SEGMENTS}")
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Power for segment {seg!r} must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class EventSchedule:
    """Time-ordered sequence of ``PowerEvent`` and ``RepeatingEvent`` transitions over ``[0, duration_min]``."""

    duration_min: float
    events: Tuple[PowerEvent, ...]
    name: str = "Event Schedule"
    repeating_events: Tuple[RepeatingEvent, ...] = ()
    phase_end_min: Tuple[float, ...] = ()

    def __post_init__(self) -> None:
        if not np.isfinite(self.duration_min) or self.duration_min <= 0.0:
            raise ValueError(f"EventSchedule.duration_min must be positive, got {self.duration_min}")
        ordered = tuple(sorted(self.events, key=lambda e: e.time_min))
        object.__setattr__(self, "events", ordered)

    @property
    def duration_days(self) -> float:
        return self.duration_min / 1440.0

    def to_scaled_transitions(self) -> List[Tuple[float, Dict[str, float], str]]:
        """Return merged, sorted ``(time_min, full_segment_powers, scale_mode)`` transitions."""
        by_time: Dict[float, Tuple[Dict[str, float], str]] = {}
        for rev in self.repeating_events:
            for k in range(rev.count):
                t_key = round(float(rev.first_time_min) + k * float(rev.period_min), 6)
                if t_key >= self.duration_min:
                    break
                by_time[t_key] = ({seg: float(rev.powers.get(seg, 0.0)) for seg in SEGMENTS}, rev.scale_mode)
        for ev in self.events:
            t_key = round(float(ev.time_min), 6)
            if t_key >= self.duration_min:
                continue
            by_time[t_key] = ({seg: float(ev.powers.get(seg, 0.0)) for seg in SEGMENTS}, ev.scale_mode)
        return [(t, pm, sm) for t, (pm, sm) in sorted(by_time.items(), key=lambda item: item[0])]

    def to_transitions(self) -> List[Tuple[float, Dict[str, float]]]:
        """Return merged, sorted ``(time_min, full_segment_powers)`` transitions (expanding repeating timers)."""
        return [(t, pm) for t, pm, _ in self.to_scaled_transitions()]

    @classmethod
    def from_training_program(
        cls,
        program: Any,
        *,
        reference_power_w: Optional[float] = None,
        lead_in_min: float = 60.0,
        habitual_daily: bool = True,
    ) -> "EventSchedule":
        """Compile a ``TrainingProgram`` into an explicit ``EventSchedule``.

        Each aerobic phase emits real workout start/stop transitions spaced uniformly
        across its duration (preserving exact session frequency, bout/interval structure,
        and rest periods). When ``habitual_daily=True`` (default), non-``bed_rest`` phases
        also emit a lightweight daily ambulatory walking block (``60 W`` for ``30 min/day``
        whole-body, matching ``HABITUAL_DAILY_STEPS``) on days without an overlapping workout
        so baseline structural state sustains ~1.0x instead of drifting toward bed-rest.
        """
        from wob_physio.session import _WHOLE_BODY_SHARES

        events: List[PowerEvent] = []
        repeating: List[RepeatingEvent] = []
        phase_ends: List[float] = []
        t_cur = float(lead_in_min)
        zero = {seg: 0.0 for seg in SEGMENTS}
        hab_powers = {seg: _HABITUAL_DAY_POWER_W * float(_WHOLE_BODY_SHARES[seg]) for seg in SEGMENTS}
        adl_powers = {seg: _HABITUAL_ADL_LOAD * _SEG_MAX_POWER_W[seg] for seg in SEGMENTS}

        for ph in program.phases:
            phase_min = float(ph.duration_days) * 1440.0
            if phase_min <= 0.0:
                continue
            shares = ph.modality_shares()
            share_sum = sum(shares.values())
            a_swk = float(ph.aerobic_sessions_per_week or 0.0)
            a_dur = float(ph.aerobic_duration_min or 0.0)
            if ph.work_sec is not None and ph.reps is not None:
                a_dur = float(ph.work_sec) * int(ph.reps) / 60.0
            has_power = ph.power_watts is not None and ph.power_watts > 0.0
            a_int = float(ph.aerobic_intensity or 0.0)
            is_active = (has_power or a_int > 0.0) and a_dur > 0.0 and a_swk > 0.0 and share_sum > 0.01
            r_load = getattr(ph, "resistance_load", None) or {}
            r_sets = getattr(ph, "resistance_sets_norm", None) or {}
            has_resist = any(float(r_load.get(seg, 0.0)) > 0.0 and float(r_sets.get(seg, 0.0)) > 0.0 for seg in SEGMENTS)
            is_bed_rest = str(getattr(ph, "modality", "")).lower() == "bed_rest"

            busy_windows: List[Tuple[float, float]] = []

            if not is_active and not has_resist:
                events.append(PowerEvent(t_cur, dict(zero)))
            if has_resist:
                # Heavy-resistance sets: 3 sessions/wk of N_sets x 30 s high-tension contractions with 2.5 min rest
                seg_max_w = {"legs": 216.0, "lower_back": 90.0, "upper_back": 81.0, "arms": 63.0}
                res_powers = {
                    seg: float(r_load.get(seg, 0.0)) * seg_max_w[seg]
                    if float(r_sets.get(seg, 0.0)) > 0.0
                    else 0.0
                    for seg in SEGMENTS
                }
                max_sets_norm = max((float(r_sets.get(seg, 0.0)) for seg in SEGMENTS), default=1.0)
                n_sets = max(1, min(12, int(round(4.0 * max_sets_norm))))
                n_sessions = max(1, int(round(3.0 * float(ph.weeks))))
                period_min = phase_min / n_sessions
                work_min = 0.5
                rest_min = 2.5
                res_mode = "strength" if bool(getattr(ph, "progressive_overload", True)) else "fixed"
                # Offset resistance sets by 240 min on concurrent phases so they don't collide with AM aerobic bouts
                res_base_offset = 240.0 if is_active else 0.0
                t_offset = res_base_offset
                for _ in range(n_sets):
                    if t_offset >= period_min:
                        break
                    if n_sessions >= 2:
                        repeating.append(RepeatingEvent(t_cur + t_offset, period_min, n_sessions, dict(res_powers), scale_mode=res_mode))
                        repeating.append(RepeatingEvent(t_cur + t_offset + work_min, period_min, n_sessions, dict(zero)))
                    else:
                        events.append(PowerEvent(t_cur + t_offset, dict(res_powers), scale_mode=res_mode))
                        events.append(PowerEvent(t_cur + t_offset + work_min, dict(zero)))
                    t_offset += work_min + rest_min
                for s_idx in range(n_sessions):
                    t_s = t_cur + s_idx * period_min + res_base_offset
                    busy_windows.append((t_s - 30.0, min(t_s + (t_offset - res_base_offset), t_cur + phase_min) + 60.0))
            if is_active:
                if has_power:
                    pw = float(ph.power_watts)
                elif reference_power_w is not None:
                    pw = a_int * float(reference_power_w)
                else:
                    # Modality reference power at baseline (cycling ~197 W, rowing ~250 W, running ~215 W)
                    ref_map = {"cycling": 197.0, "rowing": 250.0, "running": 215.0}
                    pw = a_int * ref_map.get(ph.modality, 200.0)

                norm_shares = {seg: float(shares.get(seg, 0.0)) / share_sum for seg in SEGMENTS}
                work_powers = {seg: pw * norm_shares[seg] for seg in SEGMENTS}

                aero_mode = "aerobic" if (bool(getattr(ph, "progressive_overload", False)) and not has_power) else "fixed"
                n_sessions = max(1, int(round(a_swk * float(ph.weeks))))
                period_min = phase_min / n_sessions
                if ph.work_sec is not None and ph.reps is not None:
                    steps = ph.session_steps(pw)
                    t_offset = 0.0
                    for st in steps:
                        if t_offset >= period_min:
                            break
                        if st.power_w > 0.0:
                            sp = {seg: float(st.power_w) * norm_shares[seg] for seg in SEGMENTS}
                            st_mode = aero_mode
                        else:
                            sp = dict(zero)
                            st_mode = "fixed"
                        if n_sessions >= 2:
                            repeating.append(RepeatingEvent(t_cur + t_offset, period_min, n_sessions, sp, scale_mode=st_mode))
                        else:
                            events.append(PowerEvent(t_cur + t_offset, sp, scale_mode=st_mode))
                        t_offset += float(st.duration_min)
                    t_end_off = min(t_offset, period_min)
                    if n_sessions >= 2:
                        repeating.append(RepeatingEvent(t_cur + t_end_off, period_min, n_sessions, dict(zero)))
                    else:
                        events.append(PowerEvent(t_cur + t_end_off, dict(zero)))
                    for s_idx in range(n_sessions):
                        t_s = t_cur + s_idx * period_min
                        busy_windows.append((t_s - 30.0, min(t_s + t_end_off, t_cur + phase_min) + 60.0))
                else:
                    # Compact repeating timer: 2 SBML events total regardless of n_sessions!
                    if a_dur < period_min:
                        repeating.append(RepeatingEvent(t_cur, period_min, n_sessions, dict(work_powers), scale_mode=aero_mode))
                        repeating.append(RepeatingEvent(t_cur + a_dur, period_min, n_sessions, dict(zero)))
                    else:
                        events.append(PowerEvent(t_cur, dict(work_powers), scale_mode=aero_mode))
                        events.append(PowerEvent(t_cur + phase_min, dict(zero)))
                    for s_idx in range(n_sessions):
                        t_s = t_cur + s_idx * period_min
                        busy_windows.append((t_s - 30.0, min(t_s + a_dur, t_cur + phase_min) + 60.0))

            if habitual_daily and not is_bed_rest:
                n_days = int(phase_min // 1440.0)
                if not is_active and n_days >= 1:
                    # Uniform daily walking + brief ADL lifting across rest/resistance phases
                    repeating.append(RepeatingEvent(t_cur + _HABITUAL_DAY_OFFSET_MIN, 1440.0, n_days, dict(hab_powers)))
                    repeating.append(RepeatingEvent(t_cur + _HABITUAL_DAY_OFFSET_MIN + _HABITUAL_DAY_MIN, 1440.0, n_days, dict(adl_powers)))
                    repeating.append(RepeatingEvent(t_cur + _HABITUAL_DAY_OFFSET_MIN + _HABITUAL_DAY_MIN + _HABITUAL_ADL_MIN, 1440.0, n_days, dict(zero)))
                else:
                    # Collect contiguous non-overlapping habitual days as runs of repeating timers
                    free_days: List[int] = []
                    for d_idx in range(n_days):
                        h_start = t_cur + d_idx * 1440.0 + _HABITUAL_DAY_OFFSET_MIN
                        h_end = h_start + _HABITUAL_DAY_MIN + _HABITUAL_ADL_MIN
                        if h_end >= t_cur + phase_min:
                            continue
                        if any(not (h_end <= b0 or h_start >= b1) for b0, b1 in busy_windows):
                            continue
                        free_days.append(d_idx)
                    if free_days:
                        run_start = run_prev = free_days[0]
                        for d_idx in free_days[1:] + [None]:
                            if d_idx is not None and d_idx == run_prev + 1:
                                run_prev = d_idx
                                continue
                            run_len = run_prev - run_start + 1
                            hs = t_cur + run_start * 1440.0 + _HABITUAL_DAY_OFFSET_MIN
                            if run_len >= 2:
                                repeating.append(RepeatingEvent(hs, 1440.0, run_len, dict(hab_powers)))
                                repeating.append(RepeatingEvent(hs + _HABITUAL_DAY_MIN, 1440.0, run_len, dict(adl_powers)))
                                repeating.append(RepeatingEvent(hs + _HABITUAL_DAY_MIN + _HABITUAL_ADL_MIN, 1440.0, run_len, dict(zero)))
                            else:
                                events.append(PowerEvent(hs, dict(hab_powers)))
                                events.append(PowerEvent(hs + _HABITUAL_DAY_MIN, dict(adl_powers)))
                                events.append(PowerEvent(hs + _HABITUAL_DAY_MIN + _HABITUAL_ADL_MIN, dict(zero)))
                            if d_idx is not None:
                                run_start = run_prev = d_idx

            t_cur += phase_min
            phase_ends.append(t_cur)

        return cls(
            duration_min=t_cur,
            events=tuple(events),
            repeating_events=tuple(repeating),
            phase_end_min=tuple(phase_ends),
            name=str(getattr(program, "name", "Training Program")),
        )


def compile_event_model(
    schedule: EventSchedule,
    *,
    rtol: float = 1e-4,
    atol: float = 1e-7,
    max_steps: int = 200_000,
    use_fick: bool = True,
):
    """Build a RoadRunner ``main.ant`` instance with ``schedule`` compiled into SBML Events.

    ``RepeatingEvent`` entries compile into compact self-rescheduling SBML timer events
    (keeping LLVM compile time O(1) per phase), while one-off ``PowerEvent`` entries compile
    directly as single triggers.
    """
    r = load_global_model()
    r["UseSegmentPowers"] = 1.0
    r["UseFickVO2max"] = 1.0 if use_fick else 0.0

    # Deduplicate one-off events by timestamp
    by_time: Dict[float, Tuple[Dict[str, float], str]] = {}
    for ev in schedule.events:
        t_key = round(float(ev.time_min), 6)
        if t_key < schedule.duration_min:
            by_time[t_key] = ({seg: float(ev.powers.get(seg, 0.0)) for seg in SEGMENTS}, ev.scale_mode)
    one_offs = sorted(by_time.items(), key=lambda item: item[0])
    repeats = [rev for rev in schedule.repeating_events if rev.first_time_min < schedule.duration_min]

    modes_used = {m for _, (_, m) in one_offs} | {rev.scale_mode for rev in repeats}
    if "aerobic" in modes_used or "strength" in modes_used:
        r.addParameter("__ev_vo2_0", float(r["eff_VO2_cap"]), False)
        for seg in SEGMENTS:
            r.addParameter(f"__ev_vmito_{seg}_0", float(r[f"M_{seg}_V_mito_um2"]), False)
            r.addParameter(f"__ev_csa_{seg}_0", float(r[f"M_{seg}_Fiber_CSA_um2"]), False)

    def _power_expr(seg: str, val: float, mode: str) -> str:
        if val <= 0.0 or mode == "fixed":
            return f"{val:.6f}"
        if mode == "aerobic":
            return f"{val:.6f} * pow((eff_VO2_cap / __ev_vo2_0) * (M_{seg}_V_mito_um2 / __ev_vmito_{seg}_0), 0.5)"
        if mode == "strength":
            return f"{val:.6f} * (M_{seg}_Fiber_CSA_um2 / __ev_csa_{seg}_0)"
        return f"{val:.6f}"

    total_ops = len(one_offs) + len(repeats)
    if total_ops > 0:
        op_idx = 0
        for i, rev in enumerate(repeats):
            op_idx += 1
            is_last_op = op_idx == total_ops
            t_param = f"__ev_t_{i}"
            c_param = f"__ev_rem_{i}"
            eid = f"rev_{i}"
            r.addParameter(t_param, float(rev.first_time_min), False)
            r.addParameter(c_param, float(rev.count), False)
            r.addEvent(eid, True, f"(time >= {t_param}) && ({c_param} > 0.5)", False)
            for seg in SEGMENTS:
                expr = _power_expr(seg, float(rev.powers.get(seg, 0.0)), rev.scale_mode)
                r.addEventAssignment(eid, f"P_{seg}", expr, False)
            r.addEventAssignment(eid, t_param, f"{t_param} + {float(rev.period_min):.6f}", False)
            r.addEventAssignment(eid, c_param, f"{c_param} - 1.0", is_last_op)

        for i, (t_ev, (powers, mode)) in enumerate(one_offs):
            op_idx += 1
            is_last_op = op_idx == total_ops
            eid = f"ev_{i}"
            r.addEvent(eid, True, f"time >= {t_ev:.6f}", False)
            seg_items = [(seg, float(powers.get(seg, 0.0))) for seg in SEGMENTS]
            for j, (seg, val) in enumerate(seg_items):
                regen = is_last_op and (j == len(seg_items) - 1)
                r.addEventAssignment(eid, f"P_{seg}", _power_expr(seg, val, mode), regen)

    r.setIntegrator("cvode")
    ig = r.getIntegrator()
    ig.setValue("stiff", True)
    ig.setValue("relative_tolerance", float(rtol))
    ig.setValue("absolute_tolerance", float(atol))
    ig.setValue("maximum_num_steps", int(max_steps))
    return r


def _snapshot(r, keys: Sequence[str]) -> Dict[str, float]:
    out: Dict[str, float] = {}
    for k in keys:
        try:
            out[k] = float(r[k])
        except Exception:
            continue
    return out


def _apply_initial(r, initial_state: Optional[Mapping[str, float]], use_fick: bool) -> None:
    r["UseSegmentPowers"] = 1.0
    r["UseFickVO2max"] = 1.0 if use_fick else 0.0
    r["GlobalPower"] = 0.0
    for seg in SEGMENTS:
        r[f"P_{seg}"] = 0.0
    if initial_state:
        for k, v in initial_state.items():
            try:
                r[k] = float(v)
            except Exception:
                continue
    # Anchor closed-loop progressive-overload reference denominators at t = 0
    if "__ev_vo2_0" in r.getGlobalParameterIds():
        r["__ev_vo2_0"] = max(0.3, float(r["eff_VO2_cap"]))
        for seg in SEGMENTS:
            r[f"__ev_vmito_{seg}_0"] = max(10.0, float(r[f"M_{seg}_V_mito_um2"]))
            r[f"__ev_csa_{seg}_0"] = max(500.0, float(r[f"M_{seg}_Fiber_CSA_um2"]))


def resolve_event_initial_state(
    *,
    cohort: Optional[str] = None,
    fitness_z: Optional[float] = None,
    overrides: Optional[Mapping[str, float]] = None,
) -> Dict[str, float]:
    """Map a cohort label or continuous ``fitness_z`` onto ``main.ant`` initial states."""
    from wob_physio.training import COHORT_BASELINES, fitness_z_to_adaptation_baseline

    if fitness_z is not None:
        cb = fitness_z_to_adaptation_baseline(float(fitness_z))
    elif cohort is not None:
        cb = COHORT_BASELINES.get(cohort, COHORT_BASELINES["untrained"])
    else:
        cb = {}

    init: Dict[str, float] = {}
    if "V_mito" in cb:
        v_scale = float(cb["V_mito"])
        for seg in SEGMENTS:
            init[f"M_{seg}_Slow_V_mito_um2"] = 274.5 * v_scale
            init[f"M_{seg}_Fast_V_mito_um2"] = 112.5 * v_scale
    if "A_CSA" in cb:
        a_scale = float(cb["A_CSA"])
        for seg in SEGMENTS:
            init[f"M_{seg}_Slow_Fiber_CSA_um2"] = 4500.0 * a_scale
            init[f"M_{seg}_Fast_Fiber_CSA_um2"] = 4500.0 * a_scale
    if "Cap_ratio" in cb:
        cap_scale = float(cb["Cap_ratio"])
        for seg in SEGMENTS:
            init[f"M_{seg}_Cap_per_fiber"] = 1.90 * cap_scale
    if "SV_scale" in cb:
        init["H_SV_max_mL"] = 110.0 * float(cb["SV_scale"])
    elif "VO2_max_scale" in cb:
        v_sc = float(cb["VO2_max_scale"])
        init["H_SV_max_mL"] = 110.0 * v_sc
        init["B_PV_scale"] = float(np.clip(1.0 + 0.50 * (v_sc - 1.0), 0.85, 1.35))
        init["B_RBCV_scale"] = float(np.clip(1.0 + 0.42 * (v_sc - 1.0), 0.85, 1.30))
    if "HR_rest" in cb:
        init["H_HR_rest"] = float(cb["HR_rest"])
    if overrides:
        for k, v in overrides.items():
            key = str(k)
            val = float(v)
            if key == "VO2_max_scale":
                init["H_SV_max_mL"] = 110.0 * val
                continue
            init[key] = val
            # Sync constitutive setpoints when explicit untrained physical baselines are overridden
            if cohort in (None, "untrained", "sedentary", "individual_reported"):
                if key == "H_SV_max_mL" and "H_SV_ref_mL" not in overrides:
                    init["H_SV_ref_mL"] = val
                elif key.endswith("_Cap_per_fiber") and f"{key}_ref" not in overrides:
                    init[f"{key}_ref"] = val
                elif key.endswith("_V_mito_um2"):
                    ref_k = key.replace("_V_mito_um2", "_V_mito_ref_um2")
                    if ref_k not in overrides:
                        init[ref_k] = val
                elif key.endswith("_Fiber_CSA_um2"):
                    ref_k = key.replace("_Fiber_CSA_um2", "_Fiber_CSA_ref_um2")
                    if ref_k not in overrides:
                        init[ref_k] = val
    return init


_BASE_EVENT_MODEL = None


def _get_base_event_model():
    global _BASE_EVENT_MODEL
    if _BASE_EVENT_MODEL is None:
        _BASE_EVENT_MODEL = load_global_model()
    return _BASE_EVENT_MODEL


def _simulate_piecewise(
    schedule: EventSchedule,
    *,
    initial_state: Optional[Mapping[str, float]],
    rtol: float,
    atol: float,
    max_steps: int,
    use_fick: bool,
    keys: Sequence[str],
    trace_keys: Optional[Sequence[str]] = None,
    trace_points: int = 0,
) -> Dict[str, Any]:
    """Zero-compile piecewise CVODE integration on the cached base ``main.ant`` model.

    Avoids the ~6–9 s LLVM JIT compilation cost of ``compile_event_model`` for single
    deterministic runs while matching its exact power-transition and progressive-overload
    semantics. When ``trace_keys`` and ``trace_points > 0`` are provided, also records a
    dense multi-organ trajectory (~``trace_points`` evenly spaced samples plus workout-end
    peaks) across the full schedule.
    """
    r = _get_base_event_model()
    r.resetAll()
    r.setIntegrator("cvode")
    ig = r.getIntegrator()
    ig.setValue("stiff", True)
    ig.setValue("relative_tolerance", float(rtol))
    ig.setValue("absolute_tolerance", float(atol))
    ig.setValue("maximum_num_steps", int(max_steps))

    _apply_initial(r, initial_state, use_fick=use_fick)
    vo2_0 = max(0.3, float(r["eff_VO2_cap"]))
    vmito_0 = {seg: max(10.0, float(r[f"M_{seg}_V_mito_um2"])) for seg in SEGMENTS}
    csa_0 = {seg: max(500.0, float(r[f"M_{seg}_Fiber_CSA_um2"])) for seg in SEGMENTS}

    init_snap = _snapshot(r, keys)
    transitions = schedule.to_scaled_transitions()
    t_total = float(schedule.duration_min)

    t_keys = tuple(trace_keys) if (trace_keys and trace_points > 0) else ()
    sample_times: List[float] = []
    if t_keys:
        grid = np.linspace(0.0, t_total, max(2, int(trace_points)))
        # Include workout-end timestamps (just before power drops to 0) so acute peaks are captured
        peak_times = [
            t_ev for t_ev, pmap, _ in transitions
            if 0.0 < t_ev < t_total and all(v <= 0.0 for v in pmap.values())
        ]
        merged = sorted(set(round(float(t), 4) for t in list(grid) + peak_times))
        sample_times = [t for t in merged if 0.0 <= t <= t_total]
    sample_idx = 0
    n_samples = len(sample_times)
    trace_t_min: List[float] = []
    trace_vals: Dict[str, List[float]] = {k: [] for k in t_keys}

    def _record_trace(t_now: float) -> None:
        if not t_keys:
            return
        trace_t_min.append(t_now)
        snap = _snapshot(r, t_keys)
        for k in t_keys:
            trace_vals[k].append(snap.get(k, float("nan")))

    if t_keys and sample_idx < n_samples and sample_times[0] <= 1e-9:
        _record_trace(0.0)
        sample_idx += 1

    def _apply_powers(pmap: Dict[str, float], mode: str) -> None:
        if mode == "aerobic":
            vo2_now = float(r["eff_VO2_cap"])
            for seg in SEGMENTS:
                val = pmap[seg]
                if val > 0.0:
                    scale = ((vo2_now / vo2_0) * (float(r[f"M_{seg}_V_mito_um2"]) / vmito_0[seg])) ** 0.5
                    r[f"P_{seg}"] = val * scale
                else:
                    r[f"P_{seg}"] = 0.0
        elif mode == "strength":
            for seg in SEGMENTS:
                val = pmap[seg]
                if val > 0.0:
                    r[f"P_{seg}"] = val * (float(r[f"M_{seg}_Fiber_CSA_um2"]) / csa_0[seg])
                else:
                    r[f"P_{seg}"] = 0.0
        else:
            for seg in SEGMENTS:
                r[f"P_{seg}"] = pmap[seg]

    t_cur = 0.0
    ev_idx = 0
    n_ev = len(transitions)

    def _advance_to(t_target: float) -> None:
        nonlocal t_cur, ev_idx, sample_idx
        while True:
            next_ev = transitions[ev_idx][0] if ev_idx < n_ev else float("inf")
            next_samp = sample_times[sample_idx] if sample_idx < n_samples else float("inf")
            t_next = min(next_ev, next_samp, t_target)
            if t_next > t_cur + 1e-9:
                r.simulate(t_cur, t_next, 2)
                t_cur = t_next
            # Record sample BEFORE dropping power to 0 at the same timestamp so workout peaks are preserved
            if sample_idx < n_samples and sample_times[sample_idx] <= t_cur + 1e-6:
                _record_trace(t_cur)
                sample_idx += 1
            if ev_idx < n_ev and transitions[ev_idx][0] <= t_cur + 1e-6:
                _, pmap, mode = transitions[ev_idx]
                _apply_powers(pmap, mode)
                ev_idx += 1
            if t_cur >= t_target - 1e-6 and (ev_idx >= n_ev or transitions[ev_idx][0] > t_target + 1e-6) and (sample_idx >= n_samples or sample_times[sample_idx] > t_target + 1e-6):
                break

    phase_snaps: List[Dict[str, float]] = []
    if schedule.phase_end_min and len(schedule.phase_end_min) > 1:
        for t_end in schedule.phase_end_min:
            t_target = min(float(t_end), t_total)
            _advance_to(t_target)
            phase_snaps.append(_snapshot(r, keys))
        if t_cur < t_total - 1e-9:
            _advance_to(t_total)
        final_snap = _snapshot(r, keys)
    else:
        _advance_to(t_total)
        final_snap = _snapshot(r, keys)
        phase_snaps.append(final_snap)

    folds = {
        k: (final_snap[k] / init_snap[k] if abs(init_snap[k]) > 1e-12 else float("nan"))
        for k in init_snap
        if k in final_snap
    }
    res: Dict[str, Any] = {
        "name": schedule.name,
        "duration_min": schedule.duration_min,
        "duration_days": schedule.duration_days,
        "initial_state": init_snap,
        "final_state": final_snap,
        "phase_snapshots": phase_snaps,
        "fold_changes": folds,
    }
    if t_keys:
        t_days = np.array(trace_t_min, dtype=float) / 1440.0
        trace_dict: Dict[str, Any] = {"time_days": t_days, "time_weeks": t_days / 7.0}
        for k in t_keys:
            trace_dict[k] = np.array(trace_vals[k], dtype=float)
        res["trace"] = trace_dict
    return res


def simulate_event_schedule(
    schedule: EventSchedule,
    *,
    initial_state: Optional[Mapping[str, float]] = None,
    model=None,
    rtol: float = 1e-4,
    atol: float = 1e-7,
    max_steps: int = 200_000,
    use_fick: bool = True,
    readouts: Optional[Sequence[str]] = None,
    measure_vo2max: bool = False,
    measure_sustained_power: bool = False,
    trace_keys: Optional[Sequence[str]] = None,
    trace_points: int = 0,
) -> Dict[str, Any]:
    """Run ``schedule`` continuously on ``main.ant`` in a single CVODE call (or per-phase)."""
    keys = tuple(readouts) if readouts is not None else DEFAULT_EVENT_READOUTS
    if model is None:
        return _simulate_piecewise(
            schedule,
            initial_state=initial_state,
            rtol=rtol,
            atol=atol,
            max_steps=max_steps,
            use_fick=use_fick,
            keys=keys,
            trace_keys=trace_keys,
            trace_points=trace_points,
        )
    r = model
    r.resetAll()
    _apply_initial(r, initial_state, use_fick=use_fick)
    init_snap = _snapshot(r, keys)
    phase_snaps: List[Dict[str, float]] = []
    if schedule.phase_end_min and len(schedule.phase_end_min) > 1:
        t_prev = 0.0
        for t_end in schedule.phase_end_min:
            t_target = min(float(t_end), float(schedule.duration_min))
            if t_target > t_prev:
                r.simulate(t_prev, t_target, 2)
                t_prev = t_target
            phase_snaps.append(_snapshot(r, keys))
        if t_prev < float(schedule.duration_min):
            r.simulate(t_prev, float(schedule.duration_min), 2)
        final_snap = _snapshot(r, keys)
    else:
        r.simulate(0.0, float(schedule.duration_min), 2)
        final_snap = _snapshot(r, keys)
        phase_snaps.append(final_snap)
    folds = {
        k: (final_snap[k] / init_snap[k] if abs(init_snap[k]) > 1e-12 else float("nan"))
        for k in init_snap
        if k in final_snap
    }
    return {
        "name": schedule.name,
        "duration_min": schedule.duration_min,
        "duration_days": schedule.duration_days,
        "initial_state": init_snap,
        "final_state": final_snap,
        "phase_snapshots": phase_snaps,
        "fold_changes": folds,
    }


def simulate_training_events(
    program: Any,
    *,
    cohort: Optional[str] = None,
    fitness_z: Optional[float] = None,
    initial_state: Optional[Mapping[str, float]] = None,
    reference_power_w: Optional[float] = None,
    habitual_daily: bool = True,
    measure_vo2max: bool = False,
    measure_sustained_power: bool = False,
    vo2_modality: str = "cycling",
    rtol: float = 1e-4,
    atol: float = 1e-7,
    max_steps: int = 200_000,
    use_fick: bool = True,
    readouts: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Compile ``program`` into an ``EventSchedule`` and integrate directly on ``main.ant``."""
    overrides = dict(initial_state) if initial_state else {}
    # Propagate phase-level antioxidant supplementation onto muscle.ant if set
    antiox = max((float(getattr(ph, "antioxidant_supp", 0.0) or 0.0) for ph in program.phases), default=0.0)
    if antiox > 0.0:
        for seg in SEGMENTS:
            overrides.setdefault(f"M_{seg}_antioxidant_supp", antiox)

    init = resolve_event_initial_state(cohort=cohort, fitness_z=fitness_z, overrides=overrides)
    sched = EventSchedule.from_training_program(
        program,
        reference_power_w=reference_power_w,
        habitual_daily=habitual_daily,
    )
    res = simulate_event_schedule(
        sched,
        initial_state=init,
        rtol=rtol,
        atol=atol,
        max_steps=max_steps,
        use_fick=use_fick,
        readouts=readouts,
    )
    if measure_vo2max or measure_sustained_power:
        from wob_physio.session import measure_acute_vo2max, measure_sustainable_power
        from wob_physio.training import MODALITY_SHARES

        shares = MODALITY_SHARES.get(vo2_modality, MODALITY_SHARES["cycling"])
        m_eval = load_global_model()
        if measure_vo2max:
            base_vo2 = float(
                measure_acute_vo2max(model=m_eval, shares=shares, state=res["initial_state"], use_fick=use_fick)["vo2_max_l_min"]
            )
            fin_vo2 = float(
                measure_acute_vo2max(model=m_eval, shares=shares, state=res["final_state"], use_fick=use_fick)["vo2_max_l_min"]
            )
            res["initial_state"]["VO2_max_cap"] = base_vo2
            res["final_state"]["VO2_max_cap"] = fin_vo2
            res["fold_changes"]["VO2_max_cap"] = fin_vo2 / base_vo2 if base_vo2 > 1e-12 else float("nan")
            for snap in res["phase_snapshots"]:
                snap["VO2_max_cap"] = float(
                    measure_acute_vo2max(model=m_eval, shares=shares, state=snap, use_fick=use_fick)["vo2_max_l_min"]
                )
        if measure_sustained_power:
            base_p = float(
                measure_sustainable_power(model=m_eval, shares=shares, state=res["initial_state"], use_fick=use_fick)["sustainable_power_w"]
            )
            fin_p = float(
                measure_sustainable_power(model=m_eval, shares=shares, state=res["final_state"], use_fick=use_fick)["sustainable_power_w"]
            )
            res["initial_state"]["Sustained_Power_W"] = base_p
            res["final_state"]["Sustained_Power_W"] = fin_p
            res["fold_changes"]["Sustained_Power_W"] = fin_p / base_p if base_p > 1e-12 else float("nan")
            for snap in res["phase_snapshots"]:
                snap["Sustained_Power_W"] = float(
                    measure_sustainable_power(model=m_eval, shares=shares, state=snap, use_fick=use_fick)["sustainable_power_w"]
                )
    return res


def simulate_event_schedule_mc(
    schedule: EventSchedule,
    *,
    n_samples: int = 64,
    seed: int = 42,
    cohort: Optional[str] = None,
    initial_state: Optional[Mapping[str, float]] = None,
    model=None,
    use_biophysical_prior: bool = True,
    use_structural_prior: bool = False,
    turnover_cv: Optional[Mapping[str, float]] = None,
    structural_cv: Optional[Mapping[str, float]] = None,
    baseline_cv: Optional[Mapping[str, float]] = None,
    measurement_cv: Optional[Mapping[str, float]] = None,
    measurement_cv_spec: Optional[Mapping[str, float]] = None,
    rtol: float = 1e-4,
    atol: float = 1e-7,
    max_steps: int = 200_000,
    use_fick: bool = True,
    readouts: Optional[Sequence[str]] = None,
    measure_vo2max: bool = False,
    measure_sustained_power: bool = False,
) -> Dict[str, Any]:
    """Run nominal + ``n_samples`` biophysical MC draws on a single compiled event model.

    Compiles SBML Events once and reuses the model across all draws, sampling:
      - acute biophysical parameters from ``wob_physio.acute.sample_biophysical_prior``
        when ``use_biophysical_prior=True``
      - structural/systemic baseline & decay parameters (``STRUCTURAL_PARAM_CV``)
        when ``use_structural_prior=True`` (explicit toggle to avoid silent double-counting
        against ``TURNOVER_PARAM_CV`` until joint covariance priors are calibrated)
      - structural turnover/remodeling rates in ``muscle.ant``, ``heart.ant``, and
        ``bloodstream.ant`` using ``turnover_cv`` (defaults to ``TURNOVER_PARAM_CV``)
      - optional ``baseline_cv`` on initial states and ``measurement_cv`` assay noise.
    """
    if cohort is not None:
        initial_state = resolve_event_initial_state(
            cohort=cohort,
            overrides=dict(initial_state) if initial_state else None,
        )
    if measurement_cv is None and measurement_cv_spec is not None:
        measurement_cv = measurement_cv_spec
    r = model if model is not None else compile_event_model(
        schedule, rtol=rtol, atol=atol, max_steps=max_steps, use_fick=use_fick
    )
    keys = tuple(readouts) if readouts is not None else DEFAULT_EVENT_READOUTS
    nominal = simulate_event_schedule(
        schedule,
        initial_state=initial_state,
        model=r,
        use_fick=use_fick,
        readouts=keys,
    )

    rng = np.random.default_rng(seed)
    t_cv = TURNOVER_PARAM_CV if turnover_cv is None else dict(turnover_cv)
    t_targets = _turnover_targets(r)
    r.resetAll()
    t_defaults = {k: float(r[targets[0]]) for k, targets in t_targets.items() if k in t_cv}

    s_cv = STRUCTURAL_PARAM_CV if structural_cv is None else dict(structural_cv)
    s_targets = _structural_targets(r) if use_structural_prior else {}
    s_defaults = {k: float(r[targets[0]]) for k, targets in s_targets.items() if k in s_cv}

    bio_draws = sample_biophysical_prior(n_samples, center="model", seed=seed) if use_biophysical_prior else None

    out_keys = list(nominal["fold_changes"].keys())
    samples: Dict[str, List[float]] = {k: [] for k in out_keys}
    if measure_vo2max:
        samples.setdefault("VO2_max_cap", [])
    if measure_sustained_power:
        samples.setdefault("Sustained_Power_W", [])
    m_eval = load_global_model() if (measure_vo2max or measure_sustained_power) else None
    if m_eval is not None:
        from wob_physio.session import measure_acute_vo2max, measure_sustainable_power
    param_draws_log: Dict[str, List[float]] = {k: [] for k in t_defaults}
    struct_draws_log: Dict[str, List[float]] = {k: [] for k in s_defaults}

    def _logn(cv: float) -> float:
        sigma = float(np.sqrt(np.log1p(cv * cv)))
        return float(np.exp(rng.normal(-0.5 * sigma * sigma, sigma)))

    for i in range(n_samples):
        r.resetAll()
        _apply_initial(r, initial_state, use_fick=use_fick)

        if bio_draws is not None:
            for p_name, p_arr in bio_draws.items():
                try:
                    r[p_name] = float(p_arr[i])
                except Exception:
                    continue

        for k, base_val in s_defaults.items():
            drawn = base_val * _logn(float(s_cv[k]))
            if k == "alpha_slow":
                drawn = float(np.clip(drawn, 0.15, 0.85))
            elif k in ("f_sv_bedrest", "f_mito_bedrest", "H_E_O2_active"):
                drawn = float(np.clip(drawn, 0.30, 0.98))
            elif k == "B_f_pv0":
                drawn = float(np.clip(drawn, 0.45, 0.70))
            applied = False
            for tgt in s_targets[k]:
                try:
                    r[tgt] = drawn
                    applied = True
                except RuntimeError:
                    continue
            if applied:
                struct_draws_log[k].append(drawn)

        for k, base_val in t_defaults.items():
            mult = _logn(float(t_cv[k]))
            drawn = base_val * mult
            param_draws_log[k].append(drawn)
            for tgt in t_targets[k]:
                r[tgt] = drawn

        if baseline_cv and initial_state:
            grp_mults = {g: _logn(float(cv)) for g, cv in baseline_cv.items()}
            for k, val in initial_state.items():
                for g, m in grp_mults.items():
                    if k == g or g in k:
                        try:
                            r[k] = float(val) * m
                        except Exception:
                            continue
                        break

        snap0 = _snapshot(r, out_keys)
        r.simulate(0.0, float(schedule.duration_min), 2)
        snap1 = _snapshot(r, out_keys)

        for k in out_keys:
            if k in snap0 and k in snap1 and abs(snap0[k]) > 1e-12:
                fold = snap1[k] / snap0[k]
                if measurement_cv and k in measurement_cv:
                    fold *= _logn(float(measurement_cv[k]) * float(np.sqrt(2.0)))
                samples[k].append(fold)

        if measure_vo2max and m_eval is not None:
            v0 = float(measure_acute_vo2max(model=m_eval, state=snap0, use_fick=use_fick)["vo2_max_l_min"])
            v1 = float(measure_acute_vo2max(model=m_eval, state=snap1, use_fick=use_fick)["vo2_max_l_min"])
            if v0 > 1e-9:
                fold = v1 / v0
                if measurement_cv and "VO2_max_cap" in measurement_cv:
                    fold *= _logn(float(measurement_cv["VO2_max_cap"]) * float(np.sqrt(2.0)))
                samples["VO2_max_cap"].append(fold)
        if measure_sustained_power and m_eval is not None:
            p0 = float(measure_sustainable_power(model=m_eval, state=snap0, use_fick=use_fick)["sustainable_power_w"])
            p1 = float(measure_sustainable_power(model=m_eval, state=snap1, use_fick=use_fick)["sustainable_power_w"])
            if p0 > 1e-9:
                fold = p1 / p0
                if measurement_cv and "Sustained_Power_W" in measurement_cv:
                    fold *= _logn(float(measurement_cv["Sustained_Power_W"]) * float(np.sqrt(2.0)))
                samples["Sustained_Power_W"].append(fold)

    mc_fold_ci: Dict[str, Dict[str, Any]] = {}
    for k, vals in samples.items():
        if not vals:
            continue
        arr = np.asarray(vals, dtype=float)
        mc_fold_ci[k] = {
            "mean": float(np.mean(arr)),
            "median": float(np.median(arr)),
            "std": float(np.std(arr)),
            "ci68_lo": float(np.percentile(arr, 15.865)),
            "ci68_hi": float(np.percentile(arr, 84.135)),
            "ci95_lo": float(np.percentile(arr, 2.5)),
            "ci95_hi": float(np.percentile(arr, 97.5)),
            "samples": vals,
        }

    nominal["mc_fold_ci"] = mc_fold_ci
    nominal["turnover_draws"] = param_draws_log
    nominal["structural_draws"] = struct_draws_log
    nominal["n_samples"] = n_samples
    return nominal
