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
        for attr in ("V_mito_scale", "A_CSA", "Q_mito", "Q_mito_remodel")
    ),
    *(f"M_{seg}_{attr}" for seg in SEGMENTS for attr in ("V_mito_total", "CSA_scale", "Vv_mito", "Cap_density")),
    "B_PV_scale",
    "B_RBCV_scale",
    "B_BV_dyn",
    "B_Hb_ratio",
    "H_SV_scale",
    "H_SV_mL",
    "H_SV_rest_mL",
    "H_HR_rest",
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
    "k_q_remodel_syn_day": 0.25,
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
    "Cap_density": 0.12,
    "k_etc_ros": 0.20,
    "k_cell_scav": 0.20,
}

# Habitual daily ambulatory block matching HABITUAL_DAILY_STEPS total work (2 * 15 min @ 60 W).
_HABITUAL_DAY_POWER_W = 60.0
_HABITUAL_DAY_MIN = 30.0
_HABITUAL_DAY_OFFSET_MIN = 480.0  # 08:00 local offset within each 24 h day


def _structural_targets(model) -> Dict[str, Tuple[str, ...]]:
    """Map structural/systemic parameter groups to live SBML parameter IDs in main.ant."""
    ids = set(model.getGlobalParameterIds())
    out: Dict[str, Tuple[str, ...]] = {}
    for key, cands in (
        ("H_SV_base_mL", ("SV_max_base",)),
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
    for key in ("alpha_slow", "Cap_density"):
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
    for key in ("k_mito_syn_act_day", "k_mito_deg_day", "k_csa_syn_act_day", "k_q_remodel_syn_day"):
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


@dataclass(frozen=True)
class PowerEvent:
    """Instantaneous change in prescribed segment mechanical powers (W) at ``time_min``."""

    time_min: float
    powers: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.time_min) or self.time_min < 0.0:
            raise ValueError(f"PowerEvent.time_min must be finite and >= 0, got {self.time_min}")
        for seg, val in self.powers.items():
            if seg not in SEGMENTS:
                raise ValueError(f"Unknown segment {seg!r}; expected one of {SEGMENTS}")
            if not np.isfinite(val) or val < 0.0:
                raise ValueError(f"Power for segment {seg!r} must be finite and >= 0, got {val}")


@dataclass(frozen=True)
class RepeatingEvent:
    """Periodic power transition baked into 1 SBML timer event instead of N copies.

    At each trigger ``time >= next_t`` (while ``remaining > 0``), assigns ``powers``
    and advances ``next_t = next_t + period_min`` (and decrements ``remaining``).
    Keeps LLVM compile time O(1) even for 6–12 month daily schedules.
    """

    first_time_min: float
    period_min: float
    count: int
    powers: Dict[str, float] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not np.isfinite(self.first_time_min) or self.first_time_min < 0.0:
            raise ValueError(f"RepeatingEvent.first_time_min must be finite and >= 0, got {self.first_time_min}")
        if not np.isfinite(self.period_min) or self.period_min <= 0.0:
            raise ValueError(f"RepeatingEvent.period_min must be positive, got {self.period_min}")
        if type(self.count) is not int or self.count < 1:
            raise ValueError(f"RepeatingEvent.count must be an integer >= 1, got {self.count}")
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

    def __post_init__(self) -> None:
        if not np.isfinite(self.duration_min) or self.duration_min <= 0.0:
            raise ValueError(f"EventSchedule.duration_min must be positive, got {self.duration_min}")
        ordered = tuple(sorted(self.events, key=lambda e: e.time_min))
        object.__setattr__(self, "events", ordered)

    @property
    def duration_days(self) -> float:
        return self.duration_min / 1440.0

    def to_transitions(self) -> List[Tuple[float, Dict[str, float]]]:
        """Return merged, sorted ``(time_min, full_segment_powers)`` transitions (expanding repeating timers)."""
        by_time: Dict[float, Dict[str, float]] = {}
        for ev in self.events:
            t_key = round(float(ev.time_min), 6)
            if t_key >= self.duration_min:
                continue
            by_time[t_key] = {seg: float(ev.powers.get(seg, 0.0)) for seg in SEGMENTS}
        for rev in self.repeating_events:
            for k in range(rev.count):
                t_key = round(float(rev.first_time_min) + k * float(rev.period_min), 6)
                if t_key >= self.duration_min:
                    break
                by_time[t_key] = {seg: float(rev.powers.get(seg, 0.0)) for seg in SEGMENTS}
        return sorted(by_time.items(), key=lambda item: item[0])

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
        t_cur = float(lead_in_min)
        zero = {seg: 0.0 for seg in SEGMENTS}
        hab_powers = {seg: _HABITUAL_DAY_POWER_W * float(_WHOLE_BODY_SHARES[seg]) for seg in SEGMENTS}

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
            is_bed_rest = str(getattr(ph, "modality", "")).lower() == "bed_rest"

            busy_windows: List[Tuple[float, float]] = []

            if not is_active:
                events.append(PowerEvent(t_cur, dict(zero)))
            else:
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

                n_sessions = max(1, int(round(a_swk * float(ph.weeks))))
                period_min = phase_min / n_sessions
                if ph.work_sec is not None and ph.reps is not None:
                    for s_idx in range(n_sessions):
                        t_s = t_cur + s_idx * period_min
                        steps = ph.session_steps(pw)
                        t_step = t_s
                        for st in steps:
                            if t_step >= t_cur + phase_min:
                                break
                            if st.power_w > 0.0:
                                sp = {seg: float(st.power_w) * norm_shares[seg] for seg in SEGMENTS}
                                events.append(PowerEvent(t_step, sp))
                            else:
                                events.append(PowerEvent(t_step, dict(zero)))
                            t_step += float(st.duration_min)
                        t_end_s = min(t_step, t_cur + phase_min)
                        events.append(PowerEvent(t_end_s, dict(zero)))
                        busy_windows.append((t_s - 30.0, t_end_s + 60.0))
                else:
                    # Compact repeating timer: 2 SBML events total regardless of n_sessions!
                    if a_dur < period_min:
                        repeating.append(RepeatingEvent(t_cur, period_min, n_sessions, dict(work_powers)))
                        repeating.append(RepeatingEvent(t_cur + a_dur, period_min, n_sessions, dict(zero)))
                    else:
                        events.append(PowerEvent(t_cur, dict(work_powers)))
                        events.append(PowerEvent(t_cur + phase_min, dict(zero)))
                    for s_idx in range(n_sessions):
                        t_s = t_cur + s_idx * period_min
                        busy_windows.append((t_s - 30.0, min(t_s + a_dur, t_cur + phase_min) + 60.0))

            if habitual_daily and not is_bed_rest:
                n_days = int(phase_min // 1440.0)
                if not is_active and n_days >= 1:
                    # Uniform daily walking across rest phase -> 2 repeating timer events total!
                    repeating.append(RepeatingEvent(t_cur + _HABITUAL_DAY_OFFSET_MIN, 1440.0, n_days, dict(hab_powers)))
                    repeating.append(RepeatingEvent(t_cur + _HABITUAL_DAY_OFFSET_MIN + _HABITUAL_DAY_MIN, 1440.0, n_days, dict(zero)))
                else:
                    # Collect contiguous non-overlapping habitual days as runs of repeating timers
                    free_days: List[int] = []
                    for d_idx in range(n_days):
                        h_start = t_cur + d_idx * 1440.0 + _HABITUAL_DAY_OFFSET_MIN
                        h_end = h_start + _HABITUAL_DAY_MIN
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
                                repeating.append(RepeatingEvent(hs + _HABITUAL_DAY_MIN, 1440.0, run_len, dict(zero)))
                            else:
                                events.append(PowerEvent(hs, dict(hab_powers)))
                                events.append(PowerEvent(hs + _HABITUAL_DAY_MIN, dict(zero)))
                            if d_idx is not None:
                                run_start = run_prev = d_idx

            t_cur += phase_min

        return cls(
            duration_min=t_cur,
            events=tuple(events),
            repeating_events=tuple(repeating),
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
    by_time: Dict[float, Dict[str, float]] = {}
    for ev in schedule.events:
        t_key = round(float(ev.time_min), 6)
        if t_key < schedule.duration_min:
            by_time[t_key] = {seg: float(ev.powers.get(seg, 0.0)) for seg in SEGMENTS}
    one_offs = sorted(by_time.items(), key=lambda item: item[0])
    repeats = [rev for rev in schedule.repeating_events if rev.first_time_min < schedule.duration_min]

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
                r.addEventAssignment(eid, f"P_{seg}", f"{float(rev.powers.get(seg, 0.0)):.6f}", False)
            r.addEventAssignment(eid, t_param, f"{t_param} + {float(rev.period_min):.6f}", False)
            r.addEventAssignment(eid, c_param, f"{c_param} - 1.0", is_last_op)

        for i, (t_ev, powers) in enumerate(one_offs):
            op_idx += 1
            is_last_op = op_idx == total_ops
            eid = f"ev_{i}"
            r.addEvent(eid, True, f"time >= {t_ev:.6f}", False)
            seg_items = [(seg, float(powers.get(seg, 0.0))) for seg in SEGMENTS]
            for j, (seg, val) in enumerate(seg_items):
                regen = is_last_op and (j == len(seg_items) - 1)
                r.addEventAssignment(eid, f"P_{seg}", f"{val:.6f}", regen)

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
    if not initial_state:
        return
    for k, v in initial_state.items():
        try:
            r[k] = float(v)
        except Exception:
            continue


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
) -> Dict[str, Any]:
    """Run ``schedule`` continuously on ``main.ant`` in a single CVODE call."""
    r = model if model is not None else compile_event_model(
        schedule, rtol=rtol, atol=atol, max_steps=max_steps, use_fick=use_fick
    )
    r.resetAll()
    _apply_initial(r, initial_state, use_fick=use_fick)
    keys = tuple(readouts) if readouts is not None else DEFAULT_EVENT_READOUTS
    init_snap = _snapshot(r, keys)
    r.simulate(0.0, float(schedule.duration_min), 2)
    final_snap = _snapshot(r, keys)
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
        "fold_changes": folds,
    }


def simulate_event_schedule_mc(
    schedule: EventSchedule,
    *,
    n_samples: int = 64,
    seed: int = 42,
    initial_state: Optional[Mapping[str, float]] = None,
    model=None,
    use_biophysical_prior: bool = True,
    use_structural_prior: bool = False,
    turnover_cv: Optional[Mapping[str, float]] = None,
    structural_cv: Optional[Mapping[str, float]] = None,
    baseline_cv: Optional[Mapping[str, float]] = None,
    measurement_cv: Optional[Mapping[str, float]] = None,
    rtol: float = 1e-4,
    atol: float = 1e-7,
    max_steps: int = 200_000,
    use_fick: bool = True,
    readouts: Optional[Sequence[str]] = None,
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
