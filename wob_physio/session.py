"""Integrate exercise responses and live structural turnover in the acute model (minutes)."""

from typing import Any, Dict, Mapping, Optional, Sequence, Tuple

import numpy as np

from wob_physio.acute import AcuteStep
from wob_physio.model import (
    SEGMENTS,
    MUSCLE_POOLS,
    load_cached_roadrunner,
    load_global_model,
)


_ZERO_SHARES: Dict[str, float] = {seg: 0.0 for seg in SEGMENTS}
_WHOLE_BODY_SHARES: Dict[str, float] = {
    "legs": 0.48,
    "lower_back": 0.22,
    "upper_back": 0.18,
    "arms": 0.12,
}

# Habitual daily ambulatory background activity (waking walking at moderate shortening
# velocity + brief standing/stair rising bursts) sustaining ~1.0x baseline without floors.
HABITUAL_DAILY_STEPS: Tuple[Tuple[float, float, Mapping[str, float], float], ...] = (
    (60.0, 15.0, _WHOLE_BODY_SHARES, 0.20),
    (240.0, 18.0 / 60.0, _WHOLE_BODY_SHARES, 0.05),
    (0.0, 210.0, _ZERO_SHARES, 0.0),
    (60.0, 15.0, _WHOLE_BODY_SHARES, 0.20),
    (240.0, 18.0 / 60.0, _WHOLE_BODY_SHARES, 0.05),
    (0.0, 210.0, _ZERO_SHARES, 0.0),
)

# Zero-excitation bed rest / unloading schedule (24 h/day at 0 W).
BED_REST_STEPS: Tuple[Tuple[float, float, Mapping[str, float]], ...] = ()

_STRUCTURAL_STATE_KEYS: Tuple[str, ...] = (
    *(
        f"M_{seg}_{pool}_{field}"
        for seg in SEGMENTS
        for pool in MUSCLE_POOLS
        for field in ("V_mito_um2", "Fiber_CSA_um2", "Q_mito")
    ),
    *(f"M_{seg}_Cap_per_fiber" for seg in SEGMENTS),
    "B_PV_scale",
    "B_RBCV_scale",
    "H_SV_max_mL",
)
_READOUT_EXTRA_KEYS: Tuple[str, ...] = (
    *(
        f"M_{seg}_{pool}_Vv_mito_pct"
        for seg in SEGMENTS
        for pool in MUSCLE_POOLS
    ),
    *(
        f"M_{seg}_{field}"
        for seg in SEGMENTS
        for field in ("V_mito_um2", "Fiber_CSA_um2", "Vv_mito_pct", "Vv_mito_CS_pct")
    ),
    "B_BV_dyn",
    "B_Hb_ratio",
    "H_SV_mL",
    "H_SV_rest_mL",
    "H_HR_rest",
)


def _set_segment_powers(
    model,
    power_w: float,
    shares: Mapping[str, float],
    shortening_fraction: float = 0.0,
) -> None:
    model.UseSegmentPowers = 1.0
    model.GlobalPower = 0.0
    v_sf = float(shortening_fraction)
    for seg in SEGMENTS:
        model[f"P_{seg}"] = float(power_w) * float(shares.get(seg, 0.0))
        for pool in MUSCLE_POOLS:
            model[f"M_{seg}_{pool}_shortening_fraction"] = v_sf


def _snapshot_structural(model) -> Dict[str, float]:
    out = {k: float(model[k]) for k in _STRUCTURAL_STATE_KEYS}
    for k in _READOUT_EXTRA_KEYS:
        out[k] = float(model[k])
    return out


def _normalize_step(
    step: Any,
    default_shares: Mapping[str, float],
) -> Tuple[float, float, Mapping[str, float], float]:
    if isinstance(step, AcuteStep):
        return float(step.power_w), float(step.duration_min), default_shares, 0.0
    if len(step) == 4:
        pw, dur, sh, sf = step
        return float(pw), float(dur), sh, float(sf)
    pw, dur, sh = step
    return float(pw), float(dur), sh, 0.0


def _run_day_steps(
    model,
    steps: Sequence[Any],
    default_shares: Mapping[str, float],
    t_start: float = 0.0,
    day_minutes: float = 1440.0,
) -> float:
    t_cur = float(t_start)
    elapsed = 0.0
    for raw_step in steps:
        pw, dur, sh, sf = _normalize_step(raw_step, default_shares)
        if dur <= 0.0:
            continue
        _set_segment_powers(model, pw, sh, sf)
        model.simulate(t_cur, t_cur + dur, 2)
        t_cur += dur
        elapsed += dur
    rem = float(day_minutes) - elapsed
    if rem > 1e-6:
        _set_segment_powers(model, 0.0, _ZERO_SHARES, 0.0)
        model.simulate(t_cur, t_cur + rem, 2)
        t_cur += rem
    return t_cur


def simulate_acute_turnover(
    *,
    model=None,
    steps: Optional[Sequence[Any]] = None,
    shares: Mapping[str, float] = _WHOLE_BODY_SHARES,
    days: Optional[float] = None,
    day_protocols: Optional[Sequence[Tuple[float, Sequence[Any]]]] = None,
    chunk_days: Optional[float] = 3.5,
    initial_state: Optional[Mapping[str, float]] = None,
) -> Dict[str, Any]:
    """Drive live muscle structural turnover (V_mito, A_CSA, Q_mito) directly in ``main.ant``.

    Two usage modes (zero ``adaptation.ant`` involvement):
    1. **Direct session / window** (``steps`` provided): integrates the exact acute sequence
       in ``main.ant`` (e.g., a 4-hour zero-excitation bed-rest bout ``[AcuteStep(0, 240)]``).
    2. **Multi-day / multi-week protocol** (``days`` and ``day_protocols`` provided):
       ``day_protocols`` is a sequence of ``(weight, daily_steps)`` pairs whose weights sum
       to 1.0 (e.g., ``[(1.0, BED_REST_STEPS)]`` for pure continuous zero-excitation bed rest,
       or ``[(5/7, workout_day), (2/7, HABITUAL_DAILY_STEPS)]`` for endurance training).
       Pure zero-excitation schedules integrate continuously in a single CVODE pass;
       multi-step schedules use periodic-day homogenization over ``chunk_days`` (or exact
       day-by-day integration when ``chunk_days=None``).
    """
    if (steps is None) == (days is None):
        raise ValueError("Provide exactly one of `steps` (direct window) or `days` (multi-day)")

    r = load_global_model() if model is None else model
    r.resetAll()
    r.integrator.stiff = True
    if hasattr(r.integrator, "maximum_num_steps"):
        r.integrator.maximum_num_steps = max(int(r.integrator.maximum_num_steps), 100000)

    structural_keys = set(_STRUCTURAL_STATE_KEYS)
    readout_keys = set(_READOUT_EXTRA_KEYS)
    extra_params: Dict[str, float] = {}
    if initial_state:
        for k, v in initial_state.items():
            if k in readout_keys:
                continue
            vf = float(v)
            r[k] = vf
            if k not in structural_keys:
                extra_params[k] = vf

    init_snap = _snapshot_structural(r)

    if steps is not None:
        t_cur = 0.0
        for raw_step in steps:
            pw, dur, sh, sf = _normalize_step(raw_step, shares)
            if dur <= 0.0:
                continue
            _set_segment_powers(r, pw, sh, sf)
            r.simulate(t_cur, t_cur + dur, 2)
            t_cur += dur
        final_snap = _snapshot_structural(r)
        return {
            "duration_min": t_cur,
            "duration_days": t_cur / 1440.0,
            "initial_state": init_snap,
            "final_state": final_snap,
            "fold_changes": {
                k: final_snap[k] / max(1e-9, init_snap[k]) if init_snap[k] > 0 else final_snap[k]
                for k in final_snap
            },
        }

    assert days is not None
    if days < 0.0:
        raise ValueError("`days` must be nonnegative")
    protocols = list(day_protocols) if day_protocols is not None else [(1.0, BED_REST_STEPS)]
    w_sum = sum(float(w) for w, _ in protocols)
    if not np.isclose(w_sum, 1.0, atol=1e-6):
        raise ValueError(f"day_protocols weights must sum to 1.0 (got {w_sum})")

    is_pure_rest = all(
        all(_normalize_step(s, shares)[0] <= 0.0 for s in p_steps)
        for _, p_steps in protocols
    )

    if days == 0.0:
        final_snap = init_snap
    elif is_pure_rest:
        _set_segment_powers(r, 0.0, _ZERO_SHARES)
        r.simulate(0.0, float(days) * 1440.0, 2)
        final_snap = _snapshot_structural(r)
    elif chunk_days is None:
        if len(protocols) != 1:
            raise ValueError("Exact day-by-day stepping (`chunk_days=None`) expects 1 protocol")
        _, p_steps = protocols[0]
        t_cur = 0.0
        whole_days = int(round(days))
        for _ in range(whole_days):
            t_cur = _run_day_steps(r, p_steps, shares, t_start=t_cur)
        final_snap = _snapshot_structural(r)
    else:
        if chunk_days <= 0.0:
            raise ValueError("`chunk_days` must be positive")
        rem = float(days)
        while rem > 1e-9:
            dt = min(float(chunk_days), rem)
            snap = {k: float(r[k]) for k in _STRUCTURAL_STATE_KEYS}
            net_rate = {k: 0.0 for k in _STRUCTURAL_STATE_KEYS}
            for weight, p_steps in protocols:
                wf = float(weight)
                if wf <= 0.0:
                    continue
                r.reset()
                for k, v in extra_params.items():
                    r[k] = v
                for k, v in snap.items():
                    r[k] = v
                _set_segment_powers(r, 0.0, _ZERO_SHARES)
                r.simulate(0.0, 30.0, 2)
                before = {k: float(r[k]) for k in _STRUCTURAL_STATE_KEYS}
                _run_day_steps(r, p_steps, shares, t_start=30.0)
                after = {k: float(r[k]) for k in _STRUCTURAL_STATE_KEYS}
                for k in _STRUCTURAL_STATE_KEYS:
                    net_rate[k] += wf * (after[k] - before[k])
            r.reset()
            for k, v in extra_params.items():
                r[k] = v
            for k in _STRUCTURAL_STATE_KEYS:
                lo = 0.25
                r[k] = max(lo, snap[k] + dt * net_rate[k])
            rem -= dt
        final_snap = _snapshot_structural(r)

    return {
        "duration_min": float(days) * 1440.0,
        "duration_days": float(days),
        "initial_state": init_snap,
        "final_state": final_snap,
        "fold_changes": {
            k: final_snap[k] / max(1e-9, init_snap[k]) if init_snap[k] > 0 else final_snap[k]
            for k in final_snap
        },
    }


def _apply_vo2_state(model, state: Mapping[str, float]) -> None:
    """Apply structural/cardiac overrides from either acute turnover or adaptation state dicts."""
    if "VO2_max_cap" in state:
        model.VO2_max_cap = float(state["VO2_max_cap"])
    if "H_SV_max_mL" in state:
        model.H_SV_max_mL = float(state["H_SV_max_mL"])
    elif "SV_scale" in state:
        model.H_SV_max_mL = 110.0 * float(state["SV_scale"])
    if "H_SV_ref_mL" in state:
        model.H_SV_ref_mL = float(state["H_SV_ref_mL"])
    if "H_HR_max" in state:
        model.H_HR_max = float(state["H_HR_max"])
    if "H_adrenergic_fatigue" in state:
        model.H_adrenergic_fatigue = float(state["H_adrenergic_fatigue"])
    if "cho_intake_g_kg_day" in state:
        model.cho_intake_g_kg_day = float(state["cho_intake_g_kg_day"])
    if "Hb_conc" in state:
        model.Hb_conc = float(state["Hb_conc"])
    if "BV_scale" in state:
        model.BV_scale = float(state["BV_scale"])
    if "B_PV_scale" in state:
        model.B_PV_scale = float(state["B_PV_scale"])
    elif "PV_scale" in state:
        model.B_PV_scale = float(state["PV_scale"])
    if "B_RBCV_scale" in state:
        model.B_RBCV_scale = float(state["B_RBCV_scale"])
    elif "RBCV_scale" in state:
        model.B_RBCV_scale = float(state["RBCV_scale"])
    if "posture_upright" in state:
        model.posture_upright = float(state["posture_upright"])
    if "T_skin_C" in state:
        model.T_skin_C = float(state["T_skin_C"])
    if "athlete_mito_scale" in state:
        model.athlete_mito_scale = float(state["athlete_mito_scale"])
    for seg in SEGMENTS:
        if f"M_{seg}_alpha_slow" in state:
            model[f"M_{seg}_alpha_slow"] = float(state[f"M_{seg}_alpha_slow"])
        if f"M_{seg}_Cap_per_fiber" in state:
            model[f"M_{seg}_Cap_per_fiber"] = float(state[f"M_{seg}_Cap_per_fiber"])
        elif f"M_{seg}_Cap_ratio" in state:
            model[f"M_{seg}_Cap_per_fiber"] = 1.90 * float(state[f"M_{seg}_Cap_ratio"])
        elif f"M_{seg}_Cap_density" in state:
            model[f"M_{seg}_Cap_per_fiber"] = 1.90 * float(state[f"M_{seg}_Cap_density"]) * (float(model[f"M_{seg}_Fiber_CSA_um2"]) / 4500.0)
        for pool in MUSCLE_POOLS:
            p = f"M_{seg}_{pool}_"
            ref_v = 274.5 if pool == "Slow" else 112.5
            if p + "V_mito_um2" in state:
                model[p + "V_mito_um2"] = float(state[p + "V_mito_um2"])
            elif p + "V_mito_scale" in state:
                model[p + "V_mito_um2"] = ref_v * float(state[p + "V_mito_scale"])
            elif p + "V_mito" in state:
                model[p + "V_mito_um2"] = ref_v * float(state[p + "V_mito"])
            if p + "Fiber_CSA_um2" in state:
                model[p + "Fiber_CSA_um2"] = float(state[p + "Fiber_CSA_um2"])
            elif p + "A_CSA" in state:
                model[p + "Fiber_CSA_um2"] = 4500.0 * float(state[p + "A_CSA"])
            if p + "Q_mito" in state:
                model[p + "Q_mito"] = float(state[p + "Q_mito"])
            elif f"{seg}_Q_mito" in state:
                model[p + "Q_mito"] = float(state[f"{seg}_Q_mito"])


def measure_acute_vo2max(
    *,
    model=None,
    shares: Mapping[str, float] = _WHOLE_BODY_SHARES,
    state: Optional[Mapping[str, float]] = None,
    fio2_mod: float = 1.0,
    t_core_c: float = 37.0,
    t_muscle_c: float = 37.0,
    local_dt_c: Optional[Mapping[str, float]] = None,
    shortening_fraction: float = 0.35,
    use_fick: bool = False,
    body_mass_kg: Optional[float] = None,
    bout_min: float = 4.0,
    power_grid: Optional[Sequence[float]] = None,
) -> Dict[str, Any]:
    """Derive emergent whole-body / modality VO2max directly from an acute maximal-effort test in ``main.ant``.

    Evaluates the coupled cardiac-vascular-mitochondrial system (``VO2_max_cap`` or Fick
    ``SV_max * HR_max_eff * CaO2``, ``FiO2_mod``, ``Cap_density``, ``V_mito``, ``A_CSA``,
    ``Q_mito``, and ``T_core_C`` / ``T_muscle_C`` Q10 enzyme kinetics) without using
    ``adaptation.ant``.
    """
    if bout_min <= 0.0:
        raise ValueError("`bout_min` must be positive")
    if fio2_mod <= 0.0:
        raise ValueError("`fio2_mod` must be positive")

    r = load_global_model() if model is None else model
    r.resetAll()
    if state is not None:
        _apply_vo2_state(r, state)

    r.FiO2_mod = float(fio2_mod)
    r.T_core_C = float(t_core_c)
    r.T_muscle_C = float(t_muscle_c)
    r.UseFickVO2max = 1.0 if use_fick else 0.0
    if local_dt_c:
        for seg, dt_val in local_dt_c.items():
            if seg not in SEGMENTS:
                raise ValueError(f"Unknown segment {seg!r}")
            r[f"M_{seg}_dT_C"] = float(dt_val)
    for seg in SEGMENTS:
        for pool in MUSCLE_POOLS:
            r[f"M_{seg}_{pool}_shortening_fraction"] = float(shortening_fraction)

    # Snapshot all configured parameters so each sweep step runs from an identical rested state
    keep_keys = [
        "VO2_max_cap", "H_SV_max_mL", "H_SV_ref_mL", "H_HR_max", "FiO2_mod",
        "H_adrenergic_fatigue", "cho_intake_g_kg_day",
        "UseFickVO2max", "Hb_conc", "SaO2_base", "E_O2_max",
        "BV_scale", "B_PV_scale", "B_RBCV_scale", "posture_upright", "T_core_C", "T_skin_C", "T_muscle_C", "athlete_mito_scale",
        *(f"M_{s}_dT_C" for s in SEGMENTS),
        *(f"M_{s}_alpha_slow" for s in SEGMENTS),
        *(f"M_{s}_Cap_per_fiber" for s in SEGMENTS),
        *(f"M_{s}_{p}_{f}" for s in SEGMENTS for p in MUSCLE_POOLS
          for f in ("V_mito_um2", "Fiber_CSA_um2", "Q_mito", "shortening_fraction")),
    ]
    snap = {k: float(r[k]) for k in keep_keys}

    if power_grid is None:
        eff_max = sum(float(r[f"M_{s}_EffectiveMaxPower"]) for s in SEGMENTS)
        grid = np.linspace(0.65 * eff_max, 1.35 * eff_max, 4)
    else:
        grid = np.asarray(power_grid, dtype=float)

    cols = [
        "time", "total_VO2_flux", "act_O2_dem", "eff_VO2_cap", "VO2_rest",
        "sys_O2_sat", "base_O2_sat", "HR", "B_lactate", "H_SV_mL", "H_Q_L_min",
        "H_HR_rest", "B_PV_scale", "B_RBCV_scale", "B_BV_dyn", "B_Hb_ratio",
    ]
    best: Optional[Dict[str, Any]] = None
    for pw in grid:
        r.reset()
        for k, v in snap.items():
            r[k] = v
        _set_segment_powers(r, float(pw), shares)
        r.timeCourseSelections = cols
        sim = np.asarray(r.simulate(0.0, float(bout_min), 17), dtype=float)
        idx = int(np.argmax(sim[:, 1]))
        vo2 = float(sim[idx, 1])
        if best is None or vo2 > best["vo2_max_l_min"]:
            act_dem = float(sim[idx, 2])
            eff_cap = float(sim[idx, 3])
            vo2_rest = float(sim[idx, 4])
            ds_ratio = act_dem / max(0.3, eff_cap - vo2_rest)
            if ds_ratio > 1.10:
                bottleneck = "central_delivery"
            elif ds_ratio < 0.85:
                bottleneck = "peripheral_mitochondrial"
            else:
                bottleneck = "co_limited"
            best = {
                "vo2_max_l_min": vo2,
                "vo2_max_rel_ml_kg_min": (1000.0 * vo2 / float(body_mass_kg)) if body_mass_kg else None,
                "vo2_rest_l_min": vo2_rest,
                "central_o2_cap_l_min": eff_cap,
                "act_o2_demand_l_min": act_dem,
                "demand_to_supply_ratio": ds_ratio,
                "bottleneck": bottleneck,
                "sys_o2_sat": float(sim[idx, 5]),
                "base_o2_sat": float(sim[idx, 6]),
                "peak_power_w": float(pw),
                "hr_peak_bpm": float(sim[idx, 7]),
                "blood_lactate_mM": float(sim[idx, 8]),
                "sv_max_ml": float(sim[idx, 9]),
                "q_max_l_min": float(sim[idx, 10]),
                "hr_rest_bpm": float(sim[idx, 11]),
                "pv_scale": float(sim[idx, 12]),
                "rbcv_scale": float(sim[idx, 13]),
                "bv_dyn": float(sim[idx, 14]),
                "hb_ratio": float(sim[idx, 15]),
            }

    # Restore model state cleanly
    r.reset()
    for k, v in snap.items():
        r[k] = v
    assert best is not None
    return best


def measure_sustainable_power(
    *,
    model=None,
    shares: Mapping[str, float] = _WHOLE_BODY_SHARES,
    state: Optional[Mapping[str, float]] = None,
    duration_min: float = 30.0,
    target_lactate_mM: float = 4.0,
    use_fick: bool = True,
    n_iter: int = 9,
) -> Dict[str, Any]:
    """Emergent 30-min maintained aerobic power (4 mM blood lactate crossing) on ``main.ant``.

    Bisects constant ergometer power ``P`` over ``duration_min`` to find the highest steady
    workload whose blood lactate ``B_lactate`` remains ``<= target_lactate_mM``. Unlike
    central-delivery-limited ``VO2max``, sustained power responds strongly to peripheral
    mitochondrial density (``Vv_mito_pct``) via reduced cytosolic ``[ADP]``/``[Pi]`` and
    glycolytic overflow.
    """
    r = load_global_model() if model is None else model
    r.resetAll()
    r["UseFickVO2max"] = 1.0 if use_fick else 0.0
    if state:
        _apply_vo2_state(r, state)

    keep_keys = [
        "VO2_max_cap", "H_SV_max_mL", "H_SV_ref_mL", "H_HR_max", "FiO2_mod",
        "H_adrenergic_fatigue", "cho_intake_g_kg_day",
        "UseFickVO2max", "Hb_conc", "SaO2_base", "E_O2_max",
        "BV_scale", "B_PV_scale", "B_RBCV_scale", "posture_upright",
        "T_core_C", "T_skin_C", "T_muscle_C", "athlete_mito_scale",
        *(f"M_{s}_dT_C" for s in SEGMENTS),
        *(f"M_{s}_alpha_slow" for s in SEGMENTS),
        *(f"M_{s}_Cap_per_fiber" for s in SEGMENTS),
        *(f"M_{s}_{p}_{f}" for s in SEGMENTS for p in MUSCLE_POOLS
          for f in ("V_mito_um2", "Fiber_CSA_um2", "Q_mito", "shortening_fraction")),
    ]
    snap = {k: float(r[k]) for k in keep_keys}
    eff_max = sum(float(r[f"M_{s}_EffectiveMaxPower"]) for s in SEGMENTS)

    lo = 0.10 * eff_max
    hi = 0.95 * eff_max
    cols = ["time", "B_lactate", "total_VO2_flux", "HR"]
    last_ok = (lo, 1.0, 0.3, 60.0)

    for _ in range(n_iter):
        mid = 0.5 * (lo + hi)
        r.reset()
        for k, v in snap.items():
            r[k] = v
        _set_segment_powers(r, mid, shares)
        r.timeCourseSelections = cols
        sim = np.asarray(r.simulate(0.0, float(duration_min), 3), dtype=float)
        lac = float(sim[-1, 1])
        vo2 = float(sim[-1, 2])
        hr = float(sim[-1, 3])
        if lac <= target_lactate_mM:
            lo = mid
            last_ok = (mid, lac, vo2, hr)
        else:
            hi = mid

    r.reset()
    for k, v in snap.items():
        r[k] = v
    return {
        "sustainable_power_w": float(last_ok[0]),
        "blood_lactate_mM": float(last_ok[1]),
        "vo2_l_min": float(last_ok[2]),
        "hr_bpm": float(last_ok[3]),
        "duration_min": float(duration_min),
        "target_lactate_mM": float(target_lactate_mM),
    }


def load_session_model(extra_outputs: Sequence[str] = (), *, energy_budget: bool = False):
    """Add CVODE quadratures only to the session runner, not to acute MC or MuJoCo."""
    signals = (
        "total_VO2_flux", "HR", "H_S_sv_stretch", "B_S_pv_exercise",
        *(f"M_{seg}_{pool}_{signal}"
          for seg in SEGMENTS for pool in MUSCLE_POOLS
          for signal in ("S_cell_biogen", "S_cell_q_remodel", "J_ROS_excess",
                         "f_force", "v_gly")),
    )

    def _build():
        m = load_global_model(energy_budget=energy_budget)
        for signal in signals:
            m.addParameter("I_" + signal, 0.0, False)
            m.addRateRule("I_" + signal, signal, signal == signals[-1])
        return m

    tag = "session_eb" if energy_budget else "session"
    model = load_cached_roadrunner(tag, _build, extra_salt=",".join(signals))
    model._signals = signals
    model.timeCourseSelections = ["time", *("I_" + key for key in signals), *signals, *extra_outputs]
    return model


def integrate_session(model, steps: Sequence[AcuteStep], shares: Mapping[str, float],
                      recovery_min: float = 30.0, *,
                      trace: list[dict[str, float]] | None = None) -> dict[str, float]:
    """Run from freshly initialized structural state; return net signal-minutes.

    Powers are prescribed demands, not measured mechanical output. Oxygen is in
    litres, HR in beats. Recovery oxygen is a subset of total net oxygen.
    Optional traces sample work every five seconds and unloaded steps every minute
    (or more frequently for short steps), including both ends of each step,
    relative to the end of equilibration. Integrals still use CVODE rate rules.
    """
    if not steps or any(not np.isfinite(s.duration_min) or s.duration_min <= 0
                        or not np.isfinite(s.power_w) or s.power_w < 0 for s in steps):
        raise ValueError("Expected nonnegative power and positive duration for each step")
    if not np.isfinite(recovery_min) or recovery_min < 0:
        raise ValueError("Recovery minutes must be finite and nonnegative")
    if (set(shares) - set(SEGMENTS) or any(v < 0 for v in shares.values())
            or not np.isclose(sum(shares.values()), 1.0)):
        raise ValueError("Segment shares must be nonnegative and sum to one")

    model.UseSegmentPowers = 1
    model.GlobalPower = 0
    keys = [f"P_{seg}" for seg in SEGMENTS]
    weights = np.array([shares.get(seg, 0.0) for seg in SEGMENTS])
    model.setValues(keys, np.zeros(len(keys)))
    start = 60.0
    rest = model.simulate(0, start, 2)[-1]
    signals = model._signals
    initial, baseline = np.split(np.asarray(rest[1:1 + 2 * len(signals)]), 2)
    t = start
    protocol = list(steps)
    if recovery_min:
        protocol.append(AcuteStep(0, recovery_min))
    for i, step in enumerate(protocol):
        model.setValues(keys, weights * step.power_w)
        end = t + step.duration_min
        samples_per_min = 12 if step.power_w else 1
        points = 2 if trace is None else 1 + int(np.ceil(step.duration_min * samples_per_min))
        result = model.simulate(t, end, points)
        row = result[-1]
        if trace is not None:
            columns = result.colnames
            for sample in result:
                record = dict(zip(columns, map(float, sample)))
                record["time"] -= start
                record["power_w"] = step.power_w
                record["recovery"] = float(i == len(steps))
                trace.append(record)
        t = end
        if i == len(steps) - 1:
            work_o2 = row[1] - initial[0] - (t - start) * baseline[0]
    net = row[1:1 + len(signals)] - initial - (t - start) * baseline
    if not np.all(np.isfinite(net)):
        raise ValueError("Non-finite acute session integral")
    return {**dict(zip(signals, map(float, net))), "recovery_o2_l": float(net[0] - work_o2)}
