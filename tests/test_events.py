"""Tests for formalized SBML EventSchedule simulation on main.ant."""

import numpy as np
import pytest

from wob_physio.events import (
    EventSchedule,
    PowerEvent,
    RepeatingEvent,
    compile_event_model,
    simulate_event_schedule,
    simulate_event_schedule_mc,
)
from wob_physio.model import load_global_model
from wob_physio.training import TrainingPhase, TrainingProgram


def test_event_schedule_matches_manual_loop():
    events = (
        PowerEvent(60.0, {"legs": 120.0}),
        PowerEvent(120.0, {"legs": 0.0}),
        PowerEvent(2580.0, {"legs": 120.0}),
        PowerEvent(2640.0, {"legs": 0.0}),
    )
    sched = EventSchedule(duration_min=5040.0, events=events, name="2-bout test")
    res_ev = simulate_event_schedule(sched)

    # Manual bout-by-bout loop
    r = load_global_model()
    r.resetAll()
    r["UseSegmentPowers"] = 1.0
    r["UseFickVO2max"] = 1.0
    r["GlobalPower"] = 0.0
    for seg in ("legs", "lower_back", "upper_back", "arms"):
        r[f"P_{seg}"] = 0.0
    ig = r.getIntegrator()
    ig.setValue("stiff", True)
    ig.setValue("relative_tolerance", 1e-5)
    ig.setValue("absolute_tolerance", 1e-8)
    ig.setValue("maximum_num_steps", 200_000)

    r.simulate(0.0, 60.0, 2)
    r["P_legs"] = 120.0
    r.simulate(60.0, 120.0, 2)
    r["P_legs"] = 0.0
    r.simulate(120.0, 2580.0, 2)
    r["P_legs"] = 120.0
    r.simulate(2580.0, 2640.0, 2)
    r["P_legs"] = 0.0
    r.simulate(2640.0, 5040.0, 2)

    for key in ("M_legs_Slow_V_mito_scale", "M_legs_Fast_V_mito_scale", "B_PV_scale", "B_RBCV_scale", "H_SV_scale"):
        assert res_ev["final_state"][key] == pytest.approx(float(r[key]), rel=2e-3)


def test_training_program_to_event_schedule_continuous_and_interval():
    prog = TrainingProgram(
        name="mixed",
        phases=[
            TrainingPhase(name="MICT", weeks=1.0, modality="cycling", aerobic_sessions_per_week=2, aerobic_duration_min=30.0, power_watts=120.0),
            TrainingPhase(name="HIIT", weeks=1.0, modality="cycling", aerobic_sessions_per_week=2, work_sec=60.0, rest_sec=60.0, reps=3, power_watts=200.0),
            TrainingPhase(name="Rest", weeks=1.0, modality="rest"),
        ],
    )
    sched = EventSchedule.from_training_program(prog)
    assert sched.duration_days == pytest.approx(21.0 + 60.0 / 1440.0)
    transitions = sched.to_transitions()
    # 2 MICT bouts (4) + 2 HIIT sessions (each 3 work + 2 rest + final 0 = 6 -> 12) + 1 Rest (1)
    assert len(transitions) >= 16
    assert any(sum(p.values()) == pytest.approx(200.0) for _, p in transitions)
    assert transitions[-1][1]["legs"] == 0.0


def test_event_schedule_mc_reproducible_and_spread():
    sched = EventSchedule(
        duration_min=7.0 * 1440.0,
        events=(
            PowerEvent(60.0, {"legs": 120.0}),
            PowerEvent(120.0, {"legs": 0.0}),
            PowerEvent(2580.0, {"legs": 120.0}),
            PowerEvent(2640.0, {"legs": 0.0}),
        ),
    )
    model = compile_event_model(sched)
    mc1 = simulate_event_schedule_mc(sched, n_samples=8, seed=7, model=model, use_biophysical_prior=True)
    mc2 = simulate_event_schedule_mc(sched, n_samples=8, seed=7, model=model, use_biophysical_prior=True)

    k = "M_legs_Slow_V_mito_scale"
    np.testing.assert_allclose(mc1["mc_fold_ci"][k]["samples"], mc2["mc_fold_ci"][k]["samples"], rtol=1e-6)
    assert mc1["mc_fold_ci"][k]["std"] > 0.0
    assert mc1["mc_fold_ci"][k]["ci95_lo"] < mc1["mc_fold_ci"][k]["ci95_hi"]


def test_habitual_daily_activity_layer_and_bed_rest_skip():
    prog_rest = TrainingProgram(
        name="habitual_rest",
        phases=[TrainingPhase(name="Rest", weeks=1.0, modality="rest")],
    )
    sched_hab = EventSchedule.from_training_program(prog_rest, habitual_daily=True)
    sched_no = EventSchedule.from_training_program(prog_rest, habitual_daily=False)
    assert len(sched_hab.to_transitions()) > len(sched_no.to_transitions())
    assert any(sum(p.values()) == pytest.approx(60.0) for _, p in sched_hab.to_transitions())

    prog_bed = TrainingProgram(
        name="bed_rest",
        phases=[TrainingPhase(name="Bed", weeks=1.0, modality="bed_rest")],
    )
    sched_bed = EventSchedule.from_training_program(prog_bed, habitual_daily=True)
    assert all(sum(p.values()) == 0.0 for _, p in sched_bed.to_transitions())


def test_structural_prior_draws_populated_and_widens_spread():
    sched = EventSchedule(
        duration_min=7.0 * 1440.0,
        events=(
            PowerEvent(60.0, {"legs": 120.0}),
            PowerEvent(120.0, {"legs": 0.0}),
            PowerEvent(2580.0, {"legs": 120.0}),
            PowerEvent(2640.0, {"legs": 0.0}),
        ),
    )
    model = compile_event_model(sched)
    mc_base = simulate_event_schedule_mc(
        sched, n_samples=12, seed=11, model=model,
        use_biophysical_prior=True, use_structural_prior=False,
    )
    mc_full = simulate_event_schedule_mc(
        sched, n_samples=12, seed=11, model=model,
        use_biophysical_prior=True, use_structural_prior=True,
    )
    assert len(mc_full["structural_draws"]) >= 5
    for key, vals in mc_full["structural_draws"].items():
        assert len(vals) == 12
    assert mc_full["mc_fold_ci"]["H_SV_scale"]["std"] > 0.0
    assert mc_full["mc_fold_ci"]["H_SV_scale"]["std"] >= mc_base["mc_fold_ci"]["H_SV_scale"]["std"]


def test_repeating_event_matches_unrolled_events():
    unrolled = EventSchedule(
        duration_min=7.0 * 1440.0,
        events=(
            PowerEvent(60.0, {"legs": 120.0}),
            PowerEvent(120.0, {"legs": 0.0}),
            PowerEvent(2580.0, {"legs": 120.0}),
            PowerEvent(2640.0, {"legs": 0.0}),
            PowerEvent(5100.0, {"legs": 120.0}),
            PowerEvent(5160.0, {"legs": 0.0}),
        ),
    )
    compact = EventSchedule(
        duration_min=7.0 * 1440.0,
        events=(),
        repeating_events=(
            RepeatingEvent(60.0, 2520.0, 3, {"legs": 120.0}),
            RepeatingEvent(120.0, 2520.0, 3, {"legs": 0.0}),
        ),
    )
    res_u = simulate_event_schedule(unrolled)
    res_c = simulate_event_schedule(compact)
    for k in ("M_legs_Slow_V_mito_scale", "M_legs_Fast_V_mito_scale", "B_PV_scale", "B_RBCV_scale", "H_SV_scale"):
        assert res_c["final_state"][k] == pytest.approx(res_u["final_state"][k], rel=1e-3)


def test_progressive_overload_scales_power_live_vs_fixed_baseline():
    prog_fixed = TrainingProgram(
        name="fixed",
        phases=[TrainingPhase(name="Cyc", weeks=4.0, modality="cycling", aerobic_sessions_per_week=5, aerobic_duration_min=30.0, aerobic_intensity=0.72, progressive_overload=False)],
    )
    prog_prog = TrainingProgram(
        name="progressive",
        phases=[TrainingPhase(name="Cyc", weeks=4.0, modality="cycling", aerobic_sessions_per_week=5, aerobic_duration_min=30.0, aerobic_intensity=0.72, progressive_overload=True)],
    )
    sched_fixed = EventSchedule.from_training_program(prog_fixed)
    sched_prog = EventSchedule.from_training_program(prog_prog)
    assert any(rev.scale_mode == "aerobic" for rev in sched_prog.repeating_events)
    assert all(rev.scale_mode == "fixed" for rev in sched_fixed.repeating_events)

    res_fixed = simulate_event_schedule(sched_fixed)
    res_prog = simulate_event_schedule(sched_prog)
    assert res_prog["final_state"]["M_legs_Fast_V_mito_scale"] > res_fixed["final_state"]["M_legs_Fast_V_mito_scale"] + 0.03
