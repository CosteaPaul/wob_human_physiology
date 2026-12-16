import numpy as np
import pytest

from wob_physio.acute import AcuteStep
from wob_physio.diagnostics import diagnostic_battery
from wob_physio.model import load_adaptation_model
from wob_physio.session import integrate_session, load_session_model
from wob_physio.training import (
    MODALITY_SHARES, TrainingPhase, TrainingProgram, apply_adaptation_to_metabolic_model,
    simulate_training_program, simulate_training_program_mc,
)


def test_default_training_preserves_both_session_histories():
    model = load_adaptation_model()
    program = TrainingProgram("paired", [
        TrainingPhase(weeks=1/7, work_sec=20, rest_sec=10, reps=4,
                      aerobic_sessions_per_week=7, power_watts=200),
    ])
    result = simulate_training_program(program, r_adapt=model)
    for pool in ("Slow", "Fast"):
        assert f"M_legs_{pool}_PCr" in model._session_model.model.getFloatingSpeciesIds()
        assert np.isfinite(result["final_state"][f"M_legs_{pool}_V_mito"])
    assert result["final_state"]["M_legs_Slow_V_mito"] != result["final_state"]["M_legs_Fast_V_mito"]


def test_selective_growth_changes_area_not_reference_composition():
    model = load_adaptation_model(sync_from_muscle=False)
    program = TrainingProgram("growth", [TrainingPhase(weeks=1, modality="rest")])
    result = simulate_training_program(program, r_adapt=model, initial_state={
        "M_legs_alpha_slow": 0.6, "M_legs_Fast_A_CSA": 1.5, "M_legs_Fast_A_CSA_basal": 1.5,
    })
    assert result["initial_state"]["M_legs_A_CSA_total"] == pytest.approx(1.2)
    state = result["final_state"]
    assert state["M_legs_alpha_slow"] == pytest.approx(0.6)
    assert state["M_legs_slow_area_fraction"] == pytest.approx(0.5)
    acute = apply_adaptation_to_metabolic_model(state)
    assert acute["M_legs_slow_area_fraction"] == pytest.approx(0.5)
    assert acute["M_legs_CSA_scale"] == pytest.approx(state["M_legs_A_CSA_total"])
    acute["M_legs_Fast_PCr"] = 10
    assert acute["M_legs_PCr_total"] == pytest.approx(0.5 * acute["M_legs_Slow_PCr"] + 5.0)


def test_same_mitochondrial_volume_different_fibre_distribution():
    model = load_adaptation_model(sync_from_muscle=False)
    for segment in ("legs", "lower_back", "upper_back", "arms"):
        model[f"eval_w_{segment}"] = float(segment == "legs")
    volume = model["M_legs_V_mito_total"]
    power = model["Maintained_Power_W"]
    model["M_legs_Fast_V_mito"] = 0.5
    model["M_legs_Slow_V_mito"] = 1 + 0.5 * model["M_legs_base_Fast_N_mito"] / model["M_legs_base_Slow_N_mito"]
    assert model["M_legs_V_mito_total"] == pytest.approx(volume)
    assert model["Maintained_Power_W"] < power


def test_traced_redox_integrals_reconstruct_unsampled_day_one_dose():
    bouts, week = diagnostic_battery()
    rest = bouts[bouts.protocol == "rest"]
    assert rest.excess_bout.abs().max() < 1e-6
    assert rest.leg_water_min_contractile_l.eq(0).all()
    endurance = bouts[bouts.protocol == "30min 65%"]
    first = week[(week.day == 1) & week.direct].iloc[0]
    assert first.P_legs == pytest.approx(0.9 * endurance.watts.iloc[0])
    leg = endurance.iloc[0]
    assert leg.leg_water_min_contractile_l > leg.leg_water_min_all_atp_l
    assert leg.leg_water_min_all_atp_l * leg.leg_atp_end_mM_min * 55 / 60 == pytest.approx(first.P_legs)
    net = (endurance.excess_bout + endurance.excess_recovery).mean()
    assert first.legs_ros_excess == pytest.approx(net * (4 / 7) / 30, rel=1e-4)


def test_net_impulses_recovery_and_equal_work_intervals():
    model = load_session_model()

    def run(steps, recovery=30):
        model.resetAll()
        return integrate_session(model, steps, MODALITY_SHARES["rowing"], recovery)

    rest = run([AcuteStep(0, 60)])
    assert max(map(abs, rest.values())) < 0.002
    phase = TrainingPhase(work_sec=20, rest_sec=10, reps=8)
    steps = phase.session_steps(400)
    assert len(steps) == 15
    sprint = run(steps)
    work = run(steps, 0)
    assert sprint["recovery_o2_l"] > 0
    assert sprint["total_VO2_flux"] - work["total_VO2_flux"] == pytest.approx(sprint["recovery_o2_l"])
    duration = sum(s.duration_min for s in steps)
    steady = run([AcuteStep(400 * 8 / 3 / duration, duration)])
    for pool in ("Slow", "Fast"):
        key = f"M_legs_{pool}_S_cell_biogen"
        assert not np.isclose(steady[key], sprint[key])


def test_isolated_leg_work_draws_only_on_leg_share_of_systemic_glycogen():
    model = load_adaptation_model()
    model["P_legs"] = model["M_legs_base_MaxPower"]
    for seg in ("lower_back", "upper_back", "arms"):
        model[f"P_{seg}"] = 0
    assert model["legs_GlycoFlux"] > 0
    assert model["Active_GlycoFlux"] == pytest.approx(model["legs_w_mass"] * model["legs_GlycoFlux"])


def test_interval_feedback_and_rest_transition():
    program = TrainingProgram.from_dict({"phases": [
        dict(weeks=2/7, work_sec=20, rest_sec=10, reps=8, power_watts=400,
             aerobic_sessions_per_week=7, aerobic_duration_min=0),
        dict(weeks=1/7, modality="rest"),
    ]})
    result = simulate_training_program(program, steps_per_day=1, session_update_days=1.0, tracked_keys=[
        "M_legs_Slow_V_mito", "M_legs_Fast_V_mito", "work_o2_l_day", "recovery_o2_l_day", "hr_reserve_dose",
        "glycolytic_dose", "E_exercise", "BMR_kcal_day",
    ])
    trajectory = result["trajectory"]
    for pool in ("Slow", "Fast"):
        mito = trajectory[f"M_legs_{pool}_V_mito"]
        assert mito[0] < mito[1] < mito[2] > mito[3]
    for key in ("work_o2_l_day", "recovery_o2_l_day", "hr_reserve_dose", "glycolytic_dose"):
        values = trajectory[key]
        assert values[1] > 0 and values[2] > 0 and values[3] == 0
    assert not np.isclose(*trajectory["work_o2_l_day"][1:3])
    oxygen = trajectory["work_o2_l_day"] + trajectory["recovery_o2_l_day"]
    np.testing.assert_allclose(trajectory["E_exercise"] * trajectory["BMR_kcal_day"], 4.86 * oxygen)


def test_continuous_session_reuse_does_not_carry_state_between_draws():
    slow = load_adaptation_model()
    phase = TrainingPhase(weeks=1/7, aerobic_sessions_per_week=3, power_watts=150,
                          aerobic_duration_min=60, direct_session=True)
    program = TrainingProgram("steady", [phase])

    def run(quality):
        return simulate_training_program(
            program, r_adapt=slow, initial_state={"legs_Q_mito": quality},
            tracked_keys=["work_o2_l_day", "M_legs_Slow_biogen_dose", "M_legs_Fast_biogen_dose"],
        )["final_state"]

    initial = run(1.0)
    altered = run(0.7)
    assert initial["work_o2_l_day"] > 0
    for pool in ("Slow", "Fast"):
        key = f"M_legs_{pool}_biogen_dose"
        assert not np.isclose(initial[key], altered[key])
    assert run(1.0) == pytest.approx(initial)


@pytest.mark.parametrize("spec", [dict(work_sec=20), dict(work_sec=20, rest_sec=-1, reps=2),
                                  dict(work_sec=20, rest_sec=10, reps=1.5)])
def test_invalid_intervals(spec):
    with pytest.raises(ValueError, match="Intervals"):
        TrainingPhase(**spec)
