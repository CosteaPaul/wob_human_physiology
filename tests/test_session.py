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


def test_compressed_session_has_one_metabolic_history_per_segment():
    fast = load_session_model()
    species = fast.model.getFloatingSpeciesIds()
    assert not any("_Slow_" in key or "_Fast_" in key for key in species)
    assert "M_legs_Whole_PCr" in species
    values = []
    for fraction in (0.25, 0.75):
        fast.resetAll()
        fast["M_legs_alpha_slow"] = fraction
        net = integrate_session(fast, [AcuteStep(100, 5)], MODALITY_SHARES["cycling"], recovery_min=0)
        assert "M_legs_Whole_S_cell_biogen" in net
        assert not any("_Slow_" in key or "_Fast_" in key for key in net)
        values.append((fast["M_legs_Whole_N_mito"], fast["M_legs_PCr_total"]))
        assert fast["M_legs_PCr_total"] + fast["M_legs_Whole_Cr"] == pytest.approx(35.75)
    assert values[1][0] > values[0][0]
    assert values[1][1] > values[0][1]


def test_explicit_paired_training_preserves_both_session_histories():
    model = load_adaptation_model(compressed=False)
    program = TrainingProgram("paired", [
        TrainingPhase(weeks=1/7, work_sec=20, rest_sec=10, reps=4,
                      aerobic_sessions_per_week=7, power_watts=200),
    ])
    result = simulate_training_program(program, r_adapt=model)
    assert not model._session_model._compressed
    for pool in ("Slow", "Fast"):
        assert f"M_legs_{pool}_PCr" in model._session_model.model.getFloatingSpeciesIds()
        assert np.isfinite(result["final_state"][f"M_legs_{pool}_V_mito"])


def test_compressed_training_couples_one_tissue_and_preserves_phenotype():
    slow = load_adaptation_model()
    assert 0 < slow["M_legs_theta_lt1"] < slow["theta_cp"]
    program = TrainingProgram("mixed", [
        TrainingPhase(weeks=2/7, work_sec=20, rest_sec=10, reps=4,
                      aerobic_sessions_per_week=7, power_watts=200),
        TrainingPhase(weeks=1, resistance_load={"legs": 0.8}, resistance_sets_norm={"legs": 1}),
    ])
    run = simulate_training_program_mc(program, r_adapt=slow, n_samples=2,
                                       initial_state={"M_legs_alpha_slow": 0.65})
    assert not any("_Slow_" in k or "_Fast_" in k for k in run["trajectory"])
    assert run["phase_snapshots"][0]["M_legs_V_mito_total"] > 1
    assert run["final_state"]["M_legs_A_CSA_total"] > 1
    assert np.ptp(run["mc_fold_ci"]["M_legs_V_mito_total"]["samples"]) > 0
    fast = apply_adaptation_to_metabolic_model(run, slow._session_model)
    assert fast["M_legs_alpha_slow"] == pytest.approx(0.65)
    assert fast["M_legs_Whole_V_mito_scale"] == pytest.approx(run["final_state"]["M_legs_V_mito_total"])
    with pytest.raises(ValueError, match="fibre-specific"):
        simulate_training_program(program, r_adapt=slow, tracked_keys=["M_legs_Fast_V_mito"])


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
    assert not np.isclose(steady["M_legs_Whole_S_cell_biogen"], sprint["M_legs_Whole_S_cell_biogen"])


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
    result = simulate_training_program(program, steps_per_day=1, tracked_keys=[
        "M_legs_Whole_V_mito", "work_o2_l_day", "recovery_o2_l_day", "hr_reserve_dose",
        "glycolytic_dose", "E_exercise", "BMR_kcal_day",
    ])
    trajectory = result["trajectory"]
    mito = trajectory["M_legs_Whole_V_mito"]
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
            tracked_keys=["work_o2_l_day", "M_legs_Whole_biogen_dose"],
        )["final_state"]

    initial = run(1.0)
    altered = run(0.7)
    assert initial["work_o2_l_day"] > 0
    assert not np.isclose(initial["M_legs_Whole_biogen_dose"], altered["M_legs_Whole_biogen_dose"])
    assert run(1.0) == pytest.approx(initial)


@pytest.mark.parametrize("spec", [dict(work_sec=20), dict(work_sec=20, rest_sec=-1, reps=2),
                                  dict(work_sec=20, rest_sec=10, reps=1.5)])
def test_invalid_intervals(spec):
    with pytest.raises(ValueError, match="Intervals"):
        TrainingPhase(**spec)
