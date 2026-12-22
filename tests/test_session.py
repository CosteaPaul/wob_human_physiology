import numpy as np
import pytest

from wob_physio.acute import AcuteStep
from wob_physio.diagnostics import diagnostic_battery
from wob_physio.model import load_global_model
from wob_physio.session import (
    BED_REST_STEPS,
    HABITUAL_DAILY_STEPS,
    integrate_session,
    load_session_model,
    measure_acute_vo2max,
    simulate_acute_turnover,
)
from wob_physio.training import (
    MODALITY_SHARES, TrainingPhase, TrainingProgram, apply_adaptation_to_metabolic_model,
    simulate_acute_training_program, simulate_training_program, simulate_training_program_mc,
)


def test_default_training_preserves_both_session_histories():
    program = TrainingProgram("paired", [
        TrainingPhase(weeks=1/7, work_sec=20, rest_sec=10, reps=4,
                      aerobic_sessions_per_week=7, power_watts=200),
    ])
    result = simulate_training_program(program)
    for pool in ("Slow", "Fast"):
        assert np.isfinite(result["final_state"][f"M_legs_{pool}_V_mito"])
    assert result["final_state"]["M_legs_Slow_V_mito"] != result["final_state"]["M_legs_Fast_V_mito"]


def test_selective_growth_changes_area_not_reference_composition():
    program = TrainingProgram("growth", [TrainingPhase(weeks=1, modality="rest")])
    result = simulate_training_program(program, initial_state={
        "M_legs_alpha_slow": 0.6, "M_legs_Fast_A_CSA": 1.5,
    })
    assert result["initial_state"]["M_legs_A_CSA_total"] == pytest.approx(1.2)
    state = result["final_state"]
    assert state["M_legs_alpha_slow"] == pytest.approx(0.6)
    acute = apply_adaptation_to_metabolic_model(state)
    assert acute["M_legs_slow_area_fraction"] == pytest.approx(state["M_legs_slow_area_fraction"], rel=1e-3)
    assert acute["M_legs_Fiber_CSA_um2"] / 4500.0 == pytest.approx(state["M_legs_A_CSA_total"], rel=1e-3)
    acute["M_legs_Fast_PCr"] = 10
    s_frac = float(acute["M_legs_slow_area_fraction"])
    assert acute["M_legs_PCr_total"] == pytest.approx(s_frac * acute["M_legs_Slow_PCr"] + (1.0 - s_frac) * 10.0)


def test_same_mitochondrial_volume_different_fibre_distribution():
    r = load_global_model()
    r.resetAll()
    r["M_legs_Slow_V_mito_um2"] = 274.5
    r["M_legs_Fast_V_mito_um2"] = 112.5
    vol0 = float(r["M_legs_V_mito_um2"])
    # Shift mitochondria from Fast to Slow keeping total V_mito_um2 constant
    r["M_legs_Fast_V_mito_um2"] = 56.25
    r["M_legs_Slow_V_mito_um2"] = 274.5 + 56.25
    assert float(r["M_legs_V_mito_um2"]) == pytest.approx(vol0)
    assert float(r["M_legs_Slow_Vv_mito_pct"]) > float(r["M_legs_Fast_Vv_mito_pct"])


def test_traced_redox_integrals_reconstruct_unsampled_day_one_dose():
    bouts, week = diagnostic_battery()
    rest = bouts[bouts.protocol == "rest"]
    assert rest.excess_bout.abs().max() < 1e-6
    assert rest.leg_water_min_contractile_l.eq(0).all()
    endurance = bouts[bouts.protocol == "30min 65%"]
    leg = endurance.iloc[0]
    assert leg.leg_water_min_contractile_l > leg.leg_water_min_all_atp_l
    assert len(week) >= 2


def test_net_impulses_recovery_and_equal_work_intervals():
    model = load_session_model()

    def run(steps, recovery=30):
        model.resetAll()
        return integrate_session(model, steps, MODALITY_SHARES["rowing"], recovery)

    rest = run([AcuteStep(0, 60)])
    # Slow structural states (plasma volume, ventricular chamber) drift slightly toward their
    # zero-activity equilibrium during seated rest, so HR net impulse is bounded relative to the
    # ~5,000 beats integrated (< 0.01%), while every other signal stays at the strict bound.
    assert abs(rest["HR"]) < 0.5
    assert max(abs(v) for k, v in rest.items() if k != "HR") < 0.002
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
    model = load_global_model()
    model.resetAll()
    model["UseSegmentPowers"] = 1.0
    model["P_legs"] = 200.0
    for seg in ("lower_back", "upper_back", "arms"):
        model[f"P_{seg}"] = 0.0
    g0_legs = float(model["M_legs_Glycogen_mmol_kg_dw"])
    g0_arms = float(model["M_arms_Glycogen_mmol_kg_dw"])
    g0_body = float(model["Body_Glycogen_mmol_kg_dw"])
    model.simulate(0.0, 20.0, 21)
    d_legs = g0_legs - float(model["M_legs_Glycogen_mmol_kg_dw"])
    d_arms = g0_arms - float(model["M_arms_Glycogen_mmol_kg_dw"])
    d_body = g0_body - float(model["Body_Glycogen_mmol_kg_dw"])
    assert d_legs > 5.0
    assert abs(d_arms) < 0.5
    assert d_body == pytest.approx(float(model["water_legs"]) * d_legs, rel=0.05)


def test_interval_feedback_and_rest_transition():
    program = TrainingProgram.from_dict({"phases": [
        dict(weeks=2/7, work_sec=20, rest_sec=10, reps=8, power_watts=400,
             aerobic_sessions_per_week=7, aerobic_duration_min=0),
        dict(weeks=1/7, modality="rest"),
    ]})
    result = simulate_training_program(program, tracked_keys=[
        "M_legs_Slow_V_mito", "M_legs_Fast_V_mito", "BMR_kcal_day", "TDEE_kcal_day",
    ])
    tr_snap, rest_snap = result["phase_snapshots"]
    init_snap = result["initial_state"]
    for pool in ("Slow", "Fast"):
        k = f"M_legs_{pool}_V_mito"
        assert tr_snap[k] > init_snap[k]
        assert rest_snap[k] < tr_snap[k]
    assert tr_snap["TDEE_kcal_day"] > tr_snap["BMR_kcal_day"]


def test_continuous_session_reuse_does_not_carry_state_between_draws():
    phase = TrainingPhase(weeks=1/7, aerobic_sessions_per_week=3, power_watts=150,
                          aerobic_duration_min=60)
    program = TrainingProgram("steady", [phase])

    def run(quality):
        return simulate_training_program(
            program,
            initial_state={"M_legs_Slow_Q_mito": quality, "M_legs_Fast_Q_mito": quality},
            tracked_keys=["M_legs_Slow_V_mito", "M_legs_Fast_V_mito", "VO2_max_scale"],
        )["final_state"]

    initial = run(1.0)
    altered = run(0.7)
    assert not np.isclose(initial["M_legs_Slow_V_mito"], altered["M_legs_Slow_V_mito"])
    assert run(1.0) == pytest.approx(initial)


@pytest.mark.parametrize("spec", [dict(work_sec=20), dict(work_sec=20, rest_sec=-1, reps=2),
                                  dict(work_sec=20, rest_sec=10, reps=1.5)])
def test_invalid_intervals(spec):
    with pytest.raises(ValueError, match="Intervals"):
        TrainingPhase(**spec)


def test_zero_excitation_bed_rest_emerges_directly_from_acute_muscle_model():
    """Running main.ant with zero excitation (4 hours or 42 days) drives smooth disuse decay
    in V_mito_um2 and Fiber_CSA_um2 with no adaptation.ant involvement."""
    res_4h = simulate_acute_turnover(steps=[AcuteStep(0.0, 240.0)])
    assert res_4h["duration_min"] == pytest.approx(240.0)
    assert res_4h["final_state"]["M_legs_V_mito_um2"] < res_4h["initial_state"]["M_legs_V_mito_um2"]
    assert res_4h["final_state"]["M_legs_Fiber_CSA_um2"] < res_4h["initial_state"]["M_legs_Fiber_CSA_um2"]

    res_42d = simulate_acute_turnover(days=42.0, day_protocols=[(1.0, BED_REST_STEPS)])
    init0 = res_42d["initial_state"]
    fin = res_42d["final_state"]
    assert 0.65 < fin["M_legs_V_mito_um2"] / init0["M_legs_V_mito_um2"] < 0.78
    assert 0.78 < fin["M_legs_Fiber_CSA_um2"] / init0["M_legs_Fiber_CSA_um2"] < 0.88
    assert 0.80 < fin["M_legs_Vv_mito_pct"] / init0["M_legs_Vv_mito_pct"] < 0.90


def test_acute_driven_endurance_training_and_detraining_without_adaptation_ant():
    """Habitual daily life, endurance cycling biogenesis (Fast > Slow), and detraining back to
    ambulatory baseline all emerge directly from main.ant's live cellular turnover ODEs."""
    cyc_shares = MODALITY_SHARES["cycling"]
    amb = simulate_acute_turnover(
        days=42.0,
        day_protocols=[(1.0, HABITUAL_DAILY_STEPS)],
        chunk_days=7.0,
    )["final_state"]

    workout_day = (*HABITUAL_DAILY_STEPS, (170.0, 30.0, cyc_shares, 0.35))
    trained = simulate_acute_turnover(
        days=42.0,
        day_protocols=[(5.0 / 7.0, workout_day), (2.0 / 7.0, HABITUAL_DAILY_STEPS)],
        chunk_days=7.0,
    )["final_state"]

    slow_gain = trained["M_legs_Slow_V_mito_um2"] / amb["M_legs_Slow_V_mito_um2"]
    fast_gain = trained["M_legs_Fast_V_mito_um2"] / amb["M_legs_Fast_V_mito_um2"]
    vv_gain = trained["M_legs_Vv_mito_pct"] / amb["M_legs_Vv_mito_pct"]
    csa_ratio = trained["M_legs_Fiber_CSA_um2"] / amb["M_legs_Fiber_CSA_um2"]

    assert 1.15 < vv_gain < 1.55
    assert fast_gain > slow_gain > 1.10
    assert 0.95 < csa_ratio < 1.16

    # Detraining back to habitual daily life decays V_mito toward ambulatory (not bed rest)
    detrained = simulate_acute_turnover(
        days=42.0,
        day_protocols=[(1.0, HABITUAL_DAILY_STEPS)],
        chunk_days=7.0,
        initial_state={
            k: v for k, v in trained.items()
            if k.endswith(("_V_mito_um2", "_Fiber_CSA_um2", "_Q_mito"))
        },
    )["final_state"]
    assert amb["M_legs_V_mito_um2"] < detrained["M_legs_V_mito_um2"] < trained["M_legs_V_mito_um2"] - 30.0


def test_acute_vo2max_modality_hyperoxia_cooling_and_capillarity():
    """Emergent VO2max measured directly in main.ant captures modality hierarchy,
    hemoglobin-saturated hyperoxia/hypoxia, Q10 muscle/core cooling, and capillary diffusion."""
    from wob_physio.model import load_global_model

    r = load_global_model()
    row = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["rowing"], body_mass_kg=75.0)
    cyc = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["cycling"], body_mass_kg=75.0)
    arm = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["arm_crank"], body_mass_kg=75.0)
    assert row["vo2_max_l_min"] > cyc["vo2_max_l_min"] > arm["vo2_max_l_min"]
    assert row["bottleneck"] == "central_delivery"
    assert arm["bottleneck"] == "peripheral_mitochondrial"
    assert row["vo2_max_rel_ml_kg_min"] == pytest.approx(1000.0 * row["vo2_max_l_min"] / 75.0)

    # Hemoglobin-saturated hyperoxia (+6..13% in whole-body work) and hypoxia decline
    hyp = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["rowing"], fio2_mod=1.25)
    lox = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["rowing"], fio2_mod=0.74)
    assert 1.06 < hyp["vo2_max_l_min"] / row["vo2_max_l_min"] < 1.13
    assert lox["vo2_max_l_min"] / row["vo2_max_l_min"] < 0.80

    # Q10 local leg cooling (30 C, core 37 C) and whole-body hypothermia (core 35 C, muscle 30 C)
    norm_fick = measure_acute_vo2max(model=r, shares=MODALITY_SHARES["rowing"], use_fick=True)
    cool_wb = measure_acute_vo2max(
        model=r, shares=MODALITY_SHARES["rowing"], use_fick=True, t_core_c=35.0, t_muscle_c=30.0
    )
    cool_legs = measure_acute_vo2max(
        model=r, shares=MODALITY_SHARES["cycling"], local_dt_c={"legs": -7.0}
    )
    assert cool_wb["vo2_max_l_min"] < 0.85 * norm_fick["vo2_max_l_min"]
    assert cool_wb["hr_peak_bpm"] < norm_fick["hr_peak_bpm"] - 10.0
    assert cool_legs["vo2_max_l_min"] < 0.85 * cyc["vo2_max_l_min"]

    # Capillary density improves peripheral O2 transfer in cycling
    cap_up = measure_acute_vo2max(
        model=r, shares=MODALITY_SHARES["cycling"], state={"M_legs_Cap_density": 1.30}
    )
    assert cap_up["vo2_max_l_min"] > cyc["vo2_max_l_min"]


def test_acute_training_program_end_to_end():
    """Unified acute-first TrainingProgram pathway runs bed rest, endurance + detraining,
    and heavy resistance hypertrophy directly in main.ant (zero adaptation.ant)."""
    from wob_physio.model import load_global_model

    r = load_global_model()

    # 1. Bed rest unloading (6 wk = 42 d)
    br_res = simulate_acute_training_program(
        TrainingProgram("Bed rest", [TrainingPhase(name="bed_rest", weeks=6.0, modality="bed_rest")]),
        model=r,
        measure_vo2max=False,
    )
    br0, br = br_res["initial_state"], br_res["final_state"]
    assert 0.65 < br["M_legs_V_mito_um2"] / br0["M_legs_V_mito_um2"] < 0.78
    assert 0.78 < br["M_legs_Fiber_CSA_um2"] / br0["M_legs_Fiber_CSA_um2"] < 0.88

    # 2. Habitual baseline (6 wk)
    amb_res = simulate_acute_training_program(
        TrainingProgram("Habitual", [TrainingPhase(name="amb", weeks=6.0, modality="rest")]),
        model=r,
        measure_vo2max=False,
    )
    amb0, amb = amb_res["initial_state"], amb_res["final_state"]
    assert 0.90 < amb["M_legs_V_mito_um2"] / amb0["M_legs_V_mito_um2"] < 1.15
    assert 0.90 < amb["M_legs_Fiber_CSA_um2"] / amb0["M_legs_Fiber_CSA_um2"] < 1.10

    # 3. Endurance cycling (6 wk) -> habitual detraining (6 wk) with emergent VO2max
    end_res = simulate_acute_training_program(
        TrainingProgram(
            "Endurance+Detrain",
            [
                TrainingPhase(
                    name="train",
                    weeks=6.0,
                    modality="cycling",
                    aerobic_sessions_per_week=5.0,
                    aerobic_duration_min=30.0,
                    aerobic_intensity=0.78,
                ),
                TrainingPhase(name="detrain", weeks=6.0, modality="rest"),
            ],
        ),
        model=r,
        measure_vo2max=True,
    )
    init_s = end_res["initial_state"]
    tr_s = end_res["phase_snapshots"][0]
    det_s = end_res["phase_snapshots"][1]
    assert tr_s["M_legs_V_mito_um2"] / amb["M_legs_V_mito_um2"] > 1.15
    assert 0.96 < tr_s["M_legs_Fiber_CSA_um2"] / amb["M_legs_Fiber_CSA_um2"] < 1.18
    assert tr_s["VO2_max_l_min"] > init_s["VO2_max_l_min"] * 1.05
    assert det_s["M_legs_V_mito_um2"] < tr_s["M_legs_V_mito_um2"] - 25.0
    assert det_s["VO2_max_l_min"] < tr_s["VO2_max_l_min"] - 0.10

    # 4. Heavy leg resistance (6 wk) drives myofibrillar hypertrophy relative to habitual life
    rt = simulate_acute_training_program(
        TrainingProgram(
            "Resistance",
            [
                TrainingPhase(
                    name="rt",
                    weeks=6.0,
                    modality="rest",
                    resistance_load={"legs": 0.85},
                    resistance_sets_norm={"legs": 1.0},
                )
            ],
        ),
        model=r,
        measure_vo2max=False,
    )["final_state"]
    assert rt["M_legs_Fiber_CSA_um2"] / amb["M_legs_Fiber_CSA_um2"] > 1.03
    assert (rt["M_legs_Vv_mito_pct"] / amb["M_legs_Vv_mito_pct"]) < (rt["M_legs_V_mito_um2"] / amb["M_legs_V_mito_um2"])
