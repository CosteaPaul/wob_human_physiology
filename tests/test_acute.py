import numpy as np
import pytest

from wob_physio.acute import (
    ACUTE_OUTPUTS,
    AcuteObservation,
    AcuteStep,
    contraction_atp_rate,
    resolve_fick_vo2max_prior,
    sample_biophysical_prior,
    sample_fick_population_prior,
    simulate_acute_mc,
)
from wob_physio.model import load_global_model
from wob_physio.session import load_session_model


def test_compressed_acute_ensemble_uses_whole_muscle_priors():
    draws = sample_biophysical_prior(3, compressed=True)
    assert not any("_Slow_" in key or "_Fast_" in key for key in draws)
    run = simulate_acute_mc([AcuteStep(100, 3)], draws, compressed=True)
    pcr = run["samples"][:, 0, ACUTE_OUTPUTS.index("M_legs_PCr_total")]
    assert np.ptp(pcr) > 0 and np.all((0 < pcr) & (pcr < 26))


def test_contraction_cost_integrates_force_time_and_positive_work():
    # Same force-time integral and positive work at different durations.
    for duration in (1, 4):
        rate = contraction_atp_rate(tension_cost_w=20 / duration, positive_work_w=30 / duration,
                                    atp_j_per_mmol=50, basal_mmol_s=0.1)
        assert (rate - 0.1) * duration == pytest.approx(1)
    assert contraction_atp_rate(tension_cost_w=20, positive_work_w=0, atp_j_per_mmol=50) == 0.4
    with pytest.raises(ValueError, match="positive work"):
        contraction_atp_rate(tension_cost_w=20, positive_work_w=-30, atp_j_per_mmol=50)


def test_whole_cost_increases_with_drive_only_for_mixed_phenotypes():
    r = load_global_model(compressed=True)
    r["M_legs_UseDirectDrive"] = 1
    for slow in (0, 0.5, 1):
        r["M_legs_alpha_slow"] = slow
        costs = []
        for drive in (0.2, 0.6, 1):
            r["M_legs_u_direct"] = drive
            costs.append((r["M_legs_Whole_J_myosin"] + r["M_legs_Whole_J_pump_ATP"]) / drive)
        if slow == 0.5:
            assert costs[0] < costs[1] < costs[2]
        else:
            assert costs == pytest.approx([costs[0]] * 3)
        assert costs[-1] == pytest.approx(slow * 9.5 + (1 - slow) * 48)


def test_whole_force_tracks_phosphorylation_at_fixed_drive_and_phosphate():
    r = load_global_model(compressed=True)
    r["M_legs_UseDirectDrive"] = 1
    r["M_legs_u_direct"] = 1
    r["M_legs_Whole_Pi"] = 12
    r["M_legs_Whole_ADP"] = 0.06
    depleted = r["M_legs_Force_norm"]
    r["M_legs_Whole_ADP"] = 0.03
    assert 0 < depleted < r["M_legs_Force_norm"] < 1
    r["M_legs_Whole_ATP"] = 0
    assert r["M_legs_Force_norm"] == 0


def test_whole_glycogen_yield_and_non_pyruvate_respiration():
    r = load_global_model(compressed=True)
    r["M_legs_Whole_ADP"] = 0.06
    r["M_legs_Whole_PDHa"] = 0
    assert r["M_legs_Whole_J_lac_prod"] > 0
    assert r["M_legs_Whole_J_gly_ATP"] == pytest.approx(1.5 * r["M_legs_Whole_J_lac_prod"])
    assert r["M_legs_Whole_J_lac_ox"] == 0
    assert r["M_legs_Whole_j_mito_act"] > 0
    r["GlobalPower"] = 0
    assert r["M_legs_Whole_J_gly_ATP"] == 0


def test_mrs_baseline_preserves_resting_equilibrium_across_session_reset():
    r = load_session_model(closed_loop=True)
    r.simulate(0, 1, 2)
    r.resetAll()
    r["GlobalPower"] = 0
    pcr, pi, atp = (r[f"M_legs_{name}_total"] for name in ("PCr", "Pi", "ATP"))
    assert 3.81 <= pcr / atp <= 5.80
    assert 0.33 <= pi / atp <= 0.60
    assert 0.09 <= pi / pcr <= 0.13
    assert 32 <= pcr + r["M_legs_Whole_Cr"] <= 43
    assert r["M_legs_Whole_J_CK"] == pytest.approx(0)
    r.simulate(0, 5, 2)
    assert r["M_legs_PCr_total"] == pytest.approx(pcr)
    assert r["M_legs_Pi_total"] == pytest.approx(pi)


@pytest.mark.parametrize(("mrs_baseline", "target"), [(False, 129), (True, 158)])
def test_closed_loop_compensates_then_reports_local_failure(mrs_baseline, target):
    r = load_session_model(closed_loop=True, mrs_baseline=mrs_baseline)
    r.resetAll()
    r["UseSegmentPowers"] = 1
    for seg in ("lower_back", "upper_back", "arms"):
        r[f"P_{seg}"] = 0
    r["P_legs"] = target
    drive = r["M_legs_drive"]
    cost = r["M_legs_Whole_J_ATPase"] + r["M_legs_Whole_J_pump_ATP"]
    r.simulate(0, 1, 2)
    assert drive < r["M_legs_drive"] < 1
    assert r["supported_power_W"] == pytest.approx(target)
    assert r["M_legs_Whole_J_ATPase"] + r["M_legs_Whole_J_pump_ATP"] > cost
    r.simulate(1, 15, 2)
    assert r["M_legs_drive"] == 1
    assert 0 < r["M_legs_shortfall_W"] < target
    assert r["supported_power_W"] + r["M_legs_shortfall_W"] == pytest.approx(target)
    work_cost = r["M_legs_Whole_J_myosin"]
    r["P_legs"] = 300
    assert r["M_legs_Whole_J_myosin"] == pytest.approx(work_cost)


def test_closed_loop_sustains_moderate_load_despite_lactate_accumulation():
    r = load_global_model(closed_loop=True)
    r["UseSegmentPowers"] = 1
    for seg in ("lower_back", "upper_back", "arms"):
        r[f"P_{seg}"] = 0
    r["P_legs"] = 100
    trace = np.asarray(r.simulate(0, 15, 181, ["M_legs_delivered_W", "M_legs_Lac_intra"]))
    assert trace[-1, 1] > trace[0, 1]
    assert np.allclose(trace[:, 0], 100)
    drive = r["M_legs_drive"]
    r["M_legs_Lac_intra"] = 20
    assert r["M_legs_drive"] == pytest.approx(drive)
    r["M_legs_Whole_ADP"] *= 2
    assert r["M_legs_drive"] > drive


def test_closed_loop_direct_drive_preserves_tension_without_work():
    r = load_global_model(closed_loop=True)
    r["M_legs_UseDirectDrive"] = 1
    r["M_legs_u_direct"] = 0.5
    r["GlobalPower"] = 0
    pump = r["M_legs_Whole_J_pump_ATP"]
    tension = r["M_legs_Whole_J_myosin"]
    assert pump > 0 and tension > 0
    assert pump / (pump + tension) == pytest.approx(r["M_legs_Whole_activation_share"])
    r["GlobalPower"] = 450
    assert r["M_legs_drive"] == 0.5
    assert r["M_legs_delivered_W"] == pytest.approx(0.5 * r["M_legs_EffectiveMaxPower"])
    assert r["M_legs_Whole_J_pump_ATP"] == pytest.approx(pump)
    dynamic = pump + r["M_legs_Whole_J_myosin"]
    assert dynamic == pytest.approx(0.5 * r["M_legs_active_cost"])
    assert (pump + tension) / dynamic == pytest.approx(0.0202 / 0.0333)
    r["M_legs_Whole_shortening_fraction"] = 1
    assert r["M_legs_delivered_W"] == 0
    assert r["M_legs_Whole_J_myosin"] == 0


def test_energy_budget_uses_only_contractile_cost_and_local_work():
    with pytest.raises(ValueError, match="reduced activation"):
        load_global_model(energy_budget=True, reduced_activation=False)
    r = load_global_model(energy_budget=True, compressed=True)
    r.resetAll()
    r["UseSegmentPowers"] = 1
    for seg in ("legs", "lower_back", "upper_back", "arms"):
        r[f"P_{seg}"] = 0
        r[f"M_{seg}_UseDirectDrive"] = 1
        r[f"M_{seg}_u_direct"] = 1
    assert r["supported_power_W"] == 0
    r["P_legs"] = 200
    r["M_legs_alpha_slow"] = 0.75
    r["muscle_water_L"] = 20
    r["myosin_efficiency"] = 0.3
    r["ATP_J_per_mmol"] = 60
    expected = 20 * 0.48 * r["M_legs_Whole_J_myosin"] * 0.3
    assert 1 < expected < 200
    assert r["supported_power_W"] == pytest.approx(expected)
    r["P_legs"] = 1
    assert r["supported_power_W"] == pytest.approx(1)


def test_energy_budget_oxygen_matches_oxidative_reactions_during_sprint():
    r = load_session_model(energy_budget=True, compressed=True)
    r.resetAll()
    r["GlobalPower"] = 400
    r["muscle_water_L"] = 18
    r["ATP_per_O2"] = 4
    r.simulate(0, 0.25, 2)
    assert r["M_legs_Whole_J_gly_ATP"] > 0
    oxidative = 0
    for seg, fraction in zip(("legs", "lower_back", "upper_back", "arms"), (0.48, 0.22, 0.18, 0.12)):
        oxidative += 18 * fraction * r[f"M_{seg}_Whole_J_mito_ATP"]
    oxygen = r["total_VO2_flux"] - r["VO2_somatic_rest"]
    assert oxygen == pytest.approx(oxidative / 4 * 0.022414)
    assert r["raw_O2_dem"] >= r["total_VO2_flux"] - 1e-9


def test_reduced_activation_partitions_cost_without_calcium_feedback():
    r = load_global_model(compressed=False, reduced_activation=True)
    r.resetAll()
    r["M_legs_UseDirectDrive"] = 1
    for pool in ("Slow", "Fast"):
        prefix = f"M_legs_{pool}_"
        assert prefix + "Ca" not in r.model.getFloatingSpeciesIds()
        drive = f"M_legs_u_{pool.lower()}_direct"
        r[drive] = 0
        assert r[prefix + "J_ATPase"] == r[prefix + "J_basal"]
        assert r[prefix + "J_pump_ATP"] == 0
        r[drive] = 0.2
        pump = r[prefix + "J_pump_ATP"]
        myosin = r[prefix + "J_myosin"]
        assert pump > 0 and myosin > 0
        assert pump + myosin == pytest.approx(0.2 * r[prefix + "k_ATPase"])
        force = r[prefix + "f_force"]
        r[prefix + "shortening_fraction"] = 0.3
        assert r[prefix + "f_force"] < force
        assert r[prefix + "J_myosin"] > myosin
        assert r[prefix + "J_pump_ATP"] == pump
        r[prefix + "shortening_fraction"] = 0
        r[f"[{prefix}Pi]"] = 28
        assert r[prefix + "activation"] == pytest.approx(0.2)
        assert r[prefix + "f_force"] / force < r[prefix + "J_myosin"] / myosin < 1
        assert r[prefix + "J_SERCA"] == r[prefix + "J_Ca_release"] == 0
        r[f"[{prefix}ATP]"] = 0
        assert r[prefix + "J_ATPase"] == r[prefix + "J_pump_ATP"] == 0


def test_reduced_session_conserves_creatine_and_adenylates():
    with pytest.raises(ValueError, match="mutually exclusive"):
        load_session_model(measured_serca=True, reduced_activation=True)
    r = load_session_model(reduced_activation=True, compressed=True)
    r.resetAll()
    r["GlobalPower"] = 300
    keys = ["PCr", "Cr", "ATP", "ADP"]
    data = r.simulate(0, 5, 31, [f"[M_legs_Whole_{key}]" for key in keys])
    assert np.ptp(data[:, 0]) > 1
    for i in (0, 2):
        assert np.ptp(data[:, i] + data[:, i + 1]) < 1e-6


def test_joint_draws_propagate_and_step_observation_conditions_future():
    draws = {
        "M_legs_alpha_slow": np.linspace(0.35, 0.75, 40),
        "M_legs_mito_scale": np.full(40, 1.55),
        "VO2_max_cap": np.full(40, 4.8),
    }
    steps = [AcuteStep(200, 15), AcuteStep(255, 15)]
    prior = simulate_acute_mc(steps, draws)
    lac = ACUTE_OUTPUTS.index("[B_lactate]")
    observation = prior["samples"][20, 0, lac]
    sd = np.ptp(prior["samples"][:, 0, lac]) / 5
    result = simulate_acute_mc(
        steps, draws, [AcuteObservation(0, "[B_lactate]", observation, sd)]
    )
    assert result["samples"].shape == (40, 2, len(ACUTE_OUTPUTS))
    assert np.allclose(result["samples"], prior["samples"])
    assert np.isclose(result["weights"].sum(), 1)
    assert 2 < result["effective_sample_size"] < 40
    prior_width = prior["prior"][1]["[B_lactate]"]["ci95_hi"] - prior["prior"][1]["[B_lactate]"]["ci95_lo"]
    post_width = result["posterior"][1]["[B_lactate]"]["ci95_hi"] - result["posterior"][1]["[B_lactate]"]["ci95_lo"]
    assert 0 < post_width < prior_width
    prior_alpha = result["prior_parameters"]["M_legs_alpha_slow"]
    post_alpha = result["posterior_parameters"]["M_legs_alpha_slow"]
    assert post_alpha["ci95_hi"] - post_alpha["ci95_lo"] < prior_alpha["ci95_hi"] - prior_alpha["ci95_lo"]


def test_acute_input_validation_and_observation_noise():
    steps = [AcuteStep(100, 2)]
    draws = {"M_legs_alpha_slow": [0.4, 0.5, 0.6]}
    with pytest.raises(ValueError, match="same length"):
        simulate_acute_mc(steps, {**draws, "VO2_max_cap": [3.2, 3.2]})
    with pytest.raises(ValueError, match="SDs"):
        simulate_acute_mc(steps, draws, [AcuteObservation(0, "HR", 100, 0)])
    with pytest.raises(ValueError, match="fraction"):
        simulate_acute_mc(steps, {"M_legs_alpha_slow": [0.5, 1.1]})
    with pytest.raises(ValueError, match="controls"):
        simulate_acute_mc(steps, {"UseSegmentPowers": [0, 1]})
    result = simulate_acute_mc(steps, draws, measurement_sd={"HR": 2.0}, seed=10)
    hr = ACUTE_OUTPUTS.index("HR")
    assert not np.array_equal(result["samples"][:, :, hr], result["predictive_samples"][:, :, hr])
    assert np.array_equal(result["samples"][:, :, 0], result["predictive_samples"][:, :, 0])


def test_fick_vo2max_and_generative_priors_condition_acute_mc():
    r = load_global_model()
    assert np.isclose(float(r["VO2_max_fick"]), 3.218, atol=0.05)
    r["UseFickVO2max"] = 1.0
    r["H_SV_scale"] = 1.5
    assert np.isclose(float(r["eff_VO2_cap"]), 1.5 * float(r["VO2_max_fick"]) / 1.5, rtol=1e-4)

    pop_m = sample_fick_population_prior(40, sex="M", age_yr=26, fitness_z=2.0, seed=7)
    pop_f = sample_fick_population_prior(40, sex="F", age_yr=26, fitness_z=2.0, seed=7)
    assert np.mean(pop_m["derived"]["vo2max_rel_mL_kg_min"]) > np.mean(pop_f["derived"]["vo2max_rel_mL_kg_min"])

    bio = sample_biophysical_prior(40, center="model", seed=7)
    joint = {**bio, **pop_m["parameter_samples"]}
    steps = [AcuteStep(150, 8), AcuteStep(230, 8)]
    prior = simulate_acute_mc(steps, joint)
    lac_idx = ACUTE_OUTPUTS.index("[B_lactate]")
    obs_val = float(np.median(prior["samples"][:, 0, lac_idx]))
    obs_sd = max(0.3, float(np.std(prior["samples"][:, 0, lac_idx])) * 0.4)
    post = simulate_acute_mc(steps, joint, [AcuteObservation(0, "[B_lactate]", obs_val, obs_sd)])
    prior_w = prior["prior"][1]["[B_lactate]"]["ci95_hi"] - prior["prior"][1]["[B_lactate]"]["ci95_lo"]
    post_w = post["posterior"][1]["[B_lactate]"]["ci95_hi"] - post["posterior"][1]["[B_lactate]"]["ci95_lo"]
    assert post_w < prior_w

    young_m = resolve_fick_vo2max_prior(sex="M", age_yr=26, fitness_z=2.0, n_mc=500, seed=7)
    older_m = resolve_fick_vo2max_prior(sex="M", age_yr=65, fitness_z=2.0, n_mc=500, seed=7)
    young_f = resolve_fick_vo2max_prior(sex="F", age_yr=26, fitness_z=2.0, n_mc=500, seed=7)
    assert young_m.mean > older_m.mean
    assert young_m.mean > young_f.mean
    assert young_m.ci95_lo < young_m.mean < young_m.ci95_hi


def test_mct1_and_mct4_fluxes_are_km_decoupled():
    r = load_global_model(compressed=False)
    r["M_legs_Slow_lac"] = 12.0
    r["M_legs_Fast_lac"] = 30.0
    r["[M_legs_lactate]"] = 6.0

    j1_base = float(r["M_legs_j_mct1"])
    j4_base = float(r["M_legs_j_mct4"])
    assert j1_base > 0.0 and j4_base > 0.0

    # Perturbing Km_MCT1 must not alter MCT4 flux
    r["M_legs_Km_MCT1"] = 8.8
    assert np.isclose(float(r["M_legs_j_mct4"]), j4_base, rtol=1e-12, atol=1e-12)
    assert not np.isclose(float(r["M_legs_j_mct1"]), j1_base, rtol=1e-3)

    # Perturbing Km_MCT4 must not alter MCT1 flux
    r["M_legs_Km_MCT1"] = 4.4
    r["M_legs_Km_MCT4"] = 14.0
    assert np.isclose(float(r["M_legs_j_mct1"]), j1_base, rtol=1e-12, atol=1e-12)
    assert not np.isclose(float(r["M_legs_j_mct4"]), j4_base, rtol=1e-3)


def test_fick_vo2max_does_not_double_divide_sv_scale():
    r = load_global_model()
    r["UseFickVO2max"] = 1.0
    r["GlobalPower"] = 150.0
    r["H_SV_scale"] = 1.5
    r.simulate(0.0, 5.0, 11)
    assert np.isclose(float(r["H_O2_demand_sv"]), float(r["H_O2_demand"]), rtol=1e-12)

    # Without Fick mode, SV_scale still scales O2_demand_sv directly
    r.resetAll()
    r["UseFickVO2max"] = 0.0
    r["GlobalPower"] = 150.0
    r["H_SV_scale"] = 1.5
    r.simulate(0.0, 5.0, 11)
    assert np.isclose(float(r["H_O2_demand_sv"]), float(r["H_O2_demand"]) / 1.5, rtol=1e-12)


def test_measured_serca_saturates_and_charges_transport_to_atp():
    r = load_global_model(compressed=False)
    r["UseMeasuredSERCA"] = 1
    for pool in ("Slow", "Fast"):
        prefix = f"M_legs_{pool}_"
        r[f"[{prefix}Ca]"] = 0.1
        rate = float(r[prefix + "J_SERCA"])
        assert rate * r[prefix + "water_fraction"] / 60 == pytest.approx(
            r[prefix + "V_SERCA_fibre_s"], rel=1e-4
        )
        assert r[prefix + "J_pump_ATP"] == pytest.approx(rate / 2)
        r[f"[{prefix}ATP]"] = 0
        assert r[prefix + "J_SERCA"] == 0
        assert r[prefix + "J_pump_ATP"] == 0


def test_measured_serca_conserves_free_bound_and_stored_calcium():
    r = load_global_model(compressed=False)
    r["init(UseMeasuredSERCA)"] = 1
    r.resetAll()
    r["GlobalPower"] = 0
    r.integrator.absolute_tolerance = 1e-12
    r.integrator.relative_tolerance = 1e-9
    for pool in ("Slow", "Fast"):
        r[f"[M_legs_{pool}_Ca]"] = 0.002
    keys = [f"M_legs_{pool}_{key}" for pool in ("Slow", "Fast")
            for key in ("Ca", "Ca_bound", "Ca_SR")]
    sim = np.asarray(r.simulate(0, 0.02, 101, ["time", *keys]))
    for offset in (1, 4):
        free, bound, store = sim[:, offset:offset + 3].T
        assert bound[0] > free[0] > free[-1]
        assert store[-1] > store[0]
        total = free + bound + store
        np.testing.assert_allclose(total, total[0], rtol=1e-7)


def test_interstitial_blood_lactate_mass_conservation_across_f_interstitial():
    r = load_global_model()
    r["GlobalPower"] = 220.0
    for mod in ("M", "M_legs", "M_lower_back", "M_upper_back", "M_arms"):
        r[f"{mod}_f_interstitial"] = 0.24
    r.simulate(0.0, 6.0, 25)
    for mod, rxn in (
        ("M_legs", "J_out_legs"),
        ("M_lower_back", "J_out_lower_back"),
        ("M_upper_back", "J_out_upper_back"),
        ("M_arms", "J_out_arms"),
    ):
        molar_out = float(r[f"{mod}_f_interstitial"]) * float(r[rxn])
        molar_in = float(r["k_mct4"]) * (float(r[f"[{mod}_lactate]"]) - float(r["[B_lactate]"]))
        assert np.isclose(molar_out, molar_in, rtol=1e-12, atol=1e-12)


def test_j_lac_ox_linear_in_pdha():
    r = load_global_model(compressed=True)
    r["M_legs_UseLocalO2"] = 1.0
    r["M_legs_O2_avail"] = 0.80
    r["M_legs_Whole_ADP"] = 0.045
    r["M_legs_Whole_Pi"] = 6.0
    r["M_legs_Slow_lac"] = 4.0
    r["M_legs_Whole_PDHa"] = 0.4
    j_lo = float(r["M_legs_Whole_J_lac_ox"])
    r["M_legs_Whole_PDHa"] = 0.8
    j_hi = float(r["M_legs_Whole_J_lac_ox"])
    assert j_lo > 0.0
    assert np.isclose(j_hi / j_lo, 2.0, rtol=1e-12)


def test_resting_hr_converges_to_hr_rest_and_vo2_demand_matches_flux():
    r = load_global_model()
    r["GlobalPower"] = 0.0
    r.simulate(0.0, 20.0, 81)
    assert np.isclose(float(r["HR"]), float(r["H_HR_rest"]), atol=0.1)
    assert np.isclose(float(r["H_O2_demand"]), 0.0, atol=1e-6)
    assert np.isclose(float(r["raw_O2_dem"]), float(r["total_VO2_flux"]), rtol=1e-6)


def test_athlete_mito_scale_wired_in_antimony_for_both_dict_and_attr():
    r = load_global_model(compressed=True)
    base_legs = float(r["M_legs_Whole_N_mito"])
    base_arms = float(r["M_arms_Whole_N_mito"])

    # Dict-style SBML assignment must propagate natively without Python __setattr__ hooks
    r["athlete_mito_scale"] = 1.6
    assert np.isclose(float(r["M_legs_Whole_N_mito"]), 1.6 * base_legs, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Whole_N_mito"]), 1.6 * base_arms, rtol=1e-12)

    # Per-segment mito_scale composes multiplicatively and remains independently writable
    r["M_legs_mito_scale"] = 1.25
    assert np.isclose(float(r["M_legs_Whole_N_mito"]), 2.0 * base_legs, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Whole_N_mito"]), 1.6 * base_arms, rtol=1e-12)





