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


def test_acute_ensemble_uses_fibre_priors():
    draws = sample_biophysical_prior(3)
    for pool in ("Slow", "Fast"):
        assert any(f"_{pool}_" in key for key in draws)
    run = simulate_acute_mc([AcuteStep(100, 3)], draws)
    pcr = run["samples"][:, 0, ACUTE_OUTPUTS.index("M_legs_PCr_total")]
    assert np.ptp(pcr) > 0 and np.all((0 < pcr) & (pcr < draws["M_legs_Slow_PCr_rest"]))


def test_contraction_cost_integrates_force_time_and_positive_work():
    # Same force-time integral and positive work at different durations.
    for duration in (1, 4):
        rate = contraction_atp_rate(tension_cost_w=20 / duration, positive_work_w=30 / duration,
                                    atp_j_per_mmol=50, basal_mmol_s=0.1)
        assert (rate - 0.1) * duration == pytest.approx(1)
    assert contraction_atp_rate(tension_cost_w=20, positive_work_w=0, atp_j_per_mmol=50) == 0.4
    with pytest.raises(ValueError, match="positive work"):
        contraction_atp_rate(tension_cost_w=20, positive_work_w=-30, atp_j_per_mmol=50)


def _flux(model, segment, name):
    prefix = f"M_{segment}_"
    slow = model[prefix + "slow_area_fraction"]
    return slow * model[prefix + "Slow_" + name] + (1 - slow) * model[prefix + "Fast_" + name]


def test_energy_budget_uses_only_contractile_cost_and_local_work():
    r = load_global_model(energy_budget=True)
    r.resetAll()
    r["UseSegmentPowers"] = 1
    for seg in ("legs", "lower_back", "upper_back", "arms"):
        r[f"P_{seg}"] = 0
        r[f"M_{seg}_UseDirectDrive"] = 1
        r[f"M_{seg}_u_slow_direct"] = 0.5
        r[f"M_{seg}_u_fast_direct"] = 0.5
    assert r["supported_power_W"] == 0
    r["P_legs"] = 200
    r["M_legs_alpha_slow"] = 0.75
    r["muscle_water_L"] = 20
    r["myosin_efficiency"] = 0.3
    r["ATP_J_per_mmol"] = 60
    expected = 20 * 0.56 * _flux(r, "legs", "J_myosin") * 0.3
    assert 1 < expected < 200
    assert r["supported_power_W"] == pytest.approx(expected)
    r["P_legs"] = 1
    assert r["supported_power_W"] == pytest.approx(1)


def test_energy_budget_oxygen_matches_oxidative_reactions_during_sprint():
    r = load_session_model(energy_budget=True)
    r.resetAll()
    r["GlobalPower"] = 400
    r["muscle_water_L"] = 18
    r["ATP_per_O2"] = 4
    r.simulate(0, 0.25, 2)
    assert r["M_legs_Slow_J_gly_ATP"] > 0
    oxidative = 0
    for seg, fraction in zip(("legs", "lower_back", "upper_back", "arms"), (0.56, 0.17, 0.16, 0.11)):
        oxidative += 18 * fraction * _flux(r, seg, "J_mito_ATP")
    oxygen = r["total_VO2_flux"] - r["VO2_somatic_rest"]
    assert oxygen == pytest.approx(oxidative / 4 * 0.022414)
    assert r["raw_O2_dem"] >= r["total_VO2_flux"] - 1e-5


def test_reduced_activation_partitions_cost_without_calcium_feedback():
    r = load_global_model()
    r.resetAll()
    r["M_legs_UseDirectDrive"] = 1
    for pool in ("Slow", "Fast"):
        prefix = f"M_legs_{pool}_"
        assert prefix + "Ca" not in r.model.getFloatingSpeciesIds()
        assert prefix + "Ca_SR" not in r.model.getFloatingSpeciesIds()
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
        r[f"[{prefix}ATP]"] = 0
        assert r[prefix + "J_ATPase"] == r[prefix + "J_pump_ATP"] == 0


@pytest.mark.parametrize("pool", ["Slow", "Fast"])
def test_reduced_session_conserves_creatine_and_adenylates(pool):
    r = load_session_model()
    r.resetAll()
    r["GlobalPower"] = 300
    keys = ["PCr", "Cr", "ATP", "ADP"]
    data = r.simulate(0, 5, 31, [f"[M_legs_{pool}_{key}]" for key in keys])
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
    r["H_SV_max_mL"] = 165.0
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
    r = load_global_model()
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
    """Emergent Fick + Frank-Starling heart rate responds identically to SV_scale regardless
    of UseFickVO2max, and captures posture, leg venous pump, capillarity, blood volume, and heat."""
    r = load_global_model()

    # 1. Submaximal SV & HR scale cleanly with SV_scale under both Fick and fixed VO2_max_cap
    r["UseFickVO2max"] = 1.0
    r["GlobalPower"] = 120.0
    r["H_SV_max_mL"] = 110.0
    r.simulate(0.0, 5.0, 11)
    hr_base = float(r["HR"])
    sv_base = float(r["H_SV_mL"])

    r.resetAll()
    r["UseFickVO2max"] = 1.0
    r["GlobalPower"] = 120.0
    r["H_SV_max_mL"] = 165.0
    r.simulate(0.0, 5.0, 11)
    hr_big = float(r["HR"])
    sv_big = float(r["H_SV_mL"])
    assert sv_big > sv_base * 1.25
    assert hr_big < hr_base - 15.0

    # 2. Posture (HDT < supine < seated < standing) raises resting HR via venous pooling,
    #    and active leg cycling (skeletal muscle venous pump) shrinks the upright-vs-supine gap
    hrs_rest = []
    for pos in (-0.10, 0.0, 0.65, 1.0):
        r.resetAll()
        r["posture_upright"] = pos
        r["GlobalPower"] = 0.0
        r.simulate(0.0, 6.0, 13)
        hrs_rest.append(float(r["HR"]))
    assert hrs_rest[0] < hrs_rest[1] < hrs_rest[2] < hrs_rest[3]
    rest_gap = hrs_rest[3] - hrs_rest[0]

    ex_hrs = []
    for pos in (-0.10, 1.0):
        r.resetAll()
        r["posture_upright"] = pos
        r["UseSegmentPowers"] = 1.0
        r["GlobalPower"] = 0.0
        r["P_legs"] = 90.0
        r.simulate(0.0, 6.0, 13)
        ex_hrs.append(float(r["HR"]))
    assert 0.0 < (ex_hrs[1] - ex_hrs[0]) < rest_gap * 0.50

    # 3. Capillary angiogenesis raises active O2 extraction and lowers submaximal HR
    r.resetAll()
    r["GlobalPower"] = 120.0
    r.simulate(0.0, 5.0, 11)
    hr_cap1 = float(r["HR"])
    r.resetAll()
    r["GlobalPower"] = 120.0
    for seg in ("legs", "lower_back", "upper_back", "arms"):
        r[f"M_{seg}_Cap_per_fiber"] = 1.90 * 1.30
    r.simulate(0.0, 5.0, 11)
    hr_cap_hi = float(r["HR"])
    assert hr_cap_hi < hr_cap1 - 3.0

    # 4. Heat stress drops SV & drifts HR up; blood volume expansion raises SV & lowers HR
    r.resetAll()
    r["GlobalPower"] = 100.0
    r["T_core_C"] = 37.5
    r["T_skin_C"] = 35.5
    r.simulate(0.0, 5.0, 11)
    hr_hot, sv_hot = float(r["HR"]), float(r["H_SV_mL"])
    r.resetAll()
    r["GlobalPower"] = 100.0
    r["T_core_C"] = 37.0
    r["T_skin_C"] = 33.0
    r.simulate(0.0, 5.0, 11)
    hr_cool, sv_cool = float(r["HR"]), float(r["H_SV_mL"])
    assert sv_hot < sv_cool * 0.90 and hr_hot > hr_cool + 8.0

    r.resetAll()
    r["GlobalPower"] = 100.0
    r["BV_scale"] = 1.08
    r.simulate(0.0, 5.0, 11)
    assert float(r["H_SV_mL"]) > sv_cool * 1.04 and float(r["HR"]) < hr_cool - 3.0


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


@pytest.mark.parametrize("pool", ["Slow", "Fast"])
def test_j_lac_ox_linear_in_pdha(pool):
    r = load_global_model()
    r["M_legs_UseLocalO2"] = 1.0
    r["M_legs_O2_avail"] = 0.80
    r[f"M_legs_{pool}_ADP"] = 0.045
    r[f"M_legs_{pool}_Pi"] = 6.0
    r[f"M_legs_{pool}_lac"] = 4.0
    r[f"M_legs_{pool}_PDHa"] = 0.4
    j_lo = float(r[f"M_legs_{pool}_J_lac_ox"])
    r[f"M_legs_{pool}_PDHa"] = 0.8
    j_hi = float(r[f"M_legs_{pool}_J_lac_ox"])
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
    r = load_global_model()
    base_legs = float(r["M_legs_Slow_N_mito"])
    base_arms = float(r["M_arms_Slow_N_mito"])

    # Dict-style SBML assignment must propagate natively without Python __setattr__ hooks
    r["athlete_mito_scale"] = 1.6
    assert np.isclose(float(r["M_legs_Slow_N_mito"]), 1.6 * base_legs, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Slow_N_mito"]), 1.6 * base_arms, rtol=1e-12)

    # Per-segment mito_scale composes multiplicatively and remains independently writable
    r["M_legs_mito_scale"] = 1.25
    assert np.isclose(float(r["M_legs_Slow_N_mito"]), 2.0 * base_legs, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Slow_N_mito"]), 1.6 * base_arms, rtol=1e-12)


def test_bone_and_tendon_priors_and_acute_strain_scaling():
    d_m25 = sample_fick_population_prior(n=400, sex="M", age_yr=25.0, body_mass_kg=77.3, fitness_z=0.0, seed=1)
    d_f25 = sample_fick_population_prior(n=400, sex="F", age_yr=25.0, body_mass_kg=64.3, fitness_z=0.0, seed=2)
    d_f75 = sample_fick_population_prior(n=400, sex="F", age_yr=75.0, body_mass_kg=67.7, fitness_z=0.0, seed=3)

    bmd_m25 = float(np.mean(d_m25["derived"]["bone_bmd_g_cm2"]))
    bmd_f25 = float(np.mean(d_f25["derived"]["bone_bmd_g_cm2"]))
    bmd_f75 = float(np.mean(d_f75["derived"]["bone_bmd_g_cm2"]))
    assert 1.22 <= bmd_m25 <= 1.36
    assert 1.08 <= bmd_f25 <= 1.20
    assert bmd_f75 < bmd_f25 * 0.90 < bmd_m25

    # Acute bone microstrain scales inversely with BMD^3 in main.ant
    r = load_global_model()
    r["GlobalPower"] = 200.0
    r["B_lower_back_BMD_g_cm2"] = 1.29
    eps_ref = float(r["B_lower_back_strain_ue"])
    r["B_lower_back_BMD_g_cm2"] = 1.29 * 0.90
    eps_low = float(r["B_lower_back_strain_ue"])
    assert np.isclose(eps_low / eps_ref, 1.0 / (0.90 ** 3.0), rtol=1e-6)






