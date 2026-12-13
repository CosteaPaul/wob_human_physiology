import numpy as np
import pytest

from wob_physio.acute import (
    ACUTE_OUTPUTS,
    AcuteObservation,
    AcuteStep,
    resolve_fick_vo2max_prior,
    sample_biophysical_prior,
    sample_fick_population_prior,
    simulate_acute_mc,
)
from wob_physio.model import load_global_model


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
    r = load_global_model()
    r["M_legs_UseLocalO2"] = 1.0
    r["M_legs_O2_avail"] = 0.80
    r["M_legs_Slow_ADP"] = 0.045
    r["M_legs_Slow_Pi"] = 6.0
    r["M_legs_Slow_lac"] = 4.0
    r["M_legs_Slow_PDHa"] = 0.4
    j_lo = float(r["M_legs_Slow_J_lac_ox"])
    r["M_legs_Slow_PDHa"] = 0.8
    j_hi = float(r["M_legs_Slow_J_lac_ox"])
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
    base_slow = float(r["M_legs_Slow_N_mito"])
    base_fast = float(r["M_arms_Fast_N_mito"])

    # Dict-style SBML assignment must propagate natively without Python __setattr__ hooks
    r["athlete_mito_scale"] = 1.6
    assert np.isclose(float(r["M_legs_Slow_N_mito"]), 1.6 * base_slow, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Fast_N_mito"]), 1.6 * base_fast, rtol=1e-12)

    # Per-segment mito_scale composes multiplicatively and remains independently writable
    r["M_legs_mito_scale"] = 1.25
    assert np.isclose(float(r["M_legs_Slow_N_mito"]), 2.0 * base_slow, rtol=1e-12)
    assert np.isclose(float(r["M_arms_Fast_N_mito"]), 1.6 * base_fast, rtol=1e-12)





