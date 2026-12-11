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

    pop_m = sample_fick_population_prior(40, sex="M", age_yr=26, fitness_cohort="endurance_trained", seed=7)
    pop_f = sample_fick_population_prior(40, sex="F", age_yr=26, fitness_cohort="endurance_trained", seed=7)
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

    young_m = resolve_fick_vo2max_prior(sex="M", age_yr=26, fitness_cohort="endurance_trained", n_mc=500, seed=7)
    older_m = resolve_fick_vo2max_prior(sex="M", age_yr=65, fitness_cohort="endurance_trained", n_mc=500, seed=7)
    young_f = resolve_fick_vo2max_prior(sex="F", age_yr=26, fitness_cohort="endurance_trained", n_mc=500, seed=7)
    assert young_m.mean > older_m.mean
    assert young_m.mean > young_f.mean
    assert young_m.ci95_lo < young_m.mean < young_m.ci95_hi


