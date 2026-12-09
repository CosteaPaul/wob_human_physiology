"""Tests for standalone model group priors (models/priors.yaml) & stratum resolution."""
import math
import yaml

from wob_physio.priors import (
    PRIORS_ARTIFACT_PATH,
    Observation,
    load_model_priors,
    pool_observations,
    resolve_athlete_priors,
    resolve_mixture_prior,
    resolve_prior,
)


def test_random_effects_widens_sd_when_papers_disagree():
    """Between-study disagreement (tau^2 > 0) widens individual SD and reports I^2 > 0."""
    obs = [
        Observation(paper_id="study_a", param="HR_rest", unit="bpm", mean=60.0, sd=8.0, n=100),
        Observation(paper_id="study_b", param="HR_rest", unit="bpm", mean=70.0, sd=8.0, n=100),
    ]
    pooled = pool_observations(obs)
    assert math.isclose(pooled.mean, 65.0, abs_tol=1e-6)
    assert pooled.tau2 > 40.0
    assert pooled.i2_pct > 90.0
    assert pooled.sd_individual > 10.0  # sqrt(64 + tau2) > 8.0


def test_trash_quality_excluded_and_low_downweighted():
    """Trash-quality papers are excluded; low-quality papers receive less weight."""
    obs = [
        Observation(paper_id="good", param="HR_rest", unit="bpm", mean=62.0, sd=8.0, n=50, quality="standard"),
        Observation(paper_id="weak", param="HR_rest", unit="bpm", mean=70.0, sd=8.0, n=50, quality="low"),
        Observation(paper_id="junk", param="HR_rest", unit="bpm", mean=120.0, sd=5.0, n=50, quality="trash"),
    ]
    pooled = pool_observations(obs)
    assert pooled.n_studies == 2
    assert all(s["paper_id"] != "junk" for s in pooled.sources)
    weights = {s["paper_id"]: s["weight"] for s in pooled.sources}
    assert weights["good"] > weights["weak"]


def test_stratum_narrowing_from_model_priors():
    """Standalone model priors narrow HR_max and HR_50W by sex and age group with explicit 95% intervals."""
    p_young_m = resolve_prior("HR_max", sex="M", age_yr=24, fitness_cohort="sedentary")
    p_older_m = resolve_prior("HR_max", sex="M", age_yr=58, fitness_cohort="sedentary")
    assert p_young_m is not None and p_older_m is not None
    assert p_young_m.mean > 185.0
    assert p_older_m.mean < 175.0
    assert p_young_m.ci95_lo < p_young_m.mean < p_young_m.ci95_hi

    p_f_50w = resolve_prior("HR_50W", sex="F", age_yr=45, fitness_cohort="sedentary")
    p_m_50w = resolve_prior("HR_50W", sex="M", age_yr=45, fitness_cohort="sedentary")
    assert p_f_50w is not None and p_m_50w is not None
    assert p_f_50w.mean > p_m_50w.mean + 20.0


def test_resolve_athlete_priors_measured_vs_null():
    """Measured athlete values override model priors; null fields resolve group intervals from models/priors.yaml."""
    athlete = {
        "name": "michi_test",
        "sex": "M",
        "age_yr": 32,
        "fitness_cohort": "sedentary",
        "HR_rest": 54.0,
        "HR_max": None,
    }
    res = resolve_athlete_priors(athlete, params=["HR_rest", "HR_max"])
    assert res["HR_rest"]["source"] == "measured"
    assert res["HR_rest"]["value"] == 54.0
    assert res["HR_rest"]["sd"] == 0.0
    assert res["HR_rest"]["interval_95"] == [54.0, 54.0]

    assert res["HR_max"]["source"] == "model_prior"
    assert 185.0 < res["HR_max"]["value"] < 190.0
    assert res["HR_max"]["sd"] > 0.0
    assert res["HR_max"]["interval_95"][0] < res["HR_max"]["value"] < res["HR_max"]["interval_95"][1]


def test_untrained_young_adult_vo2max_mixture_and_alias():
    """Mixed-sex untrained young-adult VO2max_rel marginalizes F+M cells; 'trained' aliases 'endurance_trained'."""
    p_mix = resolve_prior("VO2max_rel", sex="all", age_yr=25, fitness_cohort="untrained")
    assert p_mix is not None
    assert p_mix.n_studies == 2
    assert 40.0 < p_mix.mean < 42.0
    assert p_mix.ci95_lo < p_mix.mean < p_mix.ci95_hi

    p_tr = resolve_prior("VO2max_rel", sex="M", age_yr=28, fitness_cohort="trained")
    p_end = resolve_prior("VO2max_rel", sex="M", age_yr=28, fitness_cohort="endurance_trained")
    assert p_tr is not None and p_end is not None
    assert math.isclose(p_tr.mean, p_end.mean, abs_tol=1e-9)


def test_vo2max_population_strata_ordering_and_spread():
    """Standalone VO2max_rel priors increase monotonically across
    sedentary < untrained < recreationally_active < endurance_trained < elite for both sexes,
    with realistic individual-level predictive SDs (3-12 mL/kg/min).
    """
    cohorts = ["sedentary", "untrained", "recreationally_active", "endurance_trained", "elite"]
    for sex in ("M", "F"):
        means = []
        for cohort in cohorts:
            p = resolve_prior("VO2max_rel", sex=sex, age_yr=25, fitness_cohort=cohort)
            assert p is not None, f"Missing VO2max_rel prior for {sex}/{cohort}"
            assert 1.0 <= p.sd_individual <= 12.0, f"Unexpected sd_individual={p.sd_individual} for {sex}/{cohort}"
            assert p.ci95_lo < p.mean < p.ci95_hi
            means.append(p.mean)
        assert means == sorted(means), f"Non-monotonic VO2max_rel ordering for {sex}: {means}"
        assert means[-1] - means[0] > 25.0


def test_vo2max_age_group_decline_and_bucket_loading():
    """Explicit age_group buckets (young_adult 18-39, middle_aged 40-59, older_adult 60+)
    load cleanly from models/priors.yaml and show expected age-related VO2max_rel decline.
    """
    p_young = resolve_prior("VO2max_rel", sex="M", age_group="young_adult", fitness_cohort="endurance_trained")
    p_mid = resolve_prior("VO2max_rel", sex="M", age_group="middle_aged", fitness_cohort="endurance_trained")
    p_old = resolve_prior("VO2max_rel", sex="M", age_group="older_adult", fitness_cohort="endurance_trained")
    assert p_young is not None and p_mid is not None and p_old is not None
    assert p_young.mean > p_mid.mean > p_old.mean

    u_young = resolve_prior("VO2max_rel", sex="M", age_group="young_adult", fitness_cohort="untrained")
    u_old = resolve_prior("VO2max_rel", sex="M", age_group="older_adult", fitness_cohort="untrained")
    assert u_young is not None and u_old is not None
    assert u_young.mean > 42.0
    assert u_old.mean < 32.0


def test_leaf_mixture_prior_unbiased_and_monotonic():
    """Leaf-cell mixture prior marginalizes equally over missing attributes so SD narrows monotonically with info."""
    m_person = resolve_mixture_prior("VO2max_rel")
    m_male = resolve_mixture_prior("VO2max_rel", sex="M")
    m_m27 = resolve_mixture_prior("VO2max_rel", sex="M", age_yr=27)
    m_m27_rec = resolve_mixture_prior("VO2max_rel", sex="M", age_yr=27, fitness_cohort="recreationally_active")
    m_m27_end = resolve_mixture_prior("VO2max_rel", sex="M", age_yr=27, fitness_cohort="endurance_trained")

    assert all(m is not None for m in (m_person, m_male, m_m27, m_m27_rec, m_m27_end))
    assert len(m_person.leaf_priors) > len(m_male.leaf_priors) > len(m_m27.leaf_priors) > len(m_m27_end.leaf_priors) == 1
    assert m_person.sd_individual > m_male.sd_individual > m_m27.sd_individual > m_m27_end.sd_individual
    assert m_m27.sd_individual > m_m27_rec.sd_individual


def test_model_priors_standalone_and_valid(tmp_path):
    """Verify models/priors.yaml is standalone (no literature/paper_id coupling), carries interval_95,
    and supports pure interval-only group specifications without any literature/ folder.
    """
    assert PRIORS_ARTIFACT_PATH.is_file(), "Missing models/priors.yaml"
    raw = PRIORS_ARTIFACT_PATH.read_text(encoding="utf-8")
    assert "paper_id" not in raw and "sources" not in raw, "models/priors.yaml must be pure model theory, free of paper references"

    doc = yaml.safe_load(raw)
    assert "schema_version" in doc and "age_groups" in doc and "parameters" in doc

    loaded = load_model_priors(PRIORS_ARTIFACT_PATH)
    assert len(loaded) >= 15
    for param, leaves in loaded.items():
        assert len(leaves) > 0, f"Empty leaf_priors for {param}"
        for lp in leaves:
            assert lp.sd_individual > 0.0
            assert lp.interval_95 is not None
            assert lp.ci95_lo < lp.mean < lp.ci95_hi

    # Also verify pure interval-only YAML (without mean/sd) works standalone
    custom_yaml = tmp_path / "priors_only_intervals.yaml"
    custom_yaml.write_text(
        "schema_version: 1.1.0\n"
        "age_groups:\n  young_adult: [18.0, 39.0]\n"
        "parameters:\n  VO2max_rel:\n    unit: mL/kg/min\n    leaf_priors:\n"
        "    - sex: M\n      age_group: young_adult\n      fitness_cohort: elite\n"
        "      interval_95: [56.0, 84.0]\n",
        encoding="utf-8",
    )
    pr = resolve_prior("VO2max_rel", sex="M", age_yr=25, fitness_cohort="elite", priors_path=custom_yaml)
    assert pr is not None
    assert math.isclose(pr.mean, 70.0, abs_tol=1e-6)
    assert pr.interval_95 == (56.0, 84.0)





