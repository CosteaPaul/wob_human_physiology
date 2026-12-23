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
    """Standalone model priors narrow HR_max and HR_50W by sex and age with explicit 95% intervals."""
    p_young_m = resolve_prior("HR_max", sex="M", age_yr=24, fitness_z=-1.0)
    p_older_m = resolve_prior("HR_max", sex="M", age_yr=58, fitness_z=-1.0)
    assert p_young_m is not None and p_older_m is not None
    assert p_young_m.mean > 185.0
    assert p_older_m.mean < 175.0
    assert p_young_m.ci95_lo < p_young_m.mean < p_young_m.ci95_hi

    p_f_50w = resolve_prior("HR_50W", sex="F", age_yr=45, fitness_z=-1.0)
    p_m_50w = resolve_prior("HR_50W", sex="M", age_yr=45, fitness_z=-1.0)
    assert p_f_50w is not None and p_m_50w is not None
    assert p_f_50w.mean > p_m_50w.mean + 20.0


def test_resolve_athlete_priors_measured_vs_null():
    """Measured athlete values override model priors; null fields resolve group intervals."""
    athlete = {
        "name": "michi_test",
        "sex": "M",
        "age_yr": 32,
        "fitness_z": -1.0,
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


def test_vo2max_quantile_and_mixture_resolution():
    """Mixed-sex p50 (z=0) VO2max_rel marginalizes F+M; fitness_quantile matches fitness_z."""
    p_mix = resolve_prior("VO2max_rel", sex="all", age_yr=25, fitness_z=0.0)
    assert p_mix is not None
    assert p_mix.n_studies == 2
    assert 39.0 < p_mix.mean < 42.5
    assert p_mix.ci95_lo < p_mix.mean < p_mix.ci95_hi

    p_z = resolve_prior("VO2max_rel", sex="M", age_yr=28, fitness_z=2.0)
    p_q = resolve_prior("VO2max_rel", sex="M", age_yr=28, fitness_quantile=0.977249868)
    assert p_z is not None and p_q is not None
    assert math.isclose(p_z.mean, p_q.mean, abs_tol=0.05)


def test_vo2max_population_strata_ordering_and_spread():
    """VO2max_rel priors increase monotonically across z = -1..+3 for both sexes,
    with realistic individual-level predictive SDs.
    """
    z_levels = [-1.0, 0.0, 1.0, 2.0, 3.0]
    for sex in ("M", "F"):
        means = []
        for z in z_levels:
            p = resolve_prior("VO2max_rel", sex=sex, age_yr=25, fitness_z=z)
            assert p is not None, f"Missing VO2max_rel prior for {sex}/z={z}"
            assert 1.0 <= p.sd_individual <= 12.0, f"Unexpected sd_individual={p.sd_individual} for {sex}/z={z}"
            assert p.ci95_lo < p.mean < p.ci95_hi
            means.append(p.mean)
        assert means == sorted(means), f"Non-monotonic VO2max_rel ordering for {sex}: {means}"
        assert means[-1] - means[0] > 25.0


def test_vo2max_age_decline_and_range_conditioning():
    """Continuous age_yr and age_range conditioning show expected age-related VO2max_rel decline."""
    p_young = resolve_prior("VO2max_rel", sex="M", age_yr=25, fitness_z=2.0)
    p_mid = resolve_prior("VO2max_rel", sex="M", age_yr=50, fitness_z=2.0)
    p_old = resolve_prior("VO2max_rel", sex="M", age_yr=70, fitness_z=2.0)
    assert p_young is not None and p_mid is not None and p_old is not None
    assert p_young.mean > p_mid.mean > p_old.mean

    p_rng = resolve_prior("VO2max_rel", sex="M", age_range=(40.0, 60.0), fitness_z=2.0)
    assert p_rng is not None
    assert p_old.mean < p_rng.mean < p_young.mean

    u_young = resolve_prior("VO2max_rel", sex="M", age_yr=25, fitness_z=0.0)
    u_old = resolve_prior("VO2max_rel", sex="M", age_yr=70, fitness_z=0.0)
    assert u_young is not None and u_old is not None
    assert u_young.mean > 42.0
    assert u_old.mean < 32.0


def test_leaf_mixture_prior_unbiased_and_monotonic():
    """Leaf-cell mixture prior marginalizes equally over missing attributes and narrows on z conditioning."""
    m_person = resolve_mixture_prior("VO2max_rel")
    m_male = resolve_mixture_prior("VO2max_rel", sex="M")
    m_female = resolve_mixture_prior("VO2max_rel", sex="F")
    m_m_z1 = resolve_mixture_prior("VO2max_rel", sex="M", fitness_z=1.0)
    m_m_z2 = resolve_mixture_prior("VO2max_rel", sex="M", fitness_z=2.0)

    assert all(m is not None for m in (m_person, m_male, m_female, m_m_z1, m_m_z2))
    assert len(m_person.leaf_priors) > len(m_male.leaf_priors) > len(m_m_z2.leaf_priors) == 1
    # Law of Total Variance: average conditional variance across sexes is strictly less than marginal variance
    assert 0.5 * (m_male.sd_individual ** 2 + m_female.sd_individual ** 2) < m_person.sd_individual ** 2
    assert m_male.sd_individual > m_m_z2.sd_individual
    assert m_male.sd_individual > m_m_z1.sd_individual


def test_model_priors_standalone_and_valid(tmp_path):
    """Verify models/priors.yaml is standalone (no literature/paper_id coupling), carries interval_95,
    and uses numeric fitness_z without subjective cohort labels or age_group buckets.
    """
    assert PRIORS_ARTIFACT_PATH.is_file(), "Missing models/priors.yaml"
    raw = PRIORS_ARTIFACT_PATH.read_text(encoding="utf-8")
    assert "paper_id" not in raw and "sources" not in raw, "models/priors.yaml must be pure model theory, free of paper references"
    assert "age_group" not in raw and "age_groups" not in raw, "models/priors.yaml must not use discrete age_group buckets"
    assert "fitness_cohort" not in raw, "models/priors.yaml must use numeric fitness_z instead of cohort strings"

    doc = yaml.safe_load(raw)
    assert "schema_version" in doc and "parameters" in doc

    loaded = load_model_priors(PRIORS_ARTIFACT_PATH)
    assert len(loaded) >= 6
    for param, leaves in loaded.items():
        assert len(leaves) > 0, f"Empty leaf_priors for {param}"
        for lp in leaves:
            assert lp.sd_individual > 0.0
            assert lp.interval_95 is not None
            assert lp.ci95_lo < lp.mean < lp.ci95_hi

    # Also verify pure interval-only YAML (without mean/sd) works standalone
    custom_yaml = tmp_path / "priors_only_intervals.yaml"
    custom_yaml.write_text(
        "schema_version: 3.0.0\n"
        "parameters:\n  VO2max_rel:\n    unit: mL/kg/min\n    leaf_priors:\n"
        "    - sex: M\n      fitness_z: 3.0\n"
        "      interval_95: [56.0, 84.0]\n",
        encoding="utf-8",
    )
    pr = resolve_prior("VO2max_rel", sex="M", age_yr=25, fitness_z=3.0, priors_path=custom_yaml)
    assert pr is not None
    assert math.isclose(pr.mean, 70.0, abs_tol=1e-6)
    assert pr.interval_95 == (56.0, 84.0)


def test_body_composition_priors_and_adaptation_conservation():
    """Body mass / FFM / fat mass priors condition on body_mass_kg and conserve mass in adaptation.ant."""
    from wob_physio.training import TrainingPhase, TrainingProgram, simulate_training_program

    ffm_80 = resolve_prior("lean_mass_kg", sex="M", age_yr=28, fitness_z=0.0, body_mass_kg=80.0)
    ffm_65 = resolve_prior("lean_mass_kg", sex="M", age_yr=28, fitness_z=0.0, body_mass_kg=65.0)
    vo2_abs_80 = resolve_prior("VO2max_abs", sex="M", age_yr=28, fitness_z=0.0, body_mass_kg=80.0)
    vo2_abs_65 = resolve_prior("VO2max_abs", sex="M", age_yr=28, fitness_z=0.0, body_mass_kg=65.0)
    assert ffm_80 is not None and ffm_65 is not None and vo2_abs_80 is not None and vo2_abs_65 is not None
    assert ffm_80.mean > ffm_65.mean + 10.0
    assert vo2_abs_80.mean > vo2_abs_65.mean + 0.4

    # 8-wk heavy RT (eucaloric): FFM rises, Fat stays flat, Body_Mass rises, VO2_max_rel dilutes
    rt_prog = TrainingProgram(
        name="8-wk RT eucaloric",
        phases=[
            TrainingPhase(
                weeks=8.0,
                modality="rest",
                resistance_load={"legs": 0.85, "lower_back": 0.80, "upper_back": 0.80, "arms": 0.80},
                resistance_sets_norm={"legs": 1.0, "lower_back": 1.0, "upper_back": 1.0, "arms": 1.0},
            )
        ],
    )
    res_rt = simulate_training_program(rt_prog, fitness_z=0.0, athlete={"body_mass_kg": 75.0, "body_fat_pct": 18.0})
    assert res_rt["final_state"]["Delta_FFM_kg"] > 1.0
    assert math.isclose(res_rt["final_state"]["Fat_Mass_kg"], res_rt["initial_state"]["Fat_Mass_kg"], abs_tol=1e-4)
    assert math.isclose(
        res_rt["final_state"]["Body_Mass_kg"],
        res_rt["final_state"]["FFM_kg"] + res_rt["final_state"]["Fat_Mass_kg"],
        abs_tol=1e-6,
    )
    assert res_rt["final_state"]["VO2_max_rel"] < res_rt["initial_state"]["VO2_max_rel"]

    # 8-wk caloric deficit (-500 kcal/day): loses ~3.64 kg fat, lowers BF%, raises VO2_max_rel
    cut_prog = TrainingProgram(
        name="8-wk cut",
        phases=[TrainingPhase(weeks=8.0, modality="rest", energy_intake_delta_kcal=-500.0)],
    )
    res_cut = simulate_training_program(cut_prog, fitness_z=0.0, athlete={"body_mass_kg": 75.0, "body_fat_pct": 18.0})
    fat_loss = res_cut["initial_state"]["Fat_Mass_kg"] - res_cut["final_state"]["Fat_Mass_kg"]
    assert 3.4 < fat_loss < 3.8
    assert res_cut["final_state"]["BF_pct"] < res_cut["initial_state"]["BF_pct"] - 3.0
    assert res_cut["final_state"]["VO2_max_rel"] > res_cut["initial_state"]["VO2_max_rel"] + 1.5


def test_continuous_fitness_z_monotonic_inversion_and_narrowing():
    """Continuous fitness_z maps training exposure & VO2max_rel smoothly and narrows predictive SD."""
    from wob_physio.acute import estimate_fitness_z_from_training, infer_fitness_z_from_vo2max

    z0 = estimate_fitness_z_from_training(0.0, 0.0)
    z3 = estimate_fitness_z_from_training(3.5, 2.0)
    z10 = estimate_fitness_z_from_training(10.0, 4.0)
    z18 = estimate_fitness_z_from_training(18.0, 8.0)
    assert z0 < z3 < z10 < z18

    # Round-trip inversion of VO2max_rel -> fitness_z -> resolve_prior
    z_filipas = infer_fitness_z_from_vo2max(68.0, sex="M", age_yr=37.0)
    pr_z = resolve_prior("VO2max_rel", sex="M", age_yr=37.0, fitness_z=z_filipas)
    pr_all = resolve_prior("VO2max_rel", sex="M", age_yr=37.0)
    assert pr_z is not None and pr_all is not None
    assert math.isclose(pr_z.mean, 68.0, abs_tol=1.0)
    assert pr_z.sd_individual < pr_all.sd_individual


def test_no_derived_priors_duplicated_in_yaml():
    """models/priors.yaml must only hold primitive priors — never parameters already
    computed continuously in DERIVED_BIOLOGICAL_PRIORS or directly derived from other priors.
    """
    from wob_physio.acute import DERIVED_BIOLOGICAL_PRIORS

    doc = yaml.safe_load(PRIORS_ARTIFACT_PATH.read_text(encoding="utf-8")) or {}
    yaml_params = set((doc.get("parameters") or {}).keys())

    shadowed = sorted(yaml_params & set(DERIVED_BIOLOGICAL_PRIORS))
    assert not shadowed, (
        f"Derived biological priors are duplicated in models/priors.yaml (shadowed by acute.py): {shadowed}"
    )

    # fiber_csa_um2 is fully derived from alpha_slow_vl * csa_mhc1_um2 + (1 - alpha_slow_vl) * csa_mhc2_um2
    assert "fiber_csa_um2" not in yaml_params, (
        "fiber_csa_um2 is derived from alpha_slow_vl, csa_mhc1_um2, and csa_mhc2_um2 "
        "and should not be stored as an independent leaf prior in models/priors.yaml"
    )
    # Shared biophysical constants live in acute._BIOPHYSICAL_SPECS, not athlete priors.yaml
    from wob_physio.acute import _BIOPHYSICAL_SPECS
    biophys_overlap = sorted(yaml_params & {spec[0] for spec in _BIOPHYSICAL_SPECS})
    assert not biophys_overlap, (
        f"Biophysical constants belong in acute._BIOPHYSICAL_SPECS, not models/priors.yaml: {biophys_overlap}"
    )


def test_leaf_priors_spread_and_bounds():
    """Every leaf prior in models/priors.yaml must have a plausible population CV
    (no single-study degenerate SDs) and physically valid 95% intervals.
    """
    loaded = load_model_priors(PRIORS_ARTIFACT_PATH)
    bad_cv = []
    bad_bounds = []
    fraction_params = {"alpha_slow_vl"}

    for param, leaves in loaded.items():
        for lp in leaves:
            cv = lp.sd_individual / abs(lp.mean)
            if not (0.05 <= cv <= 0.50):
                bad_cv.append(f"{param} ({lp.stratum_label}): mean={lp.mean}, sd={lp.sd_individual}, cv={cv:.3f}")
            if lp.ci95_lo < 0.0:
                bad_bounds.append(f"{param} ({lp.stratum_label}): ci95_lo={lp.ci95_lo:.3f} < 0")
            if param in fraction_params and lp.ci95_hi > 1.0:
                bad_bounds.append(f"{param} ({lp.stratum_label}): ci95_hi={lp.ci95_hi:.3f} > 1.0")

    assert not bad_cv, f"Implausible population CVs (expected 0.05 <= CV <= 0.50): {bad_cv}"
    assert not bad_bounds, f"Physically invalid 95% bounds: {bad_bounds}"


def test_priors_monotonicity_across_fitness_z():
    """Core physiological priors must vary monotonically with fitness_z."""
    z_full = [-1.0, 0.0, 1.0, 2.0, 3.0]
    z_pos = [0.0, 1.0, 2.0, 3.0]

    for sex in ("M", "F"):
        hr_rest = [resolve_prior("HR_rest", sex=sex, fitness_z=z) for z in z_full]
        assert all(p is not None for p in hr_rest), f"Missing HR_rest prior for sex={sex}"
        hr_means = [p.mean for p in hr_rest]
        assert all(a > b for a, b in zip(hr_means, hr_means[1:])), (
            f"HR_rest must strictly decrease with fitness_z for {sex}: {list(zip(z_full, hr_means))}"
        )

        sv = [resolve_prior("sv_max_mL", sex=sex, age_yr=25, fitness_z=z) for z in z_pos]
        assert all(p is not None for p in sv), f"Missing sv_max_mL prior for sex={sex}"
        sv_means = [p.mean for p in sv]
        assert all(a < b for a, b in zip(sv_means, sv_means[1:])), (
            f"sv_max_mL must strictly increase with fitness_z for {sex}: {list(zip(z_pos, sv_means))}"
        )

        alpha = [resolve_prior("alpha_slow_vl", sex=sex, fitness_z=z) for z in z_pos]
        assert all(p is not None for p in alpha), f"Missing alpha_slow_vl prior for sex={sex}"
        assert alpha[-1].mean > alpha[0].mean + 0.05, (
            f"alpha_slow_vl should be higher in elite endurance (z=3) than untrained (z=0) for {sex}: "
            f"z=0 -> {alpha[0].mean:.3f}, z=3 -> {alpha[-1].mean:.3f}"
        )

    for param in ("mitovd_pct", "cap_per_fiber", "muscle_glycogen_mmol_kg_dw"):
        priors = [resolve_prior(param, sex="M", fitness_z=z) for z in z_pos]
        assert all(p is not None for p in priors), f"Missing {param} prior"
        means = [p.mean for p in priors]
        assert all(a < b for a, b in zip(means, means[1:])), (
            f"{param} must strictly increase with fitness_z: {list(zip(z_pos, means))}"
        )


def test_core_structural_priors_sex_and_fitness_coverage():
    """Core structural tissue priors must explicitly cover required (sex, fitness_z) cells
    without silently falling back to another fitness_z or collapsing established sex differences.
    """
    loaded = load_model_priors(PRIORS_ARTIFACT_PATH)

    def _has_exact_cell(param: str, sex: str, z: float, allow_sex_all: bool = False) -> bool:
        leaves = loaded.get(param, [])
        z_str = f"{float(z):+.1f}"
        for lp in leaves:
            tags = dict(kv.split("=", 1) for kv in lp.stratum_label.split(", ") if "=" in kv)
            sex_ok = tags.get("sex") == sex or (allow_sex_all and tags.get("sex") == "all")
            if sex_ok and tags.get("z") == z_str:
                return True
        return False

    missing = []
    for param in ("csa_mhc1_um2", "csa_mhc2_um2", "alpha_slow_vl", "cap_per_fiber"):
        for sex in ("M", "F"):
            for z in (0.0, 1.0, 2.0, 3.0):
                if not _has_exact_cell(param, sex, z, allow_sex_all=False):
                    missing.append(f"{param}(sex={sex}, z={z:+.1f})")

    for param in ("mitovd_pct", "muscle_glycogen_mmol_kg_dw"):
        for z in (0.0, 1.0, 2.0, 3.0):
            if not _has_exact_cell(param, "M", z, allow_sex_all=True):
                missing.append(f"{param}(z={z:+.1f})")

    assert not missing, f"Missing required primitive leaf cells in models/priors.yaml: {missing}"

    # Established sex dimorphism checks
    for z in (0.0, 1.0, 2.0, 3.0):
        m_c2 = resolve_prior("csa_mhc2_um2", sex="M", fitness_z=z)
        f_c2 = resolve_prior("csa_mhc2_um2", sex="F", fitness_z=z)
        assert m_c2 is not None and f_c2 is not None
        assert m_c2.mean > f_c2.mean + 500.0, (
            f"Expected male Type II fiber CSA > female by >500 um^2 at z={z}: M={m_c2.mean}, F={f_c2.mean}"
        )

        m_cf = resolve_prior("cap_per_fiber", sex="M", fitness_z=z)
        f_cf = resolve_prior("cap_per_fiber", sex="F", fitness_z=z)
        assert m_cf is not None and f_cf is not None
        assert m_cf.mean > f_cf.mean + 0.35, (
            f"Expected male cap_per_fiber > female by >0.35 at z={z}: M={m_cf.mean}, F={f_cf.mean}"
        )

    for z in (0.0, 1.0, 2.0, 3.0):
        m_sv = resolve_prior("sv_max_mL", sex="M", age_yr=25, fitness_z=z)
        f_sv = resolve_prior("sv_max_mL", sex="F", age_yr=25, fitness_z=z)
        assert m_sv is not None and f_sv is not None
        assert m_sv.mean > f_sv.mean + 15.0, (
            f"Expected male sv_max_mL > female by >15 mL at z={z}: M={m_sv.mean}, F={f_sv.mean}"
        )


def test_fiber_csa_derived_from_mhc1_mhc2_and_alpha_slow():
    """fiber_csa_um2 must resolve consistently from alpha_slow_vl, csa_mhc1_um2, and csa_mhc2_um2,
    preserving sex dimorphism (M > F) across fitness levels.
    """
    for z in (0.0, 1.0, 2.0, 3.0):
        means_by_sex = {}
        for sex in ("M", "F"):
            p_csa = resolve_prior("fiber_csa_um2", sex=sex, fitness_z=z)
            p_alpha = resolve_prior("alpha_slow_vl", sex=sex, fitness_z=z)
            p_c1 = resolve_prior("csa_mhc1_um2", sex=sex, fitness_z=z)
            p_c2 = resolve_prior("csa_mhc2_um2", sex=sex, fitness_z=z)
            assert all(p is not None for p in (p_csa, p_alpha, p_c1, p_c2))

            expected_mean = p_alpha.mean * p_c1.mean + (1.0 - p_alpha.mean) * p_c2.mean
            rel_err = abs(p_csa.mean - expected_mean) / expected_mean
            assert rel_err <= 0.05, (
                f"fiber_csa_um2 ({sex}, z={z})={p_csa.mean:.1f} disagrees with "
                f"alpha*CSA1 + (1-alpha)*CSA2 = {expected_mean:.1f} (rel_err={rel_err:.1%})"
            )
            assert p_csa.sd_individual > 0.0
            assert p_csa.ci95_lo < p_csa.mean < p_csa.ci95_hi
            means_by_sex[sex] = p_csa.mean

        assert means_by_sex["M"] > means_by_sex["F"] + 250.0, (
            f"Expected male mean fiber_csa_um2 > female by >250 um^2 at z={z}: {means_by_sex}"
        )


def test_acute_fick_draws_unified_with_priors_yaml():
    """acute.py Fick population draws for alpha_slow, mito_scale, body_mass_kg, hb_g_dl,
    and sv_per_ffm_mL_kg must come directly from models/priors.yaml (no split-brain constants).
    """
    from wob_physio.acute import sample_fick_population_prior

    mito_ref = resolve_prior("mitovd_pct", sex="all", fitness_z=0.0).mean
    for sex in ("M", "F"):
        for z in (0.0, 2.0):
            draws = sample_fick_population_prior(4000, sex=sex, age_yr=25, fitness_z=z, seed=42)
            p_alpha = resolve_prior("alpha_slow_vl", sex=sex, fitness_z=z)
            p_mito = resolve_prior("mitovd_pct", sex="all", fitness_z=z)
            p_mass = resolve_prior("body_mass_kg", sex=sex, fitness_z=z)
            p_hb = resolve_prior("hb_g_dl", sex=sex, fitness_z=z)
            p_svf = resolve_prior("sv_per_ffm_mL_kg", sex="all", fitness_z=z)

            drawn_alpha = float(draws["parameter_samples"]["M_legs_alpha_slow"].mean())
            drawn_mito = float(draws["parameter_samples"]["M_legs_mito_scale"].mean())
            drawn_mass = float(draws["derived"]["body_mass_kg"].mean())
            drawn_hb = float(draws["parameter_samples"]["Hb_conc"].mean())
            drawn_svf = float(draws["derived"]["sv_per_ffm_mL_kg"].mean())

            assert math.isclose(drawn_alpha, p_alpha.mean, abs_tol=0.02), (
                f"acute.py alpha_slow ({sex}, z={z})={drawn_alpha:.3f} != priors.yaml {p_alpha.mean:.3f}"
            )
            assert math.isclose(drawn_mito, p_mito.mean / mito_ref, rel_tol=0.04), (
                f"acute.py mito_scale ({sex}, z={z})={drawn_mito:.3f} != mitovd_pct/ref={p_mito.mean/mito_ref:.3f}"
            )
            assert math.isclose(drawn_mass, p_mass.mean, abs_tol=0.6), (
                f"acute.py body_mass_kg ({sex}, z={z})={drawn_mass:.2f} != priors.yaml {p_mass.mean:.2f}"
            )
            assert math.isclose(drawn_hb, p_hb.mean, abs_tol=0.15), (
                f"acute.py Hb ({sex}, z={z})={drawn_hb:.2f} != priors.yaml {p_hb.mean:.2f}"
            )
            assert math.isclose(drawn_svf, p_svf.mean, abs_tol=0.05), (
                f"acute.py sv_per_ffm ({sex}, z={z})={drawn_svf:.2f} != priors.yaml {p_svf.mean:.2f}"
            )






