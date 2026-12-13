"""Tests for the VO2max & Mitochondrial Training Plan Optimizer (utils/planner.py)."""

import numpy as np

from wob_physio.planner import (
    AthleteProfileInput,
    PlanConstraints,
    compute_vo2max_plan,
    format_plan_markdown,
    replan_next_week_from_feedback,
    run_plan_mc_uncertainty,
)


def test_polarized_zone2_emerges_naturally_for_high_volume_elite_and_trained():
    pogi = AthleteProfileInput(
        sex="M",
        age_yr=27.0,
        fitness_z=3.0,
        vo2max_rel=85.0,
        hr_rest_bpm=42.0,
        hr_max_bpm=200.0,
    )
    constraints = PlanConstraints(
        modality_key="cycling",
        objective_key="balanced",
        total_weeks=8,
        max_sessions_per_week=7,
        max_session_min=180,
        include_taper=True,
        guardrail_strictness="standard",
    )
    plan = compute_vo2max_plan(pogi, constraints)

    # Exact total days (8 wk * 7 d = 56 daily phases)
    assert len(plan.program.phases) == 56
    # Zone 2 + Z5 polarized distribution emerges naturally without hardcoded bias
    assert plan.zone_distribution["Z2 Base"] >= 75.0
    assert plan.zone_distribution["Z3/Z4 Threshold"] == 0.0
    assert plan.zone_distribution["Z5 VO2max"] > 0.0

    # Must outperform Threshold-Heavy and stay safer than Condensed HIIT
    by_name = {b["Strategy"]: b for b in plan.benchmarks}
    opt = by_name["Recommended Optimal Plan"]
    thr = by_name["Threshold-Heavy (THR)"]
    hiit = by_name["Condensed HIIT (Back-to-Back Z5)"]
    assert opt["VO2max Δ (%)"] > thr["VO2max Δ (%)"]
    assert opt["Sust. Power Δ (%)"] > thr["Sust. Power Δ (%)"]
    assert opt["End Q_mito"] > hiit["End Q_mito"]

    # Closed-loop feedback replanner adapts when sleep=-10 & session felt awful
    replan = replan_next_week_from_feedback(
        plan, checkin_week=4, sleep_delta=-10, session_feedback="felt_awful"
    )
    assert replan["n_changed"] >= 1
    assert replan["end_ot"] < replan["ot_after"]
    assert replan["end_q"] > replan["q_after"]


def test_measurements_narrow_vo2max_confidence_interval():
    constraints = PlanConstraints(
        modality_key="rowing",
        objective_key="vo2max",
        total_weeks=8,
        max_sessions_per_week=4,
        max_session_min=45,
        include_taper=True,
    )
    plan_unknown = compute_vo2max_plan(AthleteProfileInput(), constraints)
    mc_unknown = run_plan_mc_uncertainty(plan_unknown, n_samples=35, seed=42)

    plan_measured = compute_vo2max_plan(
        AthleteProfileInput(
            sex="M",
            age_yr=32.0,
            fitness_z=1.0,
            vo2max_rel=48.0,
            hr_rest_bpm=56.0,
            hr_max_bpm=190.0,
        ),
        constraints,
    )
    mc_measured = run_plan_mc_uncertainty(plan_measured, n_samples=35, seed=42)

    w_unknown = mc_unknown["headlines"]["VO2max_rel"]["full_width95"]
    w_measured = mc_measured["headlines"]["VO2max_rel"]["full_width95"]
    assert w_measured < w_unknown * 0.5

    md = format_plan_markdown(plan_measured, mc_measured)
    assert "Weekly Per-Session Calendar" in md
    assert "VO2max" in md


def test_moderate_volume_rowing_tt_avoids_all_threshold_stacking():
    """At 6x60 min/wk for a trained 24-yr-old (VO2max=56), whole-body rowing TT
    plans emergently select polarized Z2 + Z5 rather than stacking 6 days/wk of
    Z4/Z5 threshold intervals."""
    for fz in (None, 2.0):
        athlete = AthleteProfileInput(sex="M", age_yr=24.0, fitness_z=fz, vo2max_rel=56.0)
        plan = compute_vo2max_plan(
            athlete,
            PlanConstraints(
                modality_key="rowing",
                objective_key="power",
                total_weeks=8,
                max_sessions_per_week=6,
                max_session_min=60,
                include_taper=True,
                guardrail_strictness="standard",
            ),
        )
        assert plan.zone_distribution["Z2 Base"] >= 75.0, (
            f"rowing (fz={fz}): expected >=75% Z2, got {plan.zone_distribution}"
        )
        assert plan.zone_distribution["Z3/Z4 Threshold"] == 0.0
        assert plan.zone_distribution["Z5 VO2max"] > 0.0
        vo2_gain_pct = (plan.nominal["fold_changes"]["VO2_max_scale"] - 1.0) * 100.0
        assert 3.0 < vo2_gain_pct < 12.5

