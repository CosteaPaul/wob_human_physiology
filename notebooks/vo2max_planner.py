import marimo

__generated_with = "0.22.5"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import sys
    from pathlib import Path

    import altair as alt
    import marimo as mo
    import numpy as np
    import pandas as pd

    _nb_dir = mo.notebook_dir()
    _root = Path(_nb_dir).resolve().parent if _nb_dir is not None else Path(__file__).resolve().parent.parent
    if str(_root) not in sys.path:
        sys.path.insert(0, str(_root))

    from utils.planner import (
        OBJECTIVE_PROFILES,
        PLANNER_MODALITIES,
        AthleteProfileInput,
        PlanConstraints,
        compute_vo2max_plan,
        format_plan_markdown,
        replan_next_week_from_feedback,
        run_plan_mc_uncertainty,
    )

    return (
        AthleteProfileInput,
        OBJECTIVE_PROFILES,
        PLANNER_MODALITIES,
        PlanConstraints,
        alt,
        compute_vo2max_plan,
        format_plan_markdown,
        mo,
        np,
        pd,
        replan_next_week_from_feedback,
        run_plan_mc_uncertainty,
    )


@app.cell(hide_code=True)
def _(mo):
    import os as _os

    _sb = _os.getenv("WOB_SANDBOX_URL", "").strip()
    _banner = (
        mo.callout(
            mo.md(
                f"🔬 **Shared App Mode:** Want to inspect/edit the ODEs or plug in your own AI API key? "
                f"[**Open This Planner in a Live Marimo Sandbox →**]({_sb}?notebook=notebooks/vo2max_planner.py)"
            ),
            kind="info",
        )
        if _sb
        else mo.md("")
    )
    mo.vstack([
        _banner,
        mo.md("""
    # Per-Session VO2max & Mitochondrial Training Plan Generator
    Computes a **day-by-day** endurance training plan directly from the daily adaptation ODE (`models/adaptation.ant`) for **any generic athlete (no digital twin required)**.

    - **Discrete coach-grade session menu (`REST`, `Z2 Base`, `Z3 Tempo`, `Z4 Threshold`, `Z5 VO2max`):** No hardcoded polarized bias — the ODE itself chooses the optimal mix of sessions under **Pontzer energy-budget**, **above-LT1 sympathetic/glycogen**, and **severe-domain ROS (`Q_mito`)** constraints (grounded in Stöggl & Sperlich 2014, Flockhart 2021, Hoppeler 1985).
    - **Honest confidence bands:** Leave unknown traits blank to use stratified model group priors (`models/priors.yaml`), and see how much uncertainty is reducible by self-measurements vs. biological responder variance.
    - **Closed-loop daily feedback:** Test how the planner adapts the upcoming week when you log *"Sleep score -10"* or *"Yesterday's session felt awful"*.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(OBJECTIVE_PROFILES, PLANNER_MODALITIES, mo):
    # --- Athlete Profile Inputs (Zero-Twin / Progressive Disclosure) ---
    ui_sex = mo.ui.dropdown(
        options={"Unknown (population)": None, "Male": "M", "Female": "F"},
        value="Unknown (population)",
        label="Sex",
    )
    ui_cohort = mo.ui.dropdown(
        options={
            "Unknown (infer / average)": None,
            "Sedentary": "sedentary",
            "Untrained / Beginner": "untrained",
            "Recreationally Active": "recreationally_active",
            "Trained Endurance": "trained",
            "Elite": "elite",
        },
        value="Trained Endurance",
        label="Current Fitness Level",
    )
    ui_know_age = mo.ui.checkbox(value=False, label="Know Age?")
    ui_age = mo.ui.slider(18, 70, value=30, step=1, label="Age (yr)", debounce=True)

    ui_know_vo2 = mo.ui.checkbox(value=False, label="Know VO2max (watch/lab)?")
    ui_vo2 = mo.ui.slider(26.0, 90.0, value=62.0, step=0.5, label="VO2max (mL/kg/min)", debounce=True)

    ui_know_hr_rest = mo.ui.checkbox(value=False, label="Know Resting HR?")
    ui_hr_rest = mo.ui.slider(38.0, 88.0, value=50.0, step=1.0, label="Resting HR (bpm)", debounce=True)

    ui_know_hr_max = mo.ui.checkbox(value=False, label="Know Max HR?")
    ui_hr_max = mo.ui.slider(150.0, 210.0, value=192.0, step=1.0, label="Max HR (bpm)", debounce=True)

    # --- Goal & Schedule Constraints ---
    _mod_options = {v["label"]: k for k, v in PLANNER_MODALITIES.items()}
    ui_modality = mo.ui.dropdown(
        options=_mod_options,
        value=PLANNER_MODALITIES["cycling"]["label"],
        label="Primary Sport / Modality",
    )

    _obj_options = {v["label"]: k for k, v in OBJECTIVE_PROFILES.items()}
    ui_objective = mo.ui.dropdown(
        options=_obj_options,
        value=OBJECTIVE_PROFILES["balanced"]["label"],
        label="Training Goal",
    )

    ui_weeks = mo.ui.slider(4, 16, value=8, step=1, label="Block Length (weeks)", debounce=True)
    ui_sessions = mo.ui.slider(2, 7, value=6, step=1, label="Max Sessions / Week", debounce=True)
    ui_duration = mo.ui.slider(30, 180, value=120, step=15, label="Max Session Duration (min)", debounce=True)
    ui_taper = mo.ui.checkbox(value=True, label="Include 1-Week Supercompensation Taper")
    ui_guardrail = mo.ui.dropdown(
        options={
            "Conservative (low fatigue, wide safety margin)": "conservative",
            "Standard (balanced performance & safety)": "standard",
            "Aggressive (push close to ROS/Pontzer limit)": "aggressive",
        },
        value="Standard (balanced performance & safety)",
        label="Fatigue / Overtraining Guardrail",
    )

    _athlete_card = mo.vstack([
        mo.md("### 1A. Athlete Profile (Optional Self-Measurements)"),
        mo.hstack([ui_sex, ui_cohort], justify="start", gap=1.2),
        mo.hstack([
            mo.vstack([ui_know_age, ui_age]),
            mo.vstack([ui_know_vo2, ui_vo2]),
        ], justify="start", gap=1.2),
        mo.hstack([
            mo.vstack([ui_know_hr_rest, ui_hr_rest]),
            mo.vstack([ui_know_hr_max, ui_hr_max]),
        ], justify="start", gap=1.2),
    ])

    _goal_card = mo.vstack([
        mo.md("### 1B. Goal & Real-World Schedule"),
        mo.hstack([ui_modality, ui_objective], justify="start", gap=1.2),
        mo.hstack([ui_weeks, ui_sessions, ui_duration], justify="start", gap=1.2),
        mo.hstack([ui_guardrail, ui_taper], justify="start", gap=1.5),
    ])

    mo.hstack([_athlete_card, _goal_card], widths=[1, 1], gap=2.0)
    return (
        ui_age,
        ui_cohort,
        ui_duration,
        ui_guardrail,
        ui_hr_max,
        ui_hr_rest,
        ui_know_age,
        ui_know_hr_max,
        ui_know_hr_rest,
        ui_know_vo2,
        ui_modality,
        ui_objective,
        ui_sessions,
        ui_sex,
        ui_taper,
        ui_vo2,
        ui_weeks,
    )


@app.cell(hide_code=True)
def _(
    AthleteProfileInput,
    PlanConstraints,
    compute_vo2max_plan,
    run_plan_mc_uncertainty,
    ui_age,
    ui_cohort,
    ui_duration,
    ui_guardrail,
    ui_hr_max,
    ui_hr_rest,
    ui_know_age,
    ui_know_hr_max,
    ui_know_hr_rest,
    ui_know_vo2,
    ui_modality,
    ui_objective,
    ui_sessions,
    ui_sex,
    ui_taper,
    ui_vo2,
    ui_weeks,
):
    athlete_in = AthleteProfileInput(
        sex=ui_sex.value,
        age_yr=float(ui_age.value) if ui_know_age.value else None,
        fitness_cohort=ui_cohort.value,
        vo2max_rel=float(ui_vo2.value) if ui_know_vo2.value else None,
        hr_rest_bpm=float(ui_hr_rest.value) if ui_know_hr_rest.value else None,
        hr_max_bpm=float(ui_hr_max.value) if ui_know_hr_max.value else None,
        alpha_slow_vl=None,
    )
    constraints = PlanConstraints(
        modality_key=ui_modality.value,
        objective_key=ui_objective.value,
        total_weeks=int(ui_weeks.value),
        max_sessions_per_week=int(ui_sessions.value),
        max_session_min=int(ui_duration.value),
        include_taper=bool(ui_taper.value),
        guardrail_strictness=ui_guardrail.value,
    )

    computed_plan = compute_vo2max_plan(athlete_in, constraints)
    mc_results = run_plan_mc_uncertainty(computed_plan, n_samples=35, seed=42)
    return computed_plan, mc_results


@app.cell(hide_code=True)
def _(computed_plan, format_plan_markdown, mc_results, mo, pd):
    _hl = mc_results["headlines"]
    _vo2 = _hl["VO2max_rel"]
    _mito = _hl["Modality_Vv_mito"]
    _pwr = _hl["Maintained_Power_scale"]
    _hr = _hl["HR_rest"]
    _zd = computed_plan.zone_distribution

    _stats_row = mo.hstack(
        [
            mo.stat(
                label=f"Projected VO2max (Wk {computed_plan.constraints.total_weeks})",
                value=f"{_vo2['mean']:.1f} mL/kg/min",
                caption=f"{_vo2['pct_mean']:+.1f}% · 68% CI [{_vo2['lo68']:.1f}, {_vo2['hi68']:.1f}] · 95% CI [{_vo2['lo95']:.1f}, {_vo2['hi95']:.1f}]",
                bordered=True,
            ),
            mo.stat(
                label="Mitochondrial Density (Vv_mito)",
                value=f"{_mito['pct_mean']:+.1f}%",
                caption=f"68% CI [{_mito['pct_lo68']:+.1f}%, {_mito['pct_hi68']:+.1f}%] · 95% CI [{_mito['pct_lo95']:+.1f}%, {_mito['pct_hi95']:+.1f}%]",
                bordered=True,
            ),
            mo.stat(
                label="Sustainable Power (V/P4 · TT)",
                value=f"{_pwr['pct_mean']:+.1f}%",
                caption=f"68% CI [{_pwr['pct_lo68']:+.1f}%, {_pwr['pct_hi68']:+.1f}%] · 95% CI [{_pwr['pct_lo95']:+.1f}%, {_pwr['pct_hi95']:+.1f}%]",
                bordered=True,
            ),
            mo.stat(
                label="Emergent Zone Split (by min)",
                value=f"{_zd['Z2 Base']:.0f}% Z2 / {_zd['Z5 VO2max']:.0f}% Z5",
                caption=f"Z3/Z4 Threshold: {_zd['Z3/Z4 Threshold']:.0f}% · Rest HR: {_hr['mean']:.1f} bpm",
                bordered=True,
            ),
        ],
        widths="equal",
        gap=1.0,
    )

    _red_pct = _vo2["reducible_ci_pct"]
    _irred_pct = max(0.0, 100.0 - _red_pct)
    _ci_callout = mo.callout(
        mo.md(
            f"**Confidence Interval Transparency ({computed_plan.priors.measured_count}/{computed_plan.priors.total_count} traits measured):** "
            f"Week-{computed_plan.constraints.total_weeks} VO2max 95% CI width is **`{_vo2['full_width95']:.1f} mL/kg/min`** "
            f"(~**`{_red_pct:.0f}%`** reducible via baseline measurements / twin · ~**`{_irred_pct:.0f}%`** biological responder spread)."
        ),
        kind="info" if computed_plan.priors.measured_count > 0 else "warn",
    )

    _warn_blocks = [mo.callout(mo.md(f"**Note:** {_w}"), kind="warn") for _w in computed_plan.warnings]

    _phase_df = pd.DataFrame(computed_plan.phase_prescriptions)
    _cal_df = pd.DataFrame(computed_plan.calendar_rows)
    _md_export = format_plan_markdown(computed_plan, mc_results)
    _dl_btn = mo.download(
        data=_md_export.encode("utf-8"),
        filename=f"vo2max_daily_plan_{computed_plan.constraints.modality_key}_{computed_plan.constraints.total_weeks}wk.md",
        mimetype="text/markdown",
        label="Download Per-Session Plan (.md)",
    )

    mo.vstack([
        mo.md("## 2. Your Computed Per-Session Plan"),
        _stats_row,
        _ci_callout,
        *_warn_blocks,
        mo.hstack([mo.md("### Phase Overview"), _dl_btn], justify="space-between", align="center"),
        mo.ui.table(_phase_df, selection=None),
        mo.md("### Weekly Per-Session Calendar (Mon–Sun)"),
        mo.ui.table(_cal_df, selection=None),
    ])
    return


@app.cell(hide_code=True)
def _(computed_plan, mo):
    ui_fb_week = mo.ui.slider(
        1,
        max(1, computed_plan.constraints.total_weeks - 1),
        value=min(4, max(1, computed_plan.constraints.total_weeks - 1)),
        step=1,
        label="Check-In Week",
        debounce=True,
    )
    ui_fb_sleep = mo.ui.slider(-10, 5, value=-8, step=1, label="Sleep / Readiness Score Δ (-10 = awful, 0 = normal)", debounce=True)
    ui_fb_session = mo.ui.dropdown(
        options={
            "As planned": "as_planned",
            "Yesterday's session felt awful / dead legs": "felt_awful",
            "Skipped yesterday's session": "skipped",
        },
        value="Yesterday's session felt awful / dead legs",
        label="Last Session Feedback",
    )
    mo.vstack([
        mo.md("## 3. Live Daily Check-In & Replan Simulator (MPC Feedback)"),
        mo.md("Simulate logging poor sleep or a rough session mid-block — the ODE perturbs today's recovery state (`Overtraining_load`, `Q_mito`) and re-optimizes the upcoming 7 days."),
        mo.hstack([ui_fb_week, ui_fb_sleep, ui_fb_session], justify="start", gap=1.5),
    ])
    return ui_fb_session, ui_fb_sleep, ui_fb_week


@app.cell(hide_code=True)
def _(
    computed_plan,
    mo,
    pd,
    replan_next_week_from_feedback,
    ui_fb_session,
    ui_fb_sleep,
    ui_fb_week,
):
    _rep = replan_next_week_from_feedback(
        computed_plan,
        checkin_week=int(ui_fb_week.value),
        sleep_delta=int(ui_fb_sleep.value),
        session_feedback=ui_fb_session.value,
    )
    _rep_df = pd.DataFrame(_rep["comparison_rows"])
    _summary = mo.callout(
        mo.md(
            f"**Week {int(ui_fb_week.value)} State Perturbation:** "
            f"`Overtraining_load` `{_rep['ot_before']:.2f} → {_rep['ot_after']:.2f}` (recovers to **`{_rep['end_ot']:.2f}`** by Sun) · "
            f"`Q_mito` `{_rep['q_before']:.2f} → {_rep['q_after']:.2f}` (recovers to **`{_rep['end_q']:.2f}`** by Sun) · "
            f"**`{_rep['n_changed']}` day(s) adjusted**."
        ),
        kind="info" if _rep["n_changed"] == 0 else "warn",
    )
    mo.vstack([_summary, mo.ui.table(_rep_df, selection=None)])
    return


@app.cell(hide_code=True)
def _(alt, computed_plan, mc_results, mo, pd):
    _df = mc_results["summary_df"]
    _total_wk = float(computed_plan.constraints.total_weeks)
    _seg = computed_plan.primary_segment

    def _band_chart(metric_name, y_col_prefix, title, y_title, color):
        _sub = _df[_df["metric"] == metric_name]
        _m = f"{y_col_prefix}mean" if y_col_prefix else "mean"
        _lo68 = f"{y_col_prefix}lo68" if y_col_prefix else "lo68"
        _hi68 = f"{y_col_prefix}hi68" if y_col_prefix else "hi68"
        _lo95 = f"{y_col_prefix}lo95" if y_col_prefix else "lo95"
        _hi95 = f"{y_col_prefix}hi95" if y_col_prefix else "hi95"

        _base = alt.Chart(_sub).encode(x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, _total_wk])))
        _b95 = _base.mark_area(opacity=0.18, color=color).encode(
            y=alt.Y(f"{_lo95}:Q", title=y_title, scale=alt.Scale(zero=False)),
            y2=f"{_hi95}:Q",
        )
        _b68 = _base.mark_area(opacity=0.35, color=color).encode(y=f"{_lo68}:Q", y2=f"{_hi68}:Q")
        _line = _base.mark_line(strokeWidth=2.5, color=color).encode(
            y=f"{_m}:Q",
            tooltip=[
                alt.Tooltip("week:Q", title="Week"),
                alt.Tooltip(f"{_m}:Q", title="Mean", format=".1f"),
                alt.Tooltip(f"{_lo95}:Q", title="95% Lo", format=".1f"),
                alt.Tooltip(f"{_hi95}:Q", title="95% Hi", format=".1f"),
            ],
        )
        return (_b95 + _b68 + _line).properties(width=440, height=230, title=title)

    _c_vo2 = _band_chart("VO2max_rel", "", "VO2max Trajectory (68% & 95% CI)", "VO2max (mL/kg/min)", "#2563eb")
    _c_mito = _band_chart("Modality_Vv_mito", "pct_", "Mitochondrial Density Vv_mito (% Δ)", "Change from Baseline (%)", "#059669")
    _c_pwr = _band_chart("Maintained_Power_scale", "pct_", "Sustainable Power (% Δ)", "Change from Baseline (%)", "#d97706")

    # Daily-resolution guardrails showing day-to-day Q_mito dips & Z2/Rest recovery!
    _nom_t = computed_plan.nominal["time_weeks"]
    _nom_traj = computed_plan.nominal["trajectory"]
    _guard_df = pd.DataFrame({
        "week": _nom_t,
        "Mito Quality Q_mito (%)": _nom_traj[f"{_seg}_Q_mito"] * 100.0,
        "Adaptation Efficiency (%)": _nom_traj["Systemic_Adaptation_Eff"] * 100.0,
    }).melt(id_vars="week", var_name="Guardrail", value_name="Percent")

    _c_guard = (
        alt.Chart(_guard_df)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("week:Q", title="Week (Daily Resolution)", scale=alt.Scale(domain=[0, _total_wk])),
            y=alt.Y("Percent:Q", title="Percent (%)", scale=alt.Scale(domain=[45, 105])),
            color=alt.Color(
                "Guardrail:N",
                scale=alt.Scale(
                    domain=["Mito Quality Q_mito (%)", "Adaptation Efficiency (%)"],
                    range=["#059669", "#7c3aed"],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[alt.Tooltip("week:Q", format=".2f"), "Guardrail:N", alt.Tooltip("Percent:Q", format=".1f")],
        )
        .properties(width=440, height=230, title="Daily Recovery Sawtooth (Z5 Dip → Z2/Rest Rebound)")
    )

    _grid = alt.vconcat(
        alt.hconcat(_c_vo2, _c_mito),
        alt.hconcat(_c_pwr, _c_guard),
    )

    mo.vstack([
        mo.md("## 4. Adaptation Trajectory & Daily Recovery Sawtooth"),
        mo.md("Notice the **daily sawtooth** in the bottom-right chart: each `Z5 VO2max` session transiently dips `Q_mito`, and the intervening `Z2 Base` / `REST` days let it rebound before the next hard session."),
        _grid,
    ])
    return


@app.cell(hide_code=True)
def _(computed_plan, mo, pd):
    _bench_df = pd.DataFrame(computed_plan.benchmarks)
    _priors_df = pd.DataFrame(computed_plan.priors.table_rows)

    mo.vstack([
        mo.md("## 5. Why This Plan? — Head-to-Head Strategy Comparison (Same Time Budget)"),
        mo.ui.table(_bench_df, selection=None),
        mo.accordion({
            "6. Transparency: Active Athlete Priors & Literature Strata (click to inspect)": mo.vstack([
                mo.md(f"Effective structural cohort: **`{computed_plan.priors.cohort_effective}`**."),
                mo.ui.table(_priors_df, selection=None),
            ])
        }),
    ])
    return


if __name__ == "__main__":
    app.run()
