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

    from wob_physio.planner import (
        OBJECTIVE_PROFILES,
        PLANNER_MODALITIES,
        AthleteProfileInput,
        PlanConstraints,
        compute_vo2max_plan,
        format_plan_markdown,
        replan_next_week_from_feedback,
        run_pareto_mc_uncertainty,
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
        run_pareto_mc_uncertainty,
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
    Computes a **day-by-day** endurance training plan directly from the unified whole-body physiological ODE (`models/main.ant`: muscle, heart, bloodstream, liver, bone, and tendon), continuously validated against the empirical literature suite.

    - **Discrete coach-grade session menu (`REST`, `Z2 Base`, `Z3 Tempo`, `Z4 Threshold`, `Z5 VO2max`):** No hardcoded polarized bias — the ODE evaluates the full modality space under **sustained alimentary metabolic ceiling (`liver.ant` IGF-1 & T3)**, **cardiac β-adrenergic receptor desensitization (`heart.ant`)**, and **oxidative ROS mitophagy (`muscle.ant`)** constraints calibrated to empirical exercise physiology literature.
    - **Honest confidence bands:** Leave unknown traits blank to sample from stratified population priors, and see how much uncertainty is reducible by self-measurements vs. biological responder variance.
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
            "p16 (z = -1.0)": -1.0,
            "p50 (z =  0.0)": 0.0,
            "p84 (z = +1.0)": 1.0,
            "p98 (z = +2.0)": 2.0,
            "p99.9 (z = +3.0)": 3.0,
        },
        value="p98 (z = +2.0)",
        label="Current Fitness Quantile",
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
            "Aggressive (push close to ROS / metabolic ceiling)": "aggressive",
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

    ui_run_plan = mo.ui.run_button(
        label="🚀 Compute Training Plan",
        kind="success",
    )

    mo.vstack([
        mo.hstack([_athlete_card, _goal_card], widths=[1, 1], gap=2.0),
        mo.hstack([
            ui_run_plan,
            mo.md("_Adjust any sliders above, then click to solve 28 coupled multi-organ ODE schedules (~20–25 s)._"),
        ], justify="start", align="center", gap=1.2),
    ])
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
        ui_run_plan,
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
    mo,
    run_pareto_mc_uncertainty,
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
    ui_run_plan,
    ui_sessions,
    ui_sex,
    ui_taper,
    ui_vo2,
    ui_weeks,
):
    mo.stop(
        not ui_run_plan.value,
        mo.callout(
            mo.md(
                "Configure your athlete profile and schedule above, then click **🚀 Compute Training Plan** "
                "to run the multi-organ ODE optimizer, Pareto frontier, and dense state trace."
            ),
            kind="info",
        ),
    )

    athlete_in = AthleteProfileInput(
        sex=ui_sex.value,
        age_yr=float(ui_age.value) if ui_know_age.value else None,
        fitness_z=ui_cohort.value,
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

    with mo.status.spinner(title="Solving coupled multi-organ ODE schedules, Pareto front & dense state trace…"):
        computed_plan = compute_vo2max_plan(athlete_in, constraints)
        mc_results = run_plan_mc_uncertainty(computed_plan, n_samples=35, seed=42)
        pareto_mc = run_pareto_mc_uncertainty(computed_plan, n_samples=24, seed=42)
    return computed_plan, mc_results, pareto_mc


@app.cell(hide_code=True)
def _(alt, computed_plan, mo, pareto_mc, pd):
    _cand_df = pd.DataFrame(computed_plan.candidates)
    _front_mc_df = pd.DataFrame(pareto_mc["frontier_rows"])

    _strict = computed_plan.constraints.guardrail_strictness
    _ot_lim = 0.25 if _strict == "conservative" else (0.55 if _strict == "aggressive" else 0.38)

    _sel_row = _cand_df[_cand_df["is_selected"]].iloc[0]
    _z2_rows = _cand_df[_cand_df["style"] == "Pure Z2 (Base)"]
    _z2_obj = float(_z2_rows.iloc[0]["objective_pct"]) if len(_z2_rows) else float(_cand_df["objective_pct"].min())
    _sel_obj = float(_sel_row["objective_pct"])
    _min_obj = float(_cand_df["objective_pct"].min())
    _max_obj = float(_cand_df["objective_pct"].max())
    _mu_vs_z2 = _sel_obj - _z2_obj
    _spread_all = _max_obj - _min_obj

    _prob_z2 = pareto_mc.get("prob_selected_beats_z2")
    _d_lo = pareto_mc.get("paired_diff_lo68")
    _d_hi = pareto_mc.get("paired_diff_hi68")
    _paired_str = (
        f" (68% CI `{_d_lo:+.1f}%` to `{_d_hi:+.1f}%`, beats Pure Z2 in **`{_prob_z2:.0f}%`** of paired athlete draws)"
        if _prob_z2 is not None and _d_lo is not None and _d_hi is not None
        else ""
    )

    _mu_callout = mo.callout(
        mo.md(
            f"**Marginal Utility of Modality (`{computed_plan.priors.quantile_label}` · "
            f"{computed_plan.constraints.max_sessions_per_week}×{computed_plan.constraints.max_session_min} min/wk):** "
            f"Best safe plan (**`{_sel_row['plan_label']}`**) yields **`{_sel_obj:+.1f}%`** weighted gain vs. "
            f"**`{_z2_obj:+.1f}%`** for Pure Z2 → **`{_mu_vs_z2:+.1f}%`** marginal gain{_paired_str}. "
            f"Total spread across all {len(_cand_df)} same-time plans is **`{_spread_all:.1f}%`**."
        ),
        kind="info",
    )

    _style_domain = ["Pure Z2 (Base)", "Polarized (Z2 + Z5)", "Tempo (Z3)", "Threshold (Z4)"]
    _style_range = ["#10b981", "#2563eb", "#f59e0b", "#ef4444"]
    _color_enc = alt.Color(
        "style:N",
        title="Modality",
        scale=alt.Scale(domain=_style_domain, range=_style_range),
        legend=alt.Legend(orient="bottom"),
    )
    _tt = [
        alt.Tooltip("plan_label:N", title="Plan"),
        alt.Tooltip("style:N", title="Style"),
        alt.Tooltip("objective_pct:Q", title="Objective Gain (%)", format="+.1f"),
        alt.Tooltip("vo2_pct:Q", title="VO2max Δ (%)", format="+.1f"),
        alt.Tooltip("mito_pct:Q", title="Mito Density Δ (%)", format="+.1f"),
        alt.Tooltip("power_pct:Q", title="Sust. Power Δ (%)", format="+.1f"),
        alt.Tooltip("peak_ot:Q", title="Peak Strain (OT)", format=".2f"),
        alt.Tooltip("end_q_pct:Q", title="End Q_mito (%)", format=".1f"),
    ]

    _pf_strain = _cand_df[_cand_df["is_pareto_strain"]].sort_values("peak_ot")
    _c_err_y = (
        alt.Chart(_front_mc_df)
        .mark_rule(strokeWidth=1.8, opacity=0.45)
        .encode(
            x="peak_ot:Q",
            y=alt.Y("obj_lo68:Q", title="Projected Objective Gain (%)", scale=alt.Scale(zero=False)),
            y2="obj_hi68:Q",
            color=_color_enc,
        )
    )
    _c_err_x = (
        alt.Chart(_front_mc_df)
        .mark_rule(strokeWidth=1.8, opacity=0.45)
        .encode(
            x=alt.X("ot_lo68:Q", title="Peak Overtraining Strain (Lower is Safer)"),
            x2="ot_hi68:Q",
            y="objective_pct:Q",
            color=_color_enc,
        )
    )
    _c_strain_pts = (
        alt.Chart(_cand_df)
        .mark_circle(size=85, opacity=0.82)
        .encode(
            x=alt.X("peak_ot:Q", title="Peak Overtraining Strain (Lower is Safer)"),
            y=alt.Y("objective_pct:Q", title="Projected Objective Gain (%)", scale=alt.Scale(zero=False)),
            color=_color_enc,
            tooltip=_tt,
        )
    )
    _c_strain_front = (
        alt.Chart(_pf_strain)
        .mark_line(color="#0f172a", strokeWidth=2.0, strokeDash=[5, 3])
        .encode(x="peak_ot:Q", y="objective_pct:Q")
    )
    _c_strain_sel = (
        alt.Chart(_cand_df[_cand_df["is_selected"]])
        .mark_point(shape="diamond", size=220, filled=False, stroke="#0f172a", strokeWidth=2.5)
        .encode(x="peak_ot:Q", y="objective_pct:Q", tooltip=_tt)
    )
    _c_strain_lim = (
        alt.Chart(pd.DataFrame({"lim": [_ot_lim]}))
        .mark_rule(color="#dc2626", strokeDash=[3, 3], strokeWidth=1.5)
        .encode(x="lim:Q")
    )
    _chart_strain = (_c_err_x + _c_err_y + _c_strain_front + _c_strain_pts + _c_strain_sel + _c_strain_lim).properties(
        width=760,
        height=300,
        title="Pareto Front: Adaptation Gain vs. Fatigue Strain (68% X/Y CI on Frontier · Dashed Red = Guardrail)",
    )

    mo.vstack([
        mo.md("## 2. Pareto Front & Marginal Utility of Modality (Same Time Budget)"),
        _mu_callout,
        _chart_strain,
    ])
    return


@app.cell(hide_code=True)
def _(computed_plan, format_plan_markdown, mc_results, mo, pd):
    _hl = mc_results["headlines"]
    _vo2 = _hl["VO2max_rel"]
    _mito = _hl["Modality_Vv_mito"]
    _pwr = _hl["Maintained_Power_scale"]
    _hr = _hl["HR_rest"]
    _zd = computed_plan.zone_distribution

    # Largest-remainder integer rounding so Z2 + Z3/Z4 + Z5 always sums to 100%
    _z_raw = [
        ("Z2 Base", float(_zd.get("Z2 Base", 0.0)), "#10b981"),
        ("Z3/Z4", float(_zd.get("Z3/Z4 Threshold", 0.0)), "#f59e0b"),
        ("Z5", float(_zd.get("Z5 VO2max", 0.0)), "#ef4444"),
    ]
    _z_sum = sum(_v for _, _v, _ in _z_raw)
    if _z_sum > 0:
        _z_norm = [100.0 * _v / _z_sum for _, _v, _ in _z_raw]
        _z_ints = [int(_x) for _x in _z_norm]
        _z_rem = 100 - sum(_z_ints)
        for _idx in sorted(range(len(_z_norm)), key=lambda _i: _z_norm[_i] - _z_ints[_i], reverse=True)[:_z_rem]:
            _z_ints[_idx] += 1
    else:
        _z_ints = [0, 0, 0]

    _bar_segs = "".join(
        f'<div style="width:{_pct}%;background:{_col};height:100%;" title="{_lbl}: {_pct}%"></div>'
        for (_lbl, _, _col), _pct in zip(_z_raw, _z_ints)
        if _pct > 0
    )
    _legend_items = "".join(
        f'<span style="display:inline-flex;align-items:center;gap:4px;font-size:12px;font-weight:600;color:#1e293b;">'
        f'<span style="width:8px;height:8px;border-radius:2px;background:{_col};display:inline-block;"></span>'
        f"{_lbl} {_pct}%</span>"
        for (_lbl, _, _col), _pct in zip(_z_raw, _z_ints)
    )
    _zone_card = mo.Html(
        f'<div style="border:1px solid #e2e8f0;border-radius:8px;padding:16px 20px;height:100%;'
        f'display:flex;flex-direction:column;justify-content:space-between;background:#ffffff;box-sizing:border-box;">'
        f'<div style="font-size:12px;color:#64748b;margin-bottom:8px;">Emergent Zone Split (by min)</div>'
        f'<div style="display:flex;width:100%;height:14px;border-radius:7px;overflow:hidden;background:#f1f5f9;margin-bottom:8px;">'
        f"{_bar_segs}</div>"
        f'<div style="display:flex;flex-wrap:wrap;gap:10px;margin-bottom:4px;">{_legend_items}</div>'
        f'<div style="font-size:11px;color:#64748b;">Rest HR: {_hr["mean"]:.1f} bpm</div>'
        f"</div>"
    )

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
            _zone_card,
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
            f"(~**`{_red_pct:.0f}%`** reducible via baseline measurements · ~**`{_irred_pct:.0f}%`** biological responder spread)."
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
        mo.md("## 3. Your Computed Per-Session Plan"),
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
    ui_run_replan = mo.ui.run_button(
        label="🔄 Run Week Check-In & Replan",
        kind="warn",
    )
    mo.vstack([
        mo.md("## 4. Live Daily Check-In & Replan Simulator (MPC Feedback)"),
        mo.md("Simulate logging poor sleep or a rough session mid-block — the ODE perturbs today's organ recovery states (`H_adrenergic_fatigue`, hepatic `L_IGF1_rel`) and re-optimizes the upcoming 7 days."),
        mo.hstack([ui_fb_week, ui_fb_sleep, ui_fb_session], justify="start", gap=1.5),
        ui_run_replan,
    ])
    return ui_fb_session, ui_fb_sleep, ui_fb_week, ui_run_replan


@app.cell(hide_code=True)
def _(
    computed_plan,
    mo,
    pd,
    replan_next_week_from_feedback,
    ui_fb_session,
    ui_fb_sleep,
    ui_fb_week,
    ui_run_replan,
):
    mo.stop(
        not ui_run_replan.value,
        mo.md("_Set your simulated mid-block sleep/session feedback above and click **🔄 Run Week Check-In & Replan** (~20 s)._"),
    )
    with mo.status.spinner(title="Re-optimizing upcoming 7 days from perturbed organ state…"):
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
            f"Cardiac β-AR fatigue `{_rep['ot_before']:.2f} → {_rep['ot_after']:.2f}` (recovers to **`{_rep['end_ot']:.2f}`** by Sun) · "
            f"Hepatic IGF-1 `{_rep['q_before']:.2f} → {_rep['q_after']:.2f}` (recovers to **`{_rep['end_q']:.2f}`** by Sun) · "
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

    # Organ-level recovery guardrails: hepatic IGF-1, cardiac beta-AR sensitivity, and bone formation!
    _trace = computed_plan.nominal.get("trace")
    if _trace is not None and "time_weeks" in _trace:
        _nom_t = _trace["time_weeks"]
        _nom_src = _trace
    else:
        _nom_t = computed_plan.nominal["time_weeks"]
        _nom_src = computed_plan.nominal["trajectory"]
    _guard_cols = {"week": _nom_t}
    if "L_IGF1_rel" in _nom_src:
        _guard_cols["Hepatic IGF-1 (%)"] = _nom_src["L_IGF1_rel"] * 100.0
    if "H_adrenergic_fatigue" in _nom_src:
        _guard_cols["Cardiac β-AR Sensitivity (%)"] = (1.0 - _nom_src["H_adrenergic_fatigue"]) * 100.0
    if "B_legs_Bone_formation_rel" in _nom_src:
        _guard_cols["Bone Formation P1NP (%)"] = _nom_src["B_legs_Bone_formation_rel"] * 100.0
    if len(_guard_cols) == 1:
        _guard_cols["Adaptation Efficiency (%)"] = computed_plan.nominal["trajectory"]["Systemic_Adaptation_Eff"] * 100.0
    _guard_df = pd.DataFrame(_guard_cols).melt(id_vars="week", var_name="Guardrail", value_name="Percent")

    _c_guard = (
        alt.Chart(_guard_df)
        .mark_line(strokeWidth=1.8)
        .encode(
            x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, _total_wk])),
            y=alt.Y("Percent:Q", title="Percent of Baseline (%)", scale=alt.Scale(domain=[50, 105])),
            color=alt.Color(
                "Guardrail:N",
                scale=alt.Scale(
                    domain=["Hepatic IGF-1 (%)", "Cardiac β-AR Sensitivity (%)", "Bone Formation P1NP (%)", "Adaptation Efficiency (%)"],
                    range=["#059669", "#7c3aed", "#d97706", "#64748b"],
                ),
                legend=alt.Legend(orient="bottom"),
            ),
            tooltip=[alt.Tooltip("week:Q", format=".2f"), "Guardrail:N", alt.Tooltip("Percent:Q", format=".1f")],
        )
        .properties(width=440, height=230, title="Organ Recovery Guardrails (Liver IGF-1 · Cardiac β-AR · Bone)")
    )

    _grid = alt.vconcat(
        alt.hconcat(_c_vo2, _c_mito),
        alt.hconcat(_c_pwr, _c_guard),
    )

    _blocks = [
        mo.md("## 5. Adaptation Trajectory & Organ Recovery Guardrails"),
        mo.md("The bottom-right panel tracks the actual organ bottlenecks instead of a synthetic fatigue score: **hepatic IGF-1** (energy/glycogen anabolic status), **cardiac β-adrenergic sensitivity** (autonomic freshness), and **osteoblastic bone formation (P1NP)**."),
        _grid,
    ]

    if _trace is not None and "time_weeks" in _trace:
        _tw = _trace["time_weeks"]
        _panels_spec = [
            ("B_lactate", "Blood Lactate (mM)", "mM", "#dc2626", 1.0),
            (f"M_{_seg}_Glycogen_mmol_kg_dw", f"Muscle Glycogen ({_seg})", "mmol/kg dw", "#2563eb", 1.0),
            ("L_Liver_Glycogen_g", "Liver Glycogen Reserve", "grams", "#d97706", 1.0),
            ("L_Hepcidin_rel", "Hepatic Hepcidin (IL-6 Iron Gate)", "× baseline", "#9333ea", 1.0),
            ("H_adrenergic_fatigue", "Cardiac β-Adrenergic Fatigue", "% desensitized", "#e11d48", 100.0),
            (f"M_{_seg}_V_mito_um2", f"Mitochondrial Volume ({_seg})", "µm² / fiber", "#059669", 1.0),
        ]
        _panel_charts = []
        for _k, _title, _unit, _col, _mult in _panels_spec:
            if _k not in _trace:
                continue
            _pdf = pd.DataFrame({"week": _tw, "value": _trace[_k] * _mult})
            _ch = (
                alt.Chart(_pdf)
                .mark_area(
                    line={"color": _col, "strokeWidth": 1.8},
                    color=alt.Gradient(
                        gradient="linear",
                        stops=[
                            alt.GradientStop(color=_col, offset=0),
                            alt.GradientStop(color="white", offset=1),
                        ],
                        x1=1, x2=1, y1=0, y2=1,
                    ),
                    opacity=0.22,
                )
                .encode(
                    x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, _total_wk])),
                    y=alt.Y("value:Q", title=_unit, scale=alt.Scale(zero=False)),
                    tooltip=[
                        alt.Tooltip("week:Q", title="Week", format=".2f"),
                        alt.Tooltip("value:Q", title=_unit, format=".2f"),
                    ],
                )
                .properties(width=285, height=165, title=_title)
            )
            _panel_charts.append(_ch)
        if len(_panel_charts) == 6:
            _ode_grid = alt.vconcat(
                alt.hconcat(_panel_charts[0], _panel_charts[1], _panel_charts[2]),
                alt.hconcat(_panel_charts[3], _panel_charts[4], _panel_charts[5]),
            )
            _blocks.extend([
                mo.md(
                    f"### Under the Hood: Continuous Multi-Organ ODE State ({len(_tw)} solver samples)\n"
                    "Every session in your plan is integrated continuously through coupled skeletal muscle, "
                    "bloodstream, liver, heart, and bone ODEs (`models/main.ant`) — showing acute metabolic spikes, "
                    "fuel depletion/rebound, endocrine signaling, and structural remodeling in real time:"
                ),
                _ode_grid,
            ])

    mo.vstack(_blocks)
    return


@app.cell(hide_code=True)
def _(computed_plan, mo, pd):
    _bench_df = pd.DataFrame(computed_plan.benchmarks).round({
        "VO2max Δ (%)": 1, "Mito Density Δ (%)": 1, "Sust. Power Δ (%)": 1,
    })
    _priors_df = pd.DataFrame(computed_plan.priors.table_rows)

    mo.vstack([
        mo.md("## 6. Head-to-Head Strategy Comparison (Same Time Budget)"),
        mo.ui.table(_bench_df, selection=None),
        mo.accordion({
            "Transparency: Active Athlete Priors & Literature Strata (click to inspect)": mo.vstack([
                mo.md(f"Effective fitness quantile: **`{computed_plan.priors.quantile_label}`**."),
                mo.ui.table(_priors_df, selection=None),
            ])
        }),
    ])
    return


if __name__ == "__main__":
    app.run()
