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

    from wob_physio import (
        TrainingPhase,
        TrainingProgram,
        condition_fick_prior,
        format_fitness_quantile,
        resolve_prior,
        sample_adaptation_parameter_overrides,
    )
    from wob_physio.training import simulate_programs_batch

    return (
        TrainingPhase,
        TrainingProgram,
        alt,
        condition_fick_prior,
        format_fitness_quantile,
        mo,
        np,
        pd,
        resolve_prior,
        sample_adaptation_parameter_overrides,
        simulate_programs_batch,
    )


@app.cell(hide_code=True)
def _(mo):
    import os as _os

    _sb = _os.getenv("WOB_SANDBOX_URL", "").strip()
    _banner = (
        mo.callout(
            mo.md(
                f"🔬 **Shared App Mode:** Want to inspect/edit the ODEs or plug in your own AI API key? "
                f"[**Open Priors Lab in a Live Marimo Sandbox →**]({_sb}?notebook=notebooks/adaptation_priors.py)"
            ),
            kind="info",
        )
        if _sb
        else mo.md("")
    )
    mo.vstack([
        _banner,
        mo.md("""
    # 8-Week Training Adaptation & Uncertainty Narrowing
    Start with an **unmeasured individual** (`null` across traits) and progressively replace `null`s with known values (`Sex`, `Age`, `Cohort`, or direct measurements of `VO2max`, `HR_rest`, `Type I %`).
    Watch the stratified population priors narrow and the **68% & 95% Monte Carlo confidence bands** shrink across an 8-week training block.
    """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    ui_program = mo.ui.dropdown(
        options=[
            "8-wk Concurrent Rowing (4x/wk 40m @ 75% + 2x/wk RT)",
            "8-wk Endurance Cycling (5x/wk 45m @ 78%)",
            "8-wk Heavy Resistance (3x/wk Legs & Back @ 85% 1RM)",
        ],
        value="8-wk Concurrent Rowing (4x/wk 40m @ 75% + 2x/wk RT)",
        label="8-Week Program",
    )

    ui_sex = mo.ui.dropdown(
        options={"Unknown (all)": None, "Male (M)": "M", "Female (F)": "F"},
        value="Unknown (all)",
        label="Sex",
    )
    ui_cohort = mo.ui.dropdown(
        options={
            "Unknown (all)": None,
            "p16 (z = -1.0)": -1.0,
            "p50 (z =  0.0)": 0.0,
            "p84 (z = +1.0)": 1.0,
            "p98 (z = +2.0)": 2.0,
            "p99.9 (z = +3.0)": 3.0,
        },
        value="Unknown (all)",
        label="Fitness Quantile",
    )

    ui_know_age = mo.ui.checkbox(value=False, label="Know Age?")
    ui_age = mo.ui.slider(18, 65, value=32, step=1, label="Age (yr)", debounce=True)

    ui_know_vo2 = mo.ui.checkbox(value=False, label="Measure VO2max?")
    ui_vo2 = mo.ui.slider(26.0, 82.0, value=48.0, step=0.5, label="VO2max (mL/kg/min)", debounce=True)

    ui_know_hr = mo.ui.checkbox(value=False, label="Measure Resting HR?")
    ui_hr = mo.ui.slider(42.0, 85, value=58.0, step=1.0, label="Resting HR (bpm)", debounce=True)

    ui_know_alpha = mo.ui.checkbox(value=False, label="Measure Type I % (biopsy)?")
    ui_alpha = mo.ui.slider(0.25, 0.80, value=0.52, step=0.01, label="VL Type I Fraction", debounce=True)

    controls = mo.vstack([
        mo.hstack([ui_program, ui_sex, ui_cohort], justify="start", gap=1.5),
        mo.hstack([
            mo.vstack([ui_know_age, ui_age]),
            mo.vstack([ui_know_vo2, ui_vo2]),
            mo.vstack([ui_know_hr, ui_hr]),
            mo.vstack([ui_know_alpha, ui_alpha]),
        ], justify="start", gap=1.5),
    ])
    controls
    return (
        ui_age,
        ui_alpha,
        ui_cohort,
        ui_hr,
        ui_know_age,
        ui_know_alpha,
        ui_know_hr,
        ui_know_vo2,
        ui_program,
        ui_sex,
        ui_vo2,
    )


@app.cell(hide_code=True)
def _(
    fitness_z_to_adaptation_baseline,
    format_fitness_quantile,
    mo,
    pd,
    resolve_prior,
    ui_age,
    ui_alpha,
    ui_cohort,
    ui_hr,
    ui_know_age,
    ui_know_alpha,
    ui_know_hr,
    ui_know_vo2,
    ui_sex,
    ui_vo2,
):
    sex_val = ui_sex.value
    cohort_val = ui_cohort.value
    age_val = float(ui_age.value) if ui_know_age.value else None

    measured_inputs = {
        "VO2max_rel": float(ui_vo2.value) if ui_know_vo2.value else None,
        "HR_rest": float(ui_hr.value) if ui_know_hr.value else None,
        "alpha_slow_vl": float(ui_alpha.value) if ui_know_alpha.value else None,
    }

    _specs = [
        ("VO2max_rel", "mL/kg/min", ui_know_vo2.value, float(ui_vo2.value)),
        ("HR_rest", "bpm", ui_know_hr.value, float(ui_hr.value)),
        ("alpha_slow_vl", "fraction", ui_know_alpha.value, float(ui_alpha.value)),
        ("csa_mhc1_um2", "µm²", False, None),
        ("mitovd_pct", "%", False, None),
    ]

    _rows = []
    for _p, _unit, _measured, _mval in _specs:
        _fmt = ".3f" if _unit == "fraction" else (".0f" if _unit == "µm²" else ".1f")
        if _measured and _mval is not None:
            _rows.append({
                "Parameter": _p,
                "Unit": _unit,
                "Source": "Measured (SD = 0)",
                "Group": "Individual",
                "Mean": round(_mval, 3 if _unit == "fraction" else 1),
                "Individual SD": 0.0,
                "95% Group Interval": f"[{_mval:{_fmt}}, {_mval:{_fmt}}]",
            })
        else:
            _pr = resolve_prior(
                _p,
                sex=sex_val,
                age_yr=age_val,
                fitness_z=cohort_val,
            )
            if _pr is not None:
                _mult = 1.0
                _grp_lbl = _pr.stratum_label
                if _p == "csa_mhc1_um2" and cohort_val is not None:
                    _mult = float(fitness_z_to_adaptation_baseline(cohort_val)["A_CSA"])
                    _grp_lbl = f"{_pr.stratum_label} × {format_fitness_quantile(cohort_val)}"
                elif _p == "mitovd_pct" and cohort_val is not None and "z=" not in _pr.stratum_label:
                    _cb = fitness_z_to_adaptation_baseline(cohort_val)
                    _mult = float(_cb["V_mito"]) / max(1e-9, float(_cb["A_CSA"]))
                    _grp_lbl = format_fitness_quantile(cohort_val)
                _m = _pr.mean * _mult
                _s = _pr.sd_individual * _mult
                _lo = _pr.ci95_lo * _mult
                _hi = _pr.ci95_hi * _mult
                _rows.append({
                    "Parameter": _p,
                    "Unit": _unit,
                    "Source": "Model Group Prior",
                    "Group": _grp_lbl,
                    "Mean": round(_m, 3 if _unit == "fraction" else 1),
                    "Individual SD": round(_s, 3 if _unit == "fraction" else 1),
                    "95% Group Interval": f"[{_lo:{_fmt}}, {_hi:{_fmt}}]",
                })

    priors_df = pd.DataFrame(_rows)
    ui_run_priors = mo.ui.run_button(
        label="🚀 Run 8-Week Prior Narrowing Simulation",
        kind="success",
    )
    mo.vstack([
        mo.md("### 1. Active Parameter Priors (Measured vs. Narrowed Model Group Interval)"),
        mo.ui.table(priors_df, selection=None),
        mo.hstack([
            ui_run_priors,
            mo.md("_Condition the full multi-organ Fick prior space and simulate 8 weeks on `models/main.ant`._"),
        ], justify="start", align="center", gap=1.2),
    ])
    return age_val, cohort_val, measured_inputs, sex_val, ui_run_priors


@app.cell(hide_code=True)
def _(
    TrainingPhase,
    TrainingProgram,
    condition_fick_prior,
    np,
    pd,
    sample_adaptation_parameter_overrides,
    simulate_programs_batch,
    ui_program,
):
    _prog_name = ui_program.value
    if "Concurrent" in _prog_name:
        selected_program = TrainingProgram(
            name=_prog_name,
            phases=[
                TrainingPhase(
                    name="8-wk Concurrent Rowing",
                    weeks=8.0,
                    modality="rowing",
                    aerobic_sessions_per_week=4.0,
                    aerobic_duration_min=40.0,
                    aerobic_intensity=0.75,
                    progressive_overload=True,
                    resistance_load={"legs": 0.85, "lower_back": 0.80, "upper_back": 0.80, "arms": 0.75},
                    resistance_sets_norm={"legs": 0.80, "lower_back": 0.65, "upper_back": 0.65, "arms": 0.65},
                )
            ],
        )
    elif "Cycling" in _prog_name:
        selected_program = TrainingProgram(
            name=_prog_name,
            phases=[
                TrainingPhase(
                    name="8-wk Endurance Cycling",
                    weeks=8.0,
                    modality="cycling",
                    aerobic_sessions_per_week=5.0,
                    aerobic_duration_min=45.0,
                    aerobic_intensity=0.78,
                    progressive_overload=True,
                )
            ],
        )
    else:
        selected_program = TrainingProgram(
            name=_prog_name,
            phases=[
                TrainingPhase(
                    name="8-wk Heavy Resistance",
                    weeks=8.0,
                    modality="rest",
                    aerobic_sessions_per_week=0.0,
                    aerobic_duration_min=0.0,
                    aerobic_intensity=0.0,
                    resistance_load={"legs": 0.85, "lower_back": 0.82, "upper_back": 0.82, "arms": 0.80},
                    resistance_sets_norm={"legs": 1.10, "lower_back": 1.00, "upper_back": 1.00, "arms": 1.00},
                )
            ],
        )

    def summarize_ensemble(trajs_dict):
        _weeks_grid = np.arange(0, 9, dtype=float)
        _rows = []
        for _c, _mat in trajs_dict.items():
            for _w_idx, _wk in enumerate(_weeks_grid):
                _vals = _mat[:, _w_idx]
                _lo95 = float(np.percentile(_vals, 2.5))
                _hi95 = float(np.percentile(_vals, 97.5))
                _lo68 = float(np.percentile(_vals, 16.0))
                _hi68 = float(np.percentile(_vals, 84.0))
                _rows.append({
                    "metric": _c,
                    "week": float(_wk),
                    "mean": float(np.mean(_vals)),
                    "lo68": _lo68,
                    "hi68": _hi68,
                    "lo95": _lo95,
                    "hi95": _hi95,
                    "width95": _hi95 - _lo95,
                })
        return pd.DataFrame(_rows)

    def run_mc_adaptation(
        prog,
        sex_filter=None,
        age_filter=None,
        cohort_filter=None,
        measured_dict=None,
        n_samples=24,
        seed=42,
    ):
        measured_dict = measured_dict or {}
        _cond = condition_fick_prior(
            n_out=n_samples,
            sex=sex_filter,
            age_yr=age_filter,
            fitness_z=cohort_filter,
            vo2max_rel=measured_dict.get("VO2max_rel"),
            hr_rest_bpm=measured_dict.get("HR_rest"),
            alpha_slow_vl=measured_dict.get("alpha_slow_vl"),
            seed=seed,
        )
        _rng = np.random.default_rng(seed + 17)
        _draws = []
        for _base in _cond["posterior_draws"]:
            _d = dict(_base)
            _d.update(sample_adaptation_parameter_overrides(_rng, None, sample_alpha_slow=False))
            _draws.append(_d)

        _tracked = ("VO2_max_rel", "M_legs_Fiber_CSA_um2", "M_legs_Vv_mito_pct", "HR_rest")
        _sims = simulate_programs_batch(
            [prog] * len(_draws),
            initial_states=_draws,
            steps_per_day=1,
            tracked_keys=_tracked,
            include_snapshots=False,
        )
        _weeks_grid = np.arange(0, 9, dtype=float)
        _trajs = {
            "VO2max_rel": [],
            "Leg_CSA_um2": [],
            "Leg_MitoVD_pct": [],
            "HR_rest": [],
        }
        for _sim in _sims:
            if _sim is None:
                continue
            _tw = _sim["time_weeks"]
            _tr = _sim["trajectory"]
            _trajs["VO2max_rel"].append(np.interp(_weeks_grid, _tw, _tr["VO2_max_rel"]))
            _trajs["Leg_CSA_um2"].append(np.interp(_weeks_grid, _tw, _tr["M_legs_Fiber_CSA_um2"]))
            _trajs["Leg_MitoVD_pct"].append(np.interp(_weeks_grid, _tw, _tr["M_legs_Vv_mito_pct"]))
            _trajs["HR_rest"].append(np.interp(_weeks_grid, _tw, _tr["HR_rest"]))

        return summarize_ensemble({k: np.asarray(v, dtype=float) for k, v in _trajs.items()}), float(_cond["ess"])

    return run_mc_adaptation, selected_program


@app.cell(hide_code=True)
def _(
    age_val,
    cohort_val,
    measured_inputs,
    mo,
    run_mc_adaptation,
    selected_program,
    sex_val,
    ui_run_priors,
):
    mo.stop(
        not ui_run_priors.value,
        mo.callout(
            mo.md(
                "Adjust the known athlete traits and training program above, then click "
                "**🚀 Run 8-Week Prior Narrowing Simulation** to compare the unconditioned population "
                "(gray) against your conditioned Fick posterior (color)."
            ),
            kind="info",
        ),
    )
    with mo.status.spinner(title="Simulating unconditioned population vs. conditioned Fick posterior on main.ant…"):
        null_summary_df, _ = run_mc_adaptation(selected_program, n_samples=24, seed=42)
        sim_summary_df, cond_ess = run_mc_adaptation(
            selected_program,
            sex_filter=sex_val,
            age_filter=age_val,
            cohort_filter=cohort_val,
            measured_dict=measured_inputs,
            n_samples=24,
            seed=101,
        )
    return cond_ess, null_summary_df, sim_summary_df


@app.cell(hide_code=True)
def _(alt, mo, null_summary_df, sim_summary_df):
    _panels = [
        ("VO2max_rel", "VO2max (mL/kg/min)", "#2563eb", ".1f"),
        ("Leg_CSA_um2", "Leg Mean Fiber CSA (µm²)", "#dc2626", ".0f"),
        ("Leg_MitoVD_pct", "Leg Mitochondrial Density (% vol)", "#059669", ".2f"),
        ("HR_rest", "Resting Heart Rate (bpm)", "#7c3aed", ".1f"),
    ]

    _charts = []
    _wk8_badges = []
    for _metric, _title, _color, _fmt in _panels:
        _bg = null_summary_df[null_summary_df["metric"] == _metric]
        _fg = sim_summary_df[sim_summary_df["metric"] == _metric]

        _wk8_fg = _fg[_fg["week"] == 8.0].iloc[0]
        _wk8_badges.append(
            f"**{_title.split(' (')[0]}** @ Wk 8: `{_wk8_fg['mean']:{_fmt}}` "
            f"(95% CI `[{_wk8_fg['lo95']:{_fmt}}, {_wk8_fg['hi95']:{_fmt}}]`)"
        )

        _y_min = min(float(_bg["lo95"].min()), float(_fg["lo95"].min()))
        _y_max = max(float(_bg["hi95"].max()), float(_fg["hi95"].max()))
        _pad = 0.04 * max(1e-6, _y_max - _y_min)
        _y_scale = alt.Scale(domain=[_y_min - _pad, _y_max + _pad])

        _bg_base = alt.Chart(_bg).encode(x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])))
        _bg_band = _bg_base.mark_area(opacity=0.20, color="#94a3b8").encode(
            y=alt.Y("lo95:Q", title=_title, scale=_y_scale),
            y2="hi95:Q",
        )
        _bg_line = _bg_base.mark_line(strokeDash=[4, 4], strokeWidth=1.5, color="#64748b").encode(
            y="mean:Q",
        )

        _fg_base = alt.Chart(_fg).encode(x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])))
        _fg_band95 = _fg_base.mark_area(opacity=0.20, color=_color).encode(
            y=alt.Y("lo95:Q", title=_title, scale=_y_scale),
            y2="hi95:Q",
        )
        _fg_band68 = _fg_base.mark_area(opacity=0.32, color=_color).encode(
            y=alt.Y("lo68:Q", title=_title, scale=_y_scale),
            y2="hi68:Q",
        )
        _fg_line = _fg_base.mark_line(strokeWidth=2.5, color=_color).encode(
            y="mean:Q",
            tooltip=[
                alt.Tooltip("week:Q", title="Week"),
                alt.Tooltip("mean:Q", title="Mean", format=_fmt),
                alt.Tooltip("lo68:Q", title="68% Lo", format=_fmt),
                alt.Tooltip("hi68:Q", title="68% Hi", format=_fmt),
                alt.Tooltip("lo95:Q", title="95% Lo", format=_fmt),
                alt.Tooltip("hi95:Q", title="95% Hi", format=_fmt),
            ],
        )

        _charts.append(
            (_bg_band + _bg_line + _fg_band95 + _fg_band68 + _fg_line).properties(width=420, height=230, title=_title)
        )

    _grid = alt.vconcat(
        alt.hconcat(_charts[0], _charts[1]),
        alt.hconcat(_charts[2], _charts[3]),
    )
    mo.vstack([
        mo.md("### 2. 8-Week Adaptation Trajectory — 68% & 95% CI (Gray: 0 Info / All `null` · Color: With Your Info)"),
        mo.md("\n".join(f"- {_b}" for _b in _wk8_badges)),
        _grid,
    ])
    return


if __name__ == "__main__":
    app.run()
