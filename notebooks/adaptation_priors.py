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

    from utils.model import SEGMENTS, load_adaptation_model, load_global_model
    from utils.priors import resolve_prior
    from utils.training import (
        ADAPTATION_PARAM_UNCERTAINTY_CV,
        TrainingPhase,
        TrainingProgram,
        resolve_initial_state,
        sample_adaptation_parameter_overrides,
    )

    r_adapt_shared = load_adaptation_model()

    return (
        SEGMENTS,
        TrainingPhase,
        TrainingProgram,
        alt,
        mo,
        np,
        pd,
        r_adapt_shared,
        resolve_initial_state,
        resolve_prior,
        sample_adaptation_parameter_overrides,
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
    Watch `models/priors.yaml` (`utils/priors.py`) narrow the stratified group intervals and watch the **68% & 95% Monte Carlo confidence bands** shrink across an 8-week training block.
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
            "sedentary": "sedentary",
            "untrained": "untrained",
            "recreationally_active": "recreationally_active",
            "trained": "trained",
        },
        value="Unknown (all)",
        label="Fitness Cohort",
    )

    ui_know_age = mo.ui.checkbox(value=False, label="Know Age?")
    ui_age = mo.ui.slider(18, 65, value=32, step=1, label="Age (yr)", debounce=True)

    ui_know_vo2 = mo.ui.checkbox(value=False, label="Measure VO2max?")
    ui_vo2 = mo.ui.slider(28.0, 65.0, value=48.0, step=0.5, label="VO2max (mL/kg/min)", debounce=True)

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

    _specs = [
        ("VO2max_rel", "mL/kg/min", ui_know_vo2.value, float(ui_vo2.value)),
        ("HR_rest", "bpm", ui_know_hr.value, float(ui_hr.value)),
        ("HR_max", "bpm", False, None),
        ("alpha_slow_vl", "fraction", ui_know_alpha.value, float(ui_alpha.value)),
    ]

    resolved_priors = {}
    _rows = []
    for _p, _unit, _measured, _mval in _specs:
        _fmt = ".3f" if _unit == "fraction" else ".1f"
        if _measured and _mval is not None:
            resolved_priors[_p] = {"mean": _mval, "sd": 0.0, "interval_95": [_mval, _mval], "source": "Measured"}
            _rows.append({
                "Parameter": _p,
                "Source": "Measured (SD = 0)",
                "Group": "Individual",
                "Mean": round(_mval, 3),
                "Individual SD": 0.0,
                "95% Group Interval": f"[{_mval:{_fmt}}, {_mval:{_fmt}}]",
            })
        else:
            _pr = resolve_prior(
                _p,
                sex=sex_val,
                age_yr=age_val,
                fitness_cohort=cohort_val,
            )
            if _pr is not None:
                resolved_priors[_p] = {
                    "mean": _pr.mean,
                    "sd": _pr.sd_individual,
                    "interval_95": [_pr.ci95_lo, _pr.ci95_hi],
                    "source": "Prior",
                }
                _rows.append({
                    "Parameter": _p,
                    "Source": "Model Group Prior",
                    "Group": _pr.stratum_label,
                    "Mean": round(_pr.mean, 3),
                    "Individual SD": round(_pr.sd_individual, 3),
                    "95% Group Interval": f"[{_pr.ci95_lo:{_fmt}}, {_pr.ci95_hi:{_fmt}}]",
                })

    priors_df = pd.DataFrame(_rows)
    mo.vstack([
        mo.md("### 1. Active Parameter Priors (Measured vs. Narrowed Model Group Interval)"),
        mo.ui.table(priors_df, selection=None),
    ])
    return cohort_val, resolved_priors


@app.cell(hide_code=True)
def _(
    SEGMENTS,
    TrainingPhase,
    TrainingProgram,
    np,
    pd,
    r_adapt_shared,
    resolve_initial_state,
    resolve_prior,
    sample_adaptation_parameter_overrides,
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

    def run_mc_adaptation(prog, cohort_name, priors_dict, seed=42, n_mc=50):
        _r = r_adapt_shared
        _r.resetToOrigin()
        _param_keys = ["k_vo2_syn", "k_vo2_decay", "f_muscle_FFM"]
        for _seg in SEGMENTS:
            _param_keys.extend([
                f"M_{_seg}_alpha_slow",
                f"M_{_seg}_Slow_k_mito_syn", f"M_{_seg}_Fast_k_mito_syn",
                f"M_{_seg}_Slow_k_mito_decay", f"M_{_seg}_Fast_k_mito_decay",
                f"M_{_seg}_Slow_k_csa_syn", f"M_{_seg}_Fast_k_csa_syn",
                f"M_{_seg}_Slow_k_csa_decay", f"M_{_seg}_Fast_k_csa_decay",
                f"M_{_seg}_k_cap_syn", f"M_{_seg}_k_cap_decay",
                f"M_{_seg}_k_neural_syn", f"M_{_seg}_k_neural_decay",
                f"M_{_seg}_k_aero_neural",
            ])
        _base_defaults = {k: float(_r[k]) for k in _param_keys}
        _base_init = resolve_initial_state(cohort=cohort_name or "untrained")

        _vo2_pr = priors_dict["VO2max_rel"]
        _hr_pr = priors_dict["HR_rest"]
        _alpha_pr = priors_dict["alpha_slow_vl"]

        _rng = np.random.default_rng(seed)
        _weeks_grid = np.arange(0, 9, dtype=float)
        _out_cols = ["VO2_max_scale", "M_legs_A_CSA_total", "legs_Vv_mito", "HR_rest"]
        _r.timeCourseSelections = ["time", *_out_cols]
        _trajs = {c: np.zeros((n_mc, len(_weeks_grid))) for c in _out_cols}
        _ph = prog.phases[0]
        _shares = _ph.modality_shares()
        _static_stim = {}
        for _seg in SEGMENTS:
            _static_stim[f"w_aero_{_seg}"] = float(_shares.get(_seg, 0.0))
            _static_stim[f"resist_load_{_seg}"] = float(_ph.resistance_load.get(_seg, 0.0))
            _static_stim[f"resist_sets_{_seg}"] = float(_ph.resistance_sets_norm.get(_seg, 0.0))
        _static_stim["aero_intensity"] = float(_ph.aerobic_intensity)
        _static_stim["aero_session_min"] = float(_ph.aerobic_duration_min or 0.0)
        _static_stim["aero_sessions_per_wk"] = float(_ph.aerobic_sessions_per_week or 0.0)
        _static_stim["aero_min_per_day"] = float(_ph.aerobic_duration_min or 0.0) * float(_ph.aerobic_sessions_per_week or 0.0) / 7.0
        _static_stim["aero_prog_overload"] = 1.0 if _ph.progressive_overload else 0.0

        for _i in range(n_mc):
            _r.resetToOrigin()
            _vo2_draw = float(np.clip(_rng.normal(_vo2_pr["mean"], _vo2_pr["sd"]), 22.0, 80.0)) if _vo2_pr["sd"] > 0 else _vo2_pr["mean"]
            _hr_draw = float(np.clip(_rng.normal(_hr_pr["mean"], _hr_pr["sd"]), 38.0, 100.0)) if _hr_pr["sd"] > 0 else _hr_pr["mean"]
            _alpha_draw = float(np.clip(_rng.normal(_alpha_pr["mean"], _alpha_pr["sd"]), 0.20, 0.85)) if _alpha_pr["sd"] > 0 else _alpha_pr["mean"]

            _vo2_scale = _vo2_draw / 43.2
            _k_ovr = sample_adaptation_parameter_overrides(_rng, _base_defaults, sample_alpha_slow=False)
            _all_ovr = {
                **_base_init,
                **_k_ovr,
                **_static_stim,
                "VO2_max_scale": _vo2_scale,
                "VO2_max_basal": _vo2_scale,
                "HR_rest": _hr_draw,
                "HR_rest_basal": _hr_draw,
                "M_legs_alpha_slow": _alpha_draw,
            }
            _r.setValues(list(_all_ovr.keys()), [float(v) for v in _all_ovr.values()])

            _sim = _r.simulate(0.0, 56.0, len(_weeks_grid))
            for _j, _c in enumerate(_out_cols, start=1):
                _trajs[_c][_i, :] = _sim[:, _j]

        _rows = []
        for _c in _out_cols:
            _mat = _trajs[_c]
            for _w_idx, _wk in enumerate(_weeks_grid):
                _vals = _mat[:, _w_idx]
                _lo95 = float(np.percentile(_vals, 2.5))
                _hi95 = float(np.percentile(_vals, 97.5))
                _rows.append({
                    "metric": _c,
                    "week": float(_wk),
                    "mean": float(np.mean(_vals)),
                    "lo95": _lo95,
                    "hi95": _hi95,
                    "width95": _hi95 - _lo95,
                })
        return pd.DataFrame(_rows)

    _null_priors = {}
    for _p in ("VO2max_rel", "HR_rest", "alpha_slow_vl"):
        _pr = resolve_prior(_p)
        _null_priors[_p] = {"mean": _pr.mean, "sd": _pr.sd_individual}

    null_summary_df = run_mc_adaptation(selected_program, None, _null_priors, seed=42)
    return null_summary_df, run_mc_adaptation, selected_program


@app.cell(hide_code=True)
def _(cohort_val, resolved_priors, run_mc_adaptation, selected_program):
    sim_summary_df = run_mc_adaptation(selected_program, cohort_val, resolved_priors, seed=42)
    return (sim_summary_df,)


@app.cell(hide_code=True)
def _(alt, mo, null_summary_df, sim_summary_df):
    _panels = [
        ("VO2_max_scale", "VO2max Scale (fold of ref)", "#2563eb"),
        ("M_legs_A_CSA_total", "Leg Fiber CSA (fold)", "#dc2626"),
        ("legs_Vv_mito", "Leg Mitochondrial Density (fold)", "#059669"),
        ("HR_rest", "Resting Heart Rate (bpm)", "#7c3aed"),
    ]

    _charts = []
    _wk8_badges = []
    for _metric, _title, _color in _panels:
        _bg = null_summary_df[null_summary_df["metric"] == _metric]
        _fg = sim_summary_df[sim_summary_df["metric"] == _metric]

        _wk8_bg = _bg[_bg["week"] == 8.0].iloc[0]
        _wk8_fg = _fg[_fg["week"] == 8.0].iloc[0]
        _pct_narrow = 100.0 * (1.0 - _wk8_fg["width95"] / max(1e-9, _wk8_bg["width95"]))
        _wk8_badges.append(
            f"**{_title.split(' (')[0]}** @ Wk 8: `{_wk8_fg['mean']:.2f}` "
            f"(95% CI width `{_wk8_bg['width95']:.2f}` → `{_wk8_fg['width95']:.2f}`, **-{_pct_narrow:.0f}%**)"
        )

        _y_min = min(float(_bg["lo95"].min()), float(_fg["lo95"].min()))
        _y_max = max(float(_bg["hi95"].max()), float(_fg["hi95"].max()))
        _y_scale = alt.Scale(domain=[_y_min, _y_max])

        _bg_base = alt.Chart(_bg).encode(x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])))
        _bg_band = _bg_base.mark_area(opacity=0.18, color="#94a3b8").encode(
            y=alt.Y("lo95:Q", title=_title, scale=_y_scale),
            y2="hi95:Q",
        )
        _bg_line = _bg_base.mark_line(strokeDash=[4, 4], strokeWidth=1.5, color="#64748b").encode(
            y="mean:Q",
        )

        _fg_base = alt.Chart(_fg).encode(x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])))
        _fg_band = _fg_base.mark_area(opacity=0.30, color=_color).encode(
            y=alt.Y("lo95:Q", title=_title, scale=_y_scale),
            y2="hi95:Q",
        )
        _fg_line = _fg_base.mark_line(strokeWidth=2.5, color=_color).encode(
            y="mean:Q",
            tooltip=["week:Q", "mean:Q", "lo95:Q", "hi95:Q", "width95:Q"],
        )

        _charts.append(
            (_bg_band + _bg_line + _fg_band + _fg_line).properties(width=420, height=230, title=_title)
        )

    _grid = alt.vconcat(
        alt.hconcat(_charts[0], _charts[1]),
        alt.hconcat(_charts[2], _charts[3]),
    )
    mo.vstack([
        mo.md("### 2. 8-Week Adaptation Trajectory — 95% CI (Gray: 0 Info / All `null` · Color: With Your Info)"),
        mo.md(" · ".join(_wk8_badges)),
        _grid,
    ])
    return


if __name__ == "__main__":
    app.run()
