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
        SEGMENTS,
        TrainingPhase,
        TrainingProgram,
        format_fitness_quantile,
        load_adaptation_model,
        resolve_initial_state,
        resolve_prior,
        sample_adaptation_parameter_overrides,
    )
    from wob_physio.training import fitness_z_to_adaptation_baseline

    r_adapt_shared = load_adaptation_model()

    return (
        SEGMENTS,
        TrainingPhase,
        TrainingProgram,
        alt,
        fitness_z_to_adaptation_baseline,
        format_fitness_quantile,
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
    mo.vstack([
        mo.md("### 1. Active Parameter Priors (Measured vs. Narrowed Model Group Interval)"),
        mo.ui.table(priors_df, selection=None),
    ])
    return age_val, cohort_val, measured_inputs, sex_val


@app.cell(hide_code=True)
def _(
    SEGMENTS,
    TrainingPhase,
    TrainingProgram,
    fitness_z_to_adaptation_baseline,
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

    _REF_VO2_REL = 43.2
    _REF_CSA_UM2 = 4450.0
    _REF_MITOVD_PCT = 4.33
    _ALL_SEXES = ["M", "F"]
    _ALL_ZS = [-1.0, 0.0, 1.0, 2.0, 3.0]
    _ALL_CELLS = [(_s, _z) for _s in _ALL_SEXES for _z in _ALL_ZS]
    _CELL_INDEX = {_cell: _idx for _idx, _cell in enumerate(_ALL_CELLS)}
    _REPS_PER_CELL = 36  # 10 cells × 36 = 360 canonical individuals

    def _age_csa_mult(age_yr):
        return float(np.clip(1.0 - 0.003 * max(0.0, float(age_yr) - 30.0), 0.78, 1.0))

    def simulate_cell_replicates(prog, cells, age_yr=None, measured_dict=None, seed=42, reps_per_cell=_REPS_PER_CELL):
        measured_dict = measured_dict or {}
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

        _cell_specs = {}
        for _sx, _zv in cells:
            _cell_specs[(_sx, _zv)] = {
                "vo2": resolve_prior(
                    "VO2max_rel",
                    sex=_sx,
                    age_yr=age_yr,
                    age_range=None if age_yr is not None else (18.0, 65.0),
                    fitness_z=_zv,
                ),
                "hr": resolve_prior("HR_rest", sex=_sx, fitness_z=_zv),
                "alpha": resolve_prior("alpha_slow_vl", sex=_sx, fitness_z=_zv),
                "csa1": resolve_prior("csa_mhc1_um2", sex=_sx),
                "csa2": resolve_prior("csa_mhc2_um2", sex=_sx),
                "base_init": resolve_initial_state(fitness_z=_zv),
                "preset": fitness_z_to_adaptation_baseline(_zv),
            }

        _n_tot = len(cells) * reps_per_cell
        _weeks_grid = np.arange(0, 9, dtype=float)
        _raw_cols = ["VO2_max_scale", "M_legs_A_CSA_total", "legs_Vv_mito", "HR_rest"]
        _r.timeCourseSelections = ["time", *_raw_cols]
        _trajs = {
            "VO2max_rel": np.zeros((_n_tot, len(_weeks_grid))),
            "Leg_CSA_um2": np.zeros((_n_tot, len(_weeks_grid))),
            "Leg_MitoVD_pct": np.zeros((_n_tot, len(_weeks_grid))),
            "HR_rest": np.zeros((_n_tot, len(_weeks_grid))),
        }
        _cell_tags = []

        _ph = prog.phases[0]
        _shares = _ph.modality_shares()
        _eval_shares = _shares if sum(_shares.values()) > 0.01 else {"legs": 0.48, "lower_back": 0.22, "upper_back": 0.18, "arms": 0.12}
        _a_dur = float(_ph.aerobic_duration_min or 0.0)
        _a_spd = float(_ph.aerobic_sessions_per_week or 0.0) / 7.0
        _a_int = float(_ph.aerobic_intensity)
        _static_stim = {}
        for _seg in SEGMENTS:
            _static_stim[f"eval_w_{_seg}"] = float(_eval_shares.get(_seg, 0.0))
            _static_stim[f"resist_load_{_seg}"] = float(_ph.resistance_load.get(_seg, 0.0))
            _static_stim[f"resist_sets_{_seg}"] = float(_ph.resistance_sets_norm.get(_seg, 0.0))
        _static_stim["session_min"] = _a_dur if _a_int > 0.0 else 0.0
        _static_stim["sessions_per_day"] = _a_spd if _a_int > 0.0 else 0.0

        _sigma_mito = float(np.sqrt(np.log(1.0 + 0.14 ** 2)))
        _mu_mito = -0.5 * _sigma_mito * _sigma_mito

        _row_i = 0
        for _cell in cells:
            _cidx = _CELL_INDEX[_cell]
            _sx, _zv = _cell
            _cs = _cell_specs[_cell]
            _preset = _cs["preset"]
            _mito_basal_z = float(np.clip(1.0 + 0.11 * _zv, 0.85, 1.40))
            for _rep in range(reps_per_cell):
                _rng = np.random.default_rng([seed, _cidx, _rep])
                _r.resetToOrigin()

                _rep_age = float(age_yr) if age_yr is not None else float(_rng.uniform(18.0, 65.0))
                if measured_dict.get("VO2max_rel") is not None:
                    _vo2_draw = float(measured_dict["VO2max_rel"])
                else:
                    _vo2_draw = float(np.clip(_rng.normal(_cs["vo2"].mean, _cs["vo2"].sd_individual), 20.0, 88.0))

                if measured_dict.get("HR_rest") is not None:
                    _hr_draw = float(measured_dict["HR_rest"])
                else:
                    _hr_draw = float(np.clip(_rng.normal(_cs["hr"].mean, _cs["hr"].sd_individual), 38.0, 100.0))

                if measured_dict.get("alpha_slow_vl") is not None:
                    _alpha_draw = float(measured_dict["alpha_slow_vl"])
                else:
                    _alpha_draw = float(np.clip(_rng.normal(_cs["alpha"].mean, _cs["alpha"].sd_individual), 0.20, 0.85))

                _z_csa = float(_rng.normal(0.0, 1.0))
                _csa1_d = max(1800.0, _cs["csa1"].mean + 0.80 * _z_csa * _cs["csa1"].sd_individual)
                _csa2_d = max(1600.0, _cs["csa2"].mean + 0.80 * _z_csa * _cs["csa2"].sd_individual)
                _csa_um2_0 = (
                    (_alpha_draw * _csa1_d + (1.0 - _alpha_draw) * _csa2_d)
                    * float(_preset["A_CSA"])
                    * _age_csa_mult(_rep_age)
                )
                _csa_scale = float(np.clip(_csa_um2_0 / _REF_CSA_UM2, 0.50, 1.85))

                _vv_ind = float(np.clip(_rng.lognormal(_mu_mito, _sigma_mito), 0.65, 1.60))
                _vv_cohort_mult = float(_preset["V_mito"]) / max(1e-9, float(_preset["A_CSA"]))
                _vv_scale = _vv_ind * _vv_cohort_mult
                _v_mito_basal = _vv_ind * _mito_basal_z * _csa_scale
                _v_mito_abs = _vv_scale * _csa_scale

                _vo2_scale = float(np.clip(_vo2_draw / _REF_VO2_REL, 0.50, 2.15))
                if _zv <= 0.25:
                    _vo2_basal = _vo2_scale
                else:
                    _r0 = min(1.30, 1.0 + 0.48 * max(0.0, _vo2_scale - 1.0))
                    _vo2_basal = _vo2_scale / _r0

                _k_ovr = sample_adaptation_parameter_overrides(_rng, _base_defaults, sample_alpha_slow=False)
                _seg_ovr = dict(_cs["base_init"])
                _csa_ratio = _csa_scale / max(1e-9, float(_preset["A_CSA"]))
                for _seg in SEGMENTS:
                    _seg_c = float(_seg_ovr[f"M_{_seg}_Slow_A_CSA"]) * _csa_ratio
                    _seg_ovr[f"M_{_seg}_Slow_A_CSA"] = _seg_c
                    _seg_ovr[f"M_{_seg}_Fast_A_CSA"] = _seg_c
                    _seg_ovr[f"M_{_seg}_Slow_A_CSA_basal"] = _seg_c
                    _seg_ovr[f"M_{_seg}_Fast_A_CSA_basal"] = _seg_c
                    if _seg == "legs":
                        _seg_ovr["M_legs_Slow_V_mito"] = _v_mito_abs
                        _seg_ovr["M_legs_Fast_V_mito"] = _v_mito_abs
                        _seg_ovr["M_legs_Slow_V_mito_basal"] = _v_mito_basal
                        _seg_ovr["M_legs_Fast_V_mito_basal"] = _v_mito_basal
                        _seg_ovr["M_legs_Cap_ratio"] = max(0.75, 1.0 + 0.65 * (_vv_scale - 1.0))

                _all_ovr = {
                    **_seg_ovr,
                    **_k_ovr,
                    **_static_stim,
                    "VO2_max_scale": _vo2_scale,
                    "VO2_max_basal": _vo2_basal,
                    "HR_rest": _hr_draw,
                    "HR_rest_basal": _hr_draw,
                    "M_legs_alpha_slow": _alpha_draw,
                }
                _r.setValues(list(_all_ovr.keys()), [float(v) for v in _all_ovr.values()])
                if _a_int > 0.0 and sum(_shares.values()) > 0.01:
                    _p_tot = _a_int * float(_r["P_struct_modality_W"] if _ph.progressive_overload else _r["P_ref_modality_W"])
                    for _seg in SEGMENTS:
                        _r[f"P_{_seg}"] = float(_shares.get(_seg, 0.0)) * _p_tot
                else:
                    for _seg in SEGMENTS:
                        _r[f"P_{_seg}"] = 0.0

                _sim = _r.simulate(0.0, 56.0, len(_weeks_grid))
                _trajs["VO2max_rel"][_row_i, :] = _sim[:, 1] * _REF_VO2_REL
                _trajs["Leg_CSA_um2"][_row_i, :] = _sim[:, 2] * _REF_CSA_UM2
                _trajs["Leg_MitoVD_pct"][_row_i, :] = _sim[:, 3] * _REF_MITOVD_PCT
                _trajs["HR_rest"][_row_i, :] = _sim[:, 4]
                _cell_tags.append(_cell)
                _row_i += 1

        return _trajs, _cell_tags

    def summarize_ensemble(trajs_dict, mask=None):
        _weeks_grid = np.arange(0, 9, dtype=float)
        _rows = []
        for _c, _mat in trajs_dict.items():
            _sub = _mat[mask] if mask is not None else _mat
            for _w_idx, _wk in enumerate(_weeks_grid):
                _vals = _sub[:, _w_idx]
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

    full_pop_trajs, full_pop_tags = simulate_cell_replicates(selected_program, _ALL_CELLS, seed=42)
    null_summary_df = summarize_ensemble(full_pop_trajs)

    def run_mc_adaptation(
        prog,
        sex_filter=None,
        age_filter=None,
        cohort_filter=None,
        measured_dict=None,
        seed=42,
    ):
        measured_dict = measured_dict or {}
        _sexes = {sex_filter} if sex_filter is not None else set(_ALL_SEXES)
        _zs = {cohort_filter} if cohort_filter is not None else set(_ALL_ZS)
        _has_meas = any(v is not None for v in measured_dict.values())

        if not _has_meas and age_filter is None and prog is selected_program:
            # Exact subpopulation conditioning from pre-simulated 360-individual ensemble (~0.5 ms!)
            _mask = np.array([(_s in _sexes and _z in _zs) for (_s, _z) in full_pop_tags], dtype=bool)
            return summarize_ensemble(full_pop_trajs, mask=_mask)

        _matched_cells = [c for c in _ALL_CELLS if c[0] in _sexes and c[1] in _zs]
        _reps = max(_REPS_PER_CELL, 60 // max(1, len(_matched_cells)))
        _tr, _ = simulate_cell_replicates(
            prog,
            _matched_cells,
            age_yr=age_filter,
            measured_dict=measured_dict,
            seed=seed,
            reps_per_cell=_reps,
        )
        return summarize_ensemble(_tr)

    return null_summary_df, run_mc_adaptation, selected_program


@app.cell(hide_code=True)
def _(
    age_val,
    cohort_val,
    measured_inputs,
    run_mc_adaptation,
    selected_program,
    sex_val,
):
    sim_summary_df = run_mc_adaptation(
        selected_program,
        sex_filter=sex_val,
        age_filter=age_val,
        cohort_filter=cohort_val,
        measured_dict=measured_inputs,
        seed=42,
    )
    return (sim_summary_df,)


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
