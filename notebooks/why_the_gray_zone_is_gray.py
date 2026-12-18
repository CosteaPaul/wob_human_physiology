import marimo

__generated_with = "0.23.11"
app = marimo.App(width="medium")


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

    from wob_physio.model import load_adaptation_model
    from wob_physio.planner import (
        AthleteProfileInput,
        build_initial_state_from_priors,
        resolve_generic_athlete_priors,
    )
    from wob_physio.training import (
        TrainingPhase,
        TrainingProgram,
        simulate_training_program,
    )

    return (
        AthleteProfileInput,
        TrainingPhase,
        TrainingProgram,
        alt,
        build_initial_state_from_priors,
        load_adaptation_model,
        mo,
        np,
        pd,
        resolve_generic_athlete_priors,
        simulate_training_program,
    )


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
# Why Is the "Gray Zone" Gray?

Athletes hear *"stay out of Zone 3"* all the time, usually as dogma.
Here is what the physiological adaptation model (`wob_physio` / `adaptation.ant`) actually predicts over **8 weeks of rowing** — with **no knobs to tweak**, translated into **splits (`/500m`)** and **heart rates (`bpm`)**.

### Reference Athlete (Fixed Baseline)
| Metric | Baseline Value |
|---|---|
| Profile | Club / collegiate male rower (~88 kg), `HR_rest = 52 bpm`, `HR_max = 193 bpm` |
| Baseline VO₂max | `55.0 mL/kg/min` |
| Baseline 2k Erg | **6:48.0** (`1:42.0 /500m` · `330 W`) |
| Baseline Erg Zones | **Z2:** `2:04` (`184 W`, ~140 bpm) · **Z3:** `1:58` (`213 W`, ~157 bpm) · **Z5:** `1:43` (`320 W`, ~180 bpm) |
""")
    return


@app.cell(hide_code=True)
def _(
    AthleteProfileInput,
    TrainingPhase,
    TrainingProgram,
    build_initial_state_from_priors,
    load_adaptation_model,
    np,
    pd,
    resolve_generic_athlete_priors,
    simulate_training_program,
):
    # --- Shared baseline state & helper functions ---
    BASE_2K_W = 330.0  # 6:48.0 (1:42.0 /500m)
    HR_REST = 52.0
    HR_MAX = 193.0
    TRACKED = [
        "VO2_max_scale",
        "Modality_Vv_mito",
        "Maintained_Power_scale",
        "SV_scale",
        "HR_rest",
        "Glycogen",
        "Overtraining_load",
        "Systemic_Adaptation_Eff",
    ]

    def watts_to_split_sec(watts):
        return 500.0 * ((2.80 / np.maximum(1.0, watts)) ** (1.0 / 3.0))

    def fmt_split(sec_500):
        _m = int(sec_500 // 60)
        _s = sec_500 - 60 * _m
        return f"{_m}:{_s:04.1f}"

    def fmt_2k(sec_2k):
        _m = int(sec_2k // 60)
        _s = sec_2k - 60 * _m
        return f"{_m}:{_s:04.1f}"

    def intensity_to_hr(intensity, hr_rest=HR_REST, hr_max=HR_MAX):
        # Inverse of VO2/VO2max ≈ 0.08 + 0.92 * HRR
        _hrr = np.clip((intensity - 0.08) / 0.92, 0.0, 1.0)
        return hr_rest + _hrr * (hr_max - hr_rest)

    def make_weekly_program(name, pattern, weekly_hours=6.5, weeks=8, progressive=True):
        """Build a 6-day/wk rowing program (Sunday rest) for 8 weeks."""
        _sess_min = weekly_hours * 60.0 / 6.0
        _z5_min = 32.0  # e.g. 5x4 min + work/rest effective central load
        _easy_min_pol = max(25.0, (weekly_hours * 60.0 - 2.0 * _z5_min) / 4.0)

        _phases = []
        for _wk in range(weeks):
            for _dow in range(7):
                if _dow == 6:
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_rest",
                            weeks=1 / 7,
                            modality="rest",
                            aerobic_sessions_per_week=0.0,
                        )
                    )
                elif pattern == "Z2":
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_z2",
                            weeks=1 / 7,
                            modality="rowing",
                            aerobic_sessions_per_week=7.0,
                            aerobic_duration_min=_sess_min,
                            aerobic_intensity=0.64,
                            progressive_overload=progressive,
                        )
                    )
                elif pattern == "Z3":
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_z3",
                            weeks=1 / 7,
                            modality="rowing",
                            aerobic_sessions_per_week=7.0,
                            aerobic_duration_min=_sess_min,
                            aerobic_intensity=0.76,
                            progressive_overload=progressive,
                        )
                    )
                elif pattern == "Z2+Z5":
                    if _dow in (1, 4):
                        _phases.append(
                            TrainingPhase(
                                name=f"w{_wk}d{_dow}_z5",
                                weeks=1 / 7,
                                modality="rowing",
                                aerobic_sessions_per_week=7.0,
                                aerobic_duration_min=_z5_min,
                                aerobic_intensity=0.91,
                                progressive_overload=progressive,
                            )
                        )
                    else:
                        _phases.append(
                            TrainingPhase(
                                name=f"w{_wk}d{_dow}_z2",
                                weeks=1 / 7,
                                modality="rowing",
                                aerobic_sessions_per_week=7.0,
                                aerobic_duration_min=_easy_min_pol,
                                aerobic_intensity=0.64,
                                progressive_overload=progressive,
                            )
                        )
                elif pattern == "Z3+Z5":
                    if _dow in (1, 4):
                        _phases.append(
                            TrainingPhase(
                                name=f"w{_wk}d{_dow}_z5",
                                weeks=1 / 7,
                                modality="rowing",
                                aerobic_sessions_per_week=7.0,
                                aerobic_duration_min=_z5_min,
                                aerobic_intensity=0.91,
                                progressive_overload=progressive,
                            )
                        )
                    else:
                        _phases.append(
                            TrainingPhase(
                                name=f"w{_wk}d{_dow}_z3",
                                weeks=1 / 7,
                                modality="rowing",
                                aerobic_sessions_per_week=7.0,
                                aerobic_duration_min=_easy_min_pol,
                                aerobic_intensity=0.76,
                                progressive_overload=progressive,
                            )
                        )
        return TrainingProgram(name, _phases)

    def sim_to_weekly_df(sim, label):
        _t_wk = np.asarray(sim["time_days"], dtype=float) / 7.0
        _grid = np.linspace(0.0, 8.0, 33)  # every 0.25 week
        _vo2 = np.interp(_grid, _t_wk, np.asarray(sim["trajectory"]["VO2_max_scale"], dtype=float))
        _vv = np.interp(_grid, _t_wk, np.asarray(sim["trajectory"]["Modality_Vv_mito"], dtype=float))
        _mp = np.interp(_grid, _t_wk, np.asarray(sim["trajectory"]["Maintained_Power_scale"], dtype=float))
        _ot = np.interp(_grid, _t_wk, np.asarray(sim["trajectory"]["Overtraining_load"], dtype=float))
        _gly = np.interp(_grid, _t_wk, np.asarray(sim["trajectory"]["Glycogen"], dtype=float))

        _vo2_pct = 100.0 * (_vo2 / _vo2[0] - 1.0)
        _vv_pct = 100.0 * (_vv / _vv[0] - 1.0)
        _mp_pct = 100.0 * (_mp / _mp[0] - 1.0)

        # Conservative 2k power scaling (~55% sustainable power + ~30% VO2max)
        _w_2k = BASE_2K_W * (1.0 + 0.55 * (_mp / _mp[0] - 1.0) + 0.30 * (_vo2 / _vo2[0] - 1.0))
        _sec_2k = 4.0 * watts_to_split_sec(_w_2k)
        _sec_gained = _sec_2k[0] - _sec_2k

        # Submaximal HR at fixed 208 W (1:59/500m) drops as VO2max & sustainable power rise
        _fixed_rel_i = 0.75 / (1.0 + 0.65 * (_vo2 / _vo2[0] - 1.0) + 0.35 * (_mp / _mp[0] - 1.0))
        _hr_at_159 = intensity_to_hr(_fixed_rel_i)

        return pd.DataFrame(
            {
                "week": _grid,
                "plan": label,
                "vo2_pct": _vo2_pct,
                "vv_pct": _vv_pct,
                "mp_pct": _mp_pct,
                "ot_load": _ot,
                "glycogen_pct": 100.0 * _gly,
                "w_2k": _w_2k,
                "sec_2k": _sec_2k,
                "sec_gained": _sec_gained,
                "time_2k_str": [fmt_2k(_s) for _s in _sec_2k],
                "hr_at_159": _hr_at_159,
            }
        )

    _r_adapt = load_adaptation_model()
    _ath = AthleteProfileInput(sex="male", age_yr=22.0, fitness_z=1.3, hr_max_bpm=HR_MAX)
    _resolved = resolve_generic_athlete_priors(_ath)
    _init = build_initial_state_from_priors(_resolved, vo2_rel=55.0, hr_rest=HR_REST, alpha_slow_vl=0.50)

    # 1) Chapter 1: 8 weeks at 6.5 h/wk across 4 zone structures
    _plans_ch1 = [
        ("All Z2 (2:04 · ~140 bpm)", "Z2"),
        ("All Z3 Gray Zone (1:58 · ~157 bpm)", "Z3"),
        ("Polarized: 4× Z2 + 2× Z5", "Z2+Z5"),
        ("Gray + Z5: 4× Z3 + 2× Z5", "Z3+Z5"),
    ]
    _dfs_ch1 = []
    for _lbl, _pat in _plans_ch1:
        _p = make_weekly_program(_lbl, _pat, weekly_hours=6.5, weeks=8, progressive=True)
        _s = simulate_training_program(_p, r_adapt=_r_adapt, initial_state=_init, tracked_keys=TRACKED, steps_per_day=1)
        _dfs_ch1.append(sim_to_weekly_df(_s, _lbl))
    df_ch1 = pd.concat(_dfs_ch1, ignore_index=True)

    # 2) Chapter 2: Progressive vs Fixed-Split ("No Progressive Overload") over 8 weeks
    _plans_ch2 = [
        ("All Z3 — Fixed 1:59 Split (No Overload)", "Z3", False),
        ("All Z3 — Progressive Overload", "Z3", True),
        ("Polarized (Z2+Z5) — Fixed Splits", "Z2+Z5", False),
        ("Polarized (Z2+Z5) — Progressive Overload", "Z2+Z5", True),
    ]
    _dfs_ch2 = []
    for _lbl, _pat, _prog in _plans_ch2:
        _p = make_weekly_program(_lbl, _pat, weekly_hours=6.5, weeks=8, progressive=_prog)
        _s = simulate_training_program(_p, r_adapt=_r_adapt, initial_state=_init, tracked_keys=TRACKED, steps_per_day=1)
        _dfs_ch2.append(sim_to_weekly_df(_s, _lbl))
    df_ch2 = pd.concat(_dfs_ch2, ignore_index=True)

    # 3) Chapter 3: Realistic volume crossover (7, 10, 14, 18 h/wk) with two-a-day Z2/Z3 splits
    # Steady sessions stay <= 60-78 min through 14 h/wk; 90+ min paddles unlock only at 18 h/wk.
    _VOLUME_SCHEDULES = {
        7.0: {
            "steady": [(1, 60.0), (1, 60.0), (1, 60.0), (1, 60.0), (1, 60.0), (2, 60.0), (0, 0.0)],
            "steady_desc": "7 × 60m (5 single + 1 double, Sun off)",
            "z5": [(2, 60.0), ("Z5", 30.0), (1, 60.0), (2, 60.0), ("Z5", 30.0), (1, 60.0), (0, 0.0)],
            "z5_desc": "6 × 60m (2 single + 2 double) + 2 × 30m Z5, Sun off",
        },
        10.0: {
            "steady": [(2, 60.0), (1, 60.0), (2, 60.0), (2, 60.0), (1, 60.0), (2, 60.0), (0, 0.0)],
            "steady_desc": "10 × 60m (4 double + 2 single, Sun off)",
            "z5": [(2, 67.5), ("Z5", 30.0), (2, 67.5), (2, 67.5), ("Z5", 30.0), (2, 67.5), (0, 0.0)],
            "z5_desc": "8 × 68m (4 double days) + 2 × 30m Z5, Sun off",
        },
        14.0: {
            "steady": [(2, 70.0), (2, 70.0), (2, 70.0), (2, 70.0), (2, 70.0), (2, 70.0), (0, 0.0)],
            "steady_desc": "12 × 70m (6 double days, Sun off)",
            "z5": [(2, 78.0), ("Z5", 30.0), (2, 78.0), (2, 78.0), ("Z5", 30.0), (2, 78.0), (2, 78.0)],
            "z5_desc": "10 × 78m (5 double days) + 2 × 30m Z5",
        },
        18.0: {
            "steady": [(2, 90.0), (2, 90.0), (2, 90.0), (2, 90.0), (2, 90.0), (2, 90.0), (0, 0.0)],
            "steady_desc": "12 × 90m (6 double days, Sun off)",
            "z5": [(2, 102.0), ("Z5", 30.0), (2, 102.0), (2, 102.0), ("Z5", 30.0), (2, 102.0), (2, 102.0)],
            "z5_desc": "10 × 102m (5 double days) + 2 × 30m Z5",
        },
    }

    def make_volume_program(name, pattern, weekly_hours, weeks=8, progressive=True):
        _steady_i = 0.64 if pattern in ("Z2", "Z2+Z5") else 0.76
        _has_z5 = pattern in ("Z2+Z5", "Z3+Z5")
        _sched = _VOLUME_SCHEDULES[weekly_hours]["z5" if _has_z5 else "steady"]
        _phases = []
        for _wk in range(weeks):
            for _dow, (_kind, _mins) in enumerate(_sched):
                if _kind == 0:
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_rest",
                            weeks=1 / 7,
                            modality="rest",
                            aerobic_sessions_per_week=0.0,
                        )
                    )
                elif _kind == "Z5":
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_z5",
                            weeks=1 / 7,
                            modality="rowing",
                            aerobic_sessions_per_week=7.0,
                            aerobic_duration_min=_mins,
                            aerobic_intensity=0.91,
                            progressive_overload=progressive,
                        )
                    )
                else:
                    _phases.append(
                        TrainingPhase(
                            name=f"w{_wk}d{_dow}_st",
                            weeks=1 / 7,
                            modality="rowing",
                            aerobic_sessions_per_week=7.0 * _kind,
                            aerobic_duration_min=_mins,
                            aerobic_intensity=_steady_i,
                            progressive_overload=progressive,
                        )
                    )
        return TrainingProgram(name, _phases)

    _plans_ch3 = [
        ("All Z2 (2:04 · ~140 bpm)", "Z2"),
        ("All Z3 Gray Zone (1:58 · ~157 bpm)", "Z3"),
        ("Polarized (Z2 + 2× Z5)", "Z2+Z5"),
        ("Gray + Z5 (Z3 + 2× Z5)", "Z3+Z5"),
    ]
    _vol_rows = []
    for _hrs in [7.0, 10.0, 14.0, 18.0]:
        for _lbl, _pat in _plans_ch3:
            _has_z5 = _pat in ("Z2+Z5", "Z3+Z5")
            _desc = _VOLUME_SCHEDULES[_hrs]["z5_desc" if _has_z5 else "steady_desc"]
            _p = make_volume_program(f"{_pat}_{_hrs}", _pat, weekly_hours=_hrs, weeks=8, progressive=True)
            _s = simulate_training_program(_p, r_adapt=_r_adapt, initial_state=_init, tracked_keys=TRACKED, steps_per_day=1)
            _df_v = sim_to_weekly_df(_s, _lbl)
            _end = _df_v.iloc[-1]
            _vol_rows.append(
                {
                    "weekly_hours": _hrs,
                    "plan": _lbl,
                    "schedule": _desc,
                    "sec_gained": float(_end["sec_gained"]),
                    "vo2_pct": float(_end["vo2_pct"]),
                    "vv_pct": float(_end["vv_pct"]),
                    "max_ot": float(np.max(_s["trajectory"]["Overtraining_load"])),
                    "min_glyc_pct": float(100.0 * np.min(_s["trajectory"]["Glycogen"])),
                    "time_2k_str": _end["time_2k_str"],
                }
            )
    df_ch3 = pd.DataFrame(_vol_rows)

    return (
        BASE_2K_W,
        HR_MAX,
        HR_REST,
        df_ch1,
        df_ch2,
        df_ch3,
        fmt_2k,
        fmt_split,
        watts_to_split_sec,
    )


@app.cell(hide_code=True)
def _(alt, df_ch1, mo):
    _domain = [
        "All Z2 (2:04 · ~140 bpm)",
        "All Z3 Gray Zone (1:58 · ~157 bpm)",
        "Polarized: 4× Z2 + 2× Z5",
        "Gray + Z5: 4× Z3 + 2× Z5",
    ]
    _colors = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444"]

    _c_2k = (
        alt.Chart(df_ch1)
        .mark_line(strokeWidth=2.6)
        .encode(
            x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])),
            y=alt.Y("sec_gained:Q", title="2k Improvement (seconds faster)"),
            color=alt.Color(
                "plan:N",
                title="8-Week Plan (6.5 h/wk)",
                scale=alt.Scale(domain=_domain, range=_colors),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[
                alt.Tooltip("plan:N", title="Plan"),
                alt.Tooltip("week:Q", title="Week", format=".1f"),
                alt.Tooltip("time_2k_str:N", title="Projected 2k"),
                alt.Tooltip("sec_gained:Q", title="Seconds Faster", format="+.1f"),
                alt.Tooltip("vo2_pct:Q", title="VO₂max Δ (%)", format="+.1f"),
            ],
        )
        .properties(width=330, height=270, title="Projected 2k Gain Over 8 Weeks")
    )

    _ot_line = (
        alt.Chart(df_ch1)
        .mark_line(strokeWidth=2.4)
        .encode(
            x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])),
            y=alt.Y("ot_load:Q", title="Fatigue / Overtraining Load", scale=alt.Scale(domain=[0, 0.55])),
            color=alt.Color(
                "plan:N",
                scale=alt.Scale(domain=_domain, range=_colors),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("plan:N", title="Plan"),
                alt.Tooltip("week:Q", title="Week", format=".1f"),
                alt.Tooltip("ot_load:Q", title="Overtraining Load", format=".2f"),
                alt.Tooltip("glycogen_pct:Q", title="Muscle Glycogen (%)", format=".0f"),
            ],
        )
    )
    _wall = (
        alt.Chart(alt.Data(values=[{"y": 0.35, "label": "Catabolic wall (0.35)"}]))
        .mark_rule(strokeDash=[5, 4], color="#dc2626", strokeWidth=1.6)
        .encode(y="y:Q")
    )
    _wall_txt = (
        alt.Chart(alt.Data(values=[{"x": 0.3, "y": 0.37, "label": "Catabolic wall (recovery breaks down)"}]))
        .mark_text(align="left", fontSize=10, color="#dc2626", fontWeight="bold")
        .encode(x="x:Q", y="y:Q", text="label:N")
    )
    _c_ot = (_ot_line + _wall + _wall_txt).properties(
        width=330, height=270, title="Recovery Budget Used (Glycogen + Fatigue)"
    )

    _end1 = df_ch1[df_ch1["week"] == 8.0].set_index("plan")
    _z2_s = _end1.loc["All Z2 (2:04 · ~140 bpm)", "sec_gained"]
    _z3_s = _end1.loc["All Z3 Gray Zone (1:58 · ~157 bpm)", "sec_gained"]
    _pol_s = _end1.loc["Polarized: 4× Z2 + 2× Z5", "sec_gained"]
    _gz5_s = _end1.loc["Gray + Z5: 4× Z3 + 2× Z5", "sec_gained"]

    mo.vstack(
        [
            mo.md(
                f"""
                ## 1. At 6.5 h/wk, Zone 3 Isn't Poison — It Just Leaves Z5 on the Table

                Compare four ways to spend the **exact same 6.5 hours per week** (6 days on, Sunday off):

                - **All Z3 beats All Z2** (`{_z3_s:+.1f} s` vs `{_z2_s:+.1f} s` on 2k): at 6.5 h/wk, your muscle glycogen refills easily between sessions, so neither plan hits the red recovery wall.
                - **Polarized (`4× Z2 + 2× Z5`) beats both** (`{_pol_s:+.1f} s`): Z5 (`1:43`, ~180 bpm) turns on maximal cardiac stretch/preload — a central VO₂max stimulus that `1:58` never triggers.
                - **Trying to keep Z3 *and* add Z5 (`Gray + Z5`) buys zero extra speed for 2× the fatigue** (`{_gz5_s:+.1f} s` vs `{_pol_s:+.1f} s`): Z5 already spends most of your recovery budget, so doing the other four days at `1:58` instead of `2:04` parks you right on the **catabolic wall (`0.35`)** — one extra hour a week or one bad week of sleep tips you over (see Section 3).
                """
            ),
            alt.hconcat(_c_2k, _c_ot).resolve_legend(color="shared"),
            mo.callout(
                mo.md(
                    "**The real coaching reason to drop steady state from `1:58` to `2:04`:** "
                    "not because `1:58` is toxic on its own at 6.5 h/wk, but because **easy Z2 is how you pay for two real Z5 sessions a week.**"
                ),
                kind="info",
            ),
        ]
    )
    return


@app.cell(hide_code=True)
def _(alt, df_ch2, mo):
    _domain2 = [
        "All Z3 — Fixed 1:59 Split (No Overload)",
        "All Z3 — Progressive Overload",
        "Polarized (Z2+Z5) — Fixed Splits",
        "Polarized (Z2+Z5) — Progressive Overload",
    ]
    _colors2 = ["#fbbf24", "#d97706", "#6ee7b7", "#059669"]
    _dashes2 = [[5, 4], [1, 0], [5, 4], [1, 0]]

    _c_vv = (
        alt.Chart(df_ch2)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])),
            y=alt.Y("vv_pct:Q", title="Mitochondrial Density Change (%)"),
            color=alt.Color(
                "plan:N",
                title="Overload Strategy (6.5 h/wk)",
                scale=alt.Scale(domain=_domain2, range=_colors2),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            strokeDash=alt.StrokeDash(
                "plan:N",
                scale=alt.Scale(domain=_domain2, range=_dashes2),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("plan:N", title="Plan"),
                alt.Tooltip("week:Q", title="Week", format=".1f"),
                alt.Tooltip("vv_pct:Q", title="Vv_mito Δ (%)", format="+.1f"),
            ],
        )
        .properties(width=330, height=265, title="Muscle Mitochondria: Fast Climb, Then Ceiling")
    )

    _c_hr = (
        alt.Chart(df_ch2)
        .mark_line(strokeWidth=2.5)
        .encode(
            x=alt.X("week:Q", title="Week", scale=alt.Scale(domain=[0, 8])),
            y=alt.Y("hr_at_159:Q", title="Heart Rate at 1:59 / 208 W (bpm)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "plan:N",
                scale=alt.Scale(domain=_domain2, range=_colors2),
                legend=None,
            ),
            strokeDash=alt.StrokeDash(
                "plan:N",
                scale=alt.Scale(domain=_domain2, range=_dashes2),
                legend=None,
            ),
            tooltip=[
                alt.Tooltip("plan:N", title="Plan"),
                alt.Tooltip("week:Q", title="Week", format=".1f"),
                alt.Tooltip("hr_at_159:Q", title="HR at 1:59 (bpm)", format=".1f"),
                alt.Tooltip("time_2k_str:N", title="Projected 2k"),
            ],
        )
        .properties(width=330, height=265, title="Heart Rate at Fixed 1:59 Split (Aerobic Efficiency)")
    )

    _end2 = df_ch2[df_ch2["week"] == 8.0].set_index("plan")
    _z3_fix = _end2.loc["All Z3 — Fixed 1:59 Split (No Overload)", "sec_gained"]
    _z3_prg = _end2.loc["All Z3 — Progressive Overload", "sec_gained"]
    _pol_fix = _end2.loc["Polarized (Z2+Z5) — Fixed Splits", "sec_gained"]
    _pol_prg = _end2.loc["Polarized (Z2+Z5) — Progressive Overload", "sec_gained"]

    mo.vstack(
        [
            mo.md(
                f"""
                ## 2. Why "Same Split Every Week" Plateaus (Progressive vs. Fixed Overload)

                Why does a steady-state plan feel like it works fast for 4 weeks and then stalls?
                Because **adaptation is an equilibrium, not a permanent upward ramp**:

                - **Mitochondria turn over fast** (~11-day half-life) and **buffer their own signal** — the more mitochondria you build, the smaller the cellular energy disturbance from the *same* erg wattage.
                - **Pinning the PM5 to `1:59` (`208 W`)** every week means that as your fitness improves, `1:59` gets easier (heart rate drops) and **quietly becomes maintenance** (dashed lines: `{_z3_fix:+.1f} s` vs `{_z3_prg:+.1f} s` for All Z3; `{_pol_fix:+.1f} s` vs `{_pol_prg:+.1f} s` for Polarized).
                - **Progressive overload** (solid lines — letting pace rise slightly as HR/effort drops) keeps the relative stimulus alive, especially when paired with Z5.
                """
            ),
            alt.hconcat(_c_vv, _c_hr).resolve_legend(color="shared"),
        ]
    )
    return


@app.cell(hide_code=True)
def _(alt, df_ch3, mo):
    _domain3 = [
        "All Z2 (2:04 · ~140 bpm)",
        "All Z3 Gray Zone (1:58 · ~157 bpm)",
        "Polarized (Z2 + 2× Z5)",
        "Gray + Z5 (Z3 + 2× Z5)",
    ]
    _colors3 = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444"]

    _c_vol = (
        alt.Chart(df_ch3)
        .mark_line(point=alt.OverlayMarkDef(size=70), strokeWidth=2.6)
        .encode(
            x=alt.X(
                "weekly_hours:Q",
                title="Weekly Rowing Volume (hours / week)",
                scale=alt.Scale(domain=[6.5, 18.5]),
                axis=alt.Axis(values=[7, 10, 14, 18]),
            ),
            y=alt.Y("sec_gained:Q", title="8-Week 2k Improvement (seconds faster)"),
            color=alt.Color(
                "plan:N",
                title="Training Structure",
                scale=alt.Scale(domain=_domain3, range=_colors3),
                legend=alt.Legend(orient="bottom", columns=2),
            ),
            tooltip=[
                alt.Tooltip("plan:N", title="Plan"),
                alt.Tooltip("weekly_hours:Q", title="Hours / Week"),
                alt.Tooltip("schedule:N", title="Weekly Structure"),
                alt.Tooltip("sec_gained:Q", title="2k Gain (s)", format="+.1f"),
                alt.Tooltip("time_2k_str:N", title="Projected 2k"),
                alt.Tooltip("max_ot:Q", title="Peak Fatigue Load", format=".2f"),
                alt.Tooltip("min_glyc_pct:Q", title="Lowest Glycogen (%)", format=".0f"),
            ],
        )
    )
    _zero = (
        alt.Chart(alt.Data(values=[{"y": 0}]))
        .mark_rule(color="#94a3b8", strokeDash=[4, 4])
        .encode(y="y:Q")
    )
    _c_vol_full = (_c_vol + _zero).properties(
        width=660, height=300, title="The Volume Crossover: Where Zone 3 Actually Becomes the Gray Zone"
    )

    _pol7 = float(df_ch3[(df_ch3["weekly_hours"] == 7.0) & (df_ch3["plan"] == "Polarized (Z2 + 2× Z5)")]["sec_gained"].iloc[0])
    _pol18 = float(df_ch3[(df_ch3["weekly_hours"] == 18.0) & (df_ch3["plan"] == "Polarized (Z2 + 2× Z5)")]["sec_gained"].iloc[0])
    _z3_18 = float(df_ch3[(df_ch3["weekly_hours"] == 18.0) & (df_ch3["plan"] == "All Z3 Gray Zone (1:58 · ~157 bpm)")]["sec_gained"].iloc[0])
    _gz5_18 = float(df_ch3[(df_ch3["weekly_hours"] == 18.0) & (df_ch3["plan"] == "Gray + Z5 (Z3 + 2× Z5)")]["sec_gained"].iloc[0])

    mo.vstack(
        [
            mo.md(
                f"""
                ## 3. When Does Zone 3 Actually Become the "Gray Zone"?

                Scale the four plans from **7 h/wk** (club rower) up to **14–18 h/wk** (collegiate / elite volume) using **realistic two-a-day splits** instead of absurd 4-hour single sessions.
                Steady-state sessions stay at **60–78 min** through 14 h/wk; **90+ min** paddles only unlock at 18 h/wk:

                | Weekly Volume | Steady-Only (`All Z2` / `All Z3`) | With 2× Z5 (`Polarized` / `Gray + Z5`) |
                |---|---|---|
                | **7 h/wk** | `7 × 60m` (5 single + 1 double, Sun off) | `6 × 60m` (2 single + 2 double) + `2 × 30m Z5`, Sun off |
                | **10 h/wk** | `10 × 60m` (4 double + 2 single, Sun off) | `8 × 68m` (4 double days) + `2 × 30m Z5`, Sun off |
                | **14 h/wk** | `12 × 70m` (6 double days, Sun off) | `10 × 78m` (5 double days) + `2 × 30m Z5` |
                | **18 h/wk** | `12 × 90m` (6 double days, Sun off) | `10 × 102m` (5 double days) + `2 × 30m Z5` |

                Watch what emerges automatically from glycogen conservation and the metabolic ceiling — with **zero hardcoded "gray zone" rules**:

                - **At 7 h/wk:** `All Z3` still beats `All Z2`, while `Polarized` (`{_pol7:+.1f} s`) is clearly on top.
                - **At 10 h/wk:** `Gray + Z5` collapses — you cannot recover from two Z5 sessions if your other eight sessions are in Z3.
                - **At 14–18 h/wk:** Even **pure Z2 overtakes pure Z3**, while both `All Z3` (`{_z3_18:+.1f} s`) and `Gray + Z5` (`{_gz5_18:+.1f} s`) go cleanly **backwards** (slower 2k than Week 0). Meanwhile, splitting Z2 into two-a-days avoids single-session saturation and lets `Polarized` climb cleanly to **`{_pol18:+.1f} s`** — though with diminishing returns once central O₂ delivery (`P_heart`) is the bottleneck behind fixed `2×/wk` Z5.
                """
            ),
            _c_vol_full,
        ]
    )
    return


@app.cell(hide_code=True)
def _(mo):
    mo.md(r"""
## 4. Erg Cheat Sheet (For a 6:48 / 2k Rower, HRₘₐₓ = 193 bpm)

| Zone | Erg Split (`/500m`) | Heart Rate | What It Drives | Recovery Cost | Role in the Week |
|---|---|---|---|---|---|
| **Z2 Easy Base** | `2:02 – 2:06` (~180–195 W) | `135 – 146 bpm` (~70–76%) | Mitochondria + capillaries with almost zero glycogen debt | **Very low** | Bulk volume that keeps you fresh for Z5 |
| **Z3 "Gray Zone"** | `1:56 – 2:00` (~205–225 W) | `151 – 164 bpm` (~78–85%) | Slightly more peripheral drive than Z2, **no** Z5 cardiac stretch | **Moderate → High** (glycogen burn) | Fine at low volume *without* Z5; sabotages recovery once you add Z5 or high hours |
| **Z5 VO₂max** | `1:42 – 1:45` (~305–330 W) | `174 – 186 bpm` (~90–96%) | Maximal cardiac preload / stroke volume + fast-fiber mitochondria | **High** (ROS + glycogen) | 2×/wk (`4–5×4 min`) — the main lever that raises your 2k ceiling |
""")
    return


if __name__ == "__main__":
    app.run()
