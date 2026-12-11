import marimo

__generated_with = "0.22.5"
app = marimo.App(width="full")


@app.cell(hide_code=True)
def _():
    import os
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

    from wob_physio import load_global_model, load_model_priors

    r_global = load_global_model()
    r_global.timeCourseSelections = ["time", "[B_lactate]", "HR", "[M_legs_Fast_PCr]", "[M_legs_Slow_PCr]"]
    sandbox_url = os.getenv("WOB_SANDBOX_URL", "").strip()
    return alt, load_model_priors, mo, np, os, pd, r_global, sandbox_url


@app.cell(hide_code=True)
def _(mo, sandbox_url):
    _banner = (
        mo.callout(
            mo.md(
                f"🔬 **Shared App Mode:** Want to inspect/edit the Antimony ODEs or plug in your own AI API key? "
                f"[**Launch an Isolated Live Marimo Sandbox →**]({sandbox_url})"
            ),
            kind="info",
        )
        if sandbox_url
        else mo.md("")
    )

    mo.vstack([
        _banner,
        mo.md("""
        # WOB Human Physiology — Mechanistic Bioenergetics & Adaptation Lab

        A **glass-box, continuously falsifiable** ODE model of human exercise metabolism (`models/main.ant`, time unit = 1 min) and multi-week training adaptation (`models/adaptation.ant`, time unit = 1 day), constrained by stratified population priors and an empirical literature validation suite.

        ### Interactive Apps
        - [**Per-Session VO2max & Mitochondrial Training Planner (`vo2max_planner.py`) →**](./planner/) — Day-by-day endurance training plan optimizer (`REST`, `Z2`, `Z3`, `Z4`, `Z5`) with Pareto modality frontiers, 68%/95% Monte Carlo uncertainty bands, and closed-loop readiness replanning.
        - [**8-Week Adaptation & Group-Interval Narrowing (`adaptation_priors.py`) →**](./priors/) — Explore how replacing `null` traits (`Sex`, `Age`, `Cohort`, `VO2max`, `Resting HR`, `Type I %`) narrows population priors and 68%/95% forecast intervals across an 8-week concurrent, cycling, or heavy resistance block.
        - **Individual-Participant Biopsy Cohorts:**
          [Pataky et al. 2025 (HIIT vs. RT)](./papers/pataky_2025_hiit_vs_rt_individual/) ·
          [Botella et al. 2025 (MICT vs. SIT MitoVD)](./papers/botella_2025_mict_vs_sit_individual/) ·
          [Moesgaard et al. 2026 (Fiber Hypertrophy)](./papers/moesgaard_2026_individual_hypertrophy/) ·
          [Seaborne et al. 2018 (Loading/Detraining/Retraining)](./papers/seaborne_2018_individual_retraining/)

        ### Using Your Own AI in Sandbox Mode (`marimo edit`)
        When running inside a live sandbox (`marimo edit`), click the **Settings (⚙️) → AI** menu in the top-right corner and paste your **OpenAI, Anthropic, or Google Gemini API key**. `.marimo.toml` pre-loads full model context so you can ask your AI to run custom training blocks, perturb `adaptation.ant` kinetics, or plot acute lactate/PCr dynamics.
        """),
    ])
    return


@app.cell(hide_code=True)
def _(mo):
    ui_power = mo.ui.slider(100, 420, value=260, step=10, label="Constant Cycling Power (W)")
    ui_minutes = mo.ui.slider(5, 30, value=15, step=5, label="Bout Duration (min)")
    ui_mito = mo.ui.slider(0.7, 1.8, value=1.0, step=0.05, label="Athlete Mitochondrial Density Scale")
    mo.vstack([
        mo.md("### Quick Acute Bioenergetic Probe (`models/main.ant`)"),
        mo.hstack([ui_power, ui_minutes, ui_mito], justify="start", gap=1.5),
    ])
    return ui_minutes, ui_mito, ui_power


@app.cell(hide_code=True)
def _(alt, mo, pd, r_global, ui_minutes, ui_mito, ui_power):
    r_global.resetToOrigin()
    r_global.athlete_mito_scale = float(ui_mito.value)
    r_global.GlobalPower = float(ui_power.value)
    _sim = r_global.simulate(0.0, float(ui_minutes.value), 120)
    _df = pd.DataFrame(_sim, columns=["Time (min)", "Blood Lactate (mM)", "Heart Rate (bpm)", "Fast-Pool PCr (mM)", "Slow-Pool PCr (mM)"])

    _c_lac = (
        alt.Chart(_df)
        .mark_line(strokeWidth=2.5, color="#dc2626")
        .encode(x="Time (min):Q", y=alt.Y("Blood Lactate (mM):Q", scale=alt.Scale(zero=True)))
        .properties(width=420, height=210, title="Systemic Blood Lactate (mM)")
    )
    _pcr_df = _df.melt(id_vars="Time (min)", value_vars=["Slow-Pool PCr (mM)", "Fast-Pool PCr (mM)"], var_name="Pool", value_name="PCr (mM)")
    _c_pcr = (
        alt.Chart(_pcr_df)
        .mark_line(strokeWidth=2.5)
        .encode(x="Time (min):Q", y="PCr (mM):Q", color="Pool:N")
        .properties(width=420, height=210, title="Quadriceps Slow vs. Fast Fiber PCr Depletion")
    )

    mo.vstack([
        mo.hstack([
            mo.stat(label="End Blood Lactate", value=f"{_df['Blood Lactate (mM)'].iloc[-1]:.2f} mM", bordered=True),
            mo.stat(label="End Heart Rate", value=f"{_df['Heart Rate (bpm)'].iloc[-1]:.0f} bpm", bordered=True),
            mo.stat(label="End Fast-Pool PCr", value=f"{_df['Fast-Pool PCr (mM)'].iloc[-1]:.1f} mM", bordered=True),
        ], widths="equal", gap=1.0),
        alt.hconcat(_c_lac, _c_pcr),
    ])
    return


if __name__ == "__main__":
    app.run()
