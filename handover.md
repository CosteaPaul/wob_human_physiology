# Handover: Replacing `adaptation.ant`'s Surrogate Physics with Direct `main.ant` Flux Coupling

## 1. Current State (Where We Stopped Today)

- **Committed (`11e8694` on `main`):**
  - [models/adaptation.ant](./models/adaptation.ant) now takes physical per-segment mechanical power (`P_legs`, `P_lower_back`, `P_upper_back`, `P_arms` in Watts), `session_min`, and `sessions_per_day`, with zero `piecewise()` calls (enforced in [tests/test_model_linter.py](./tests/test_model_linter.py)) and thermodynamic Joule-to-kcal conversion (`91.85 kcal/d/W`).
  - Test status at `11e8694`: `pytest` `16/16` passing (`test_model_linter.py`, `test_planner.py`, `test_priors.py`), `marimo check` clean on both notebooks, and `wob-lit` across all 104 papers at **82 passed, 9 newly resolved, 13 open targets, 0 regressions**.
- **Unstaged work already in working tree (DO NOT revert):**
  - Pre-existing acute/lactate-shuttle edits in [models/main.ant](./models/main.ant), [models/muscle.ant](./models/muscle.ant), [models/heart.ant](./models/heart.ant), [models/bloodstream.ant](./models/bloodstream.ant), [wob_physio/acute.py](./wob_physio/acute.py), [wob_physio/model.py](./wob_physio/model.py), [tests/test_acute.py](./tests/test_acute.py) (paired with `papers/brooks_2018_lactate_shuttle/*` in `wob_literature`).
  - **Step 0 tomorrow:** Finish/commit that acute `main.ant` state cleanly first so we build on a single settled `main.ant`.

---

## 2. Why We Are Refactoring Again ("Stop Maintaining a Fake Cartoon of `main.ant`")

Even after stripping `piecewise()` and modality magic numbers, ~60% of [models/adaptation.ant](./models/adaptation.ant) is still a **hand-written algebraic cartoon** trying to approximate acute physiology that [models/main.ant](./models/main.ant) *already solves from conserved first principles*:

| Duplicated Surrogate in `adaptation.ant` | Already Exists Mechanistically in `main.ant` |
|---|---|
| `u_cell`, `wagner_norm`, `r_spec`, `min(1.0, r_spec)` | Explicit `sys_O2_sat`, capillary `O2` extraction, and per-segment blood flow / `VO2` |
| `recruit_pool(aero_RelInt, k_sig, theta)` | Actual Slow & Fast motor-unit activation and cross-bridge ATPase flux in `muscle.ant` |
| `Fast_u_metab - Fast_u_lt1`, `Km_gly_sat` | Actual `Slow`/`Fast` glycolytic flux `v_gly`, intracellular `Lac_intra`, MCT1/MCT4 shuttle, and blood `Lac_sys` |
| `d_cp_local` supra-CP ROS parabola | Actual cellular `[ADP]`/`[Pi]`/`PCr` depletion and mitochondrial ETC/NOX2 ROS generation vs scavenging |
| `eval_w_*` + `1 / max(max(c_legs, ...))` | Ergometer power ceiling of `main.ant` under any segment share vector |

### Why running `main.ant` directly is completely feasible
- `CVODE` in RoadRunner is an adaptive-step stiff C++ solver, **not** a fixed `dt = 1 s` loop:
  - 23 hours of post-workout recovery (once `PCr`/`Lac`/`HR` equilibrate in ~20 min) takes ~20 solver steps (`< 1 ms`).
  - A 60-minute continuous session in `main.ant` takes `~3–5 ms`; an interval session (`5×4 min` or `8×20 s` sprints) takes `~15–40 ms`.
  - A full 8-week program (`~48` sessions) simulated directly through `main.ant` takes **~0.3–1.0 s**.
- For `250×` Monte Carlo draws and `50×` planner grid searches, integrating each unique session in `main.ant` (or caching session impulses across slow-state updates) keeps full MC runs around `~1 s` while **deleting every single surrogate acute equation** from `adaptation.ant`.

---

## 3. Target Architecture for Tomorrow

### Layer 1: Acute Bioenergetics = `models/main.ant` (Single Source of Truth)
Given current structural organ capacities (`Slow/Fast N_mito`, `A_CSA`, `Cap_ratio`, `Q_mito`, `VO2_max_scale`, `SV_scale`, `HR_rest`, `Glycogen`) and any workout protocol $P_{\text{seg}}(t)$ (continuous **or** true intervals like `8×20 s` on / `10 s` off):
Integrate `main.ant` over the session + post-exercise EPOC tail (`+30 min`) to obtain exact daily impulses:
1. **Per-pool metabolic stress (`Slow`, `Fast` in each segment):**
   - $I_{\text{AMP}, p} = \int \max(0, [\text{AMP}]_p(t) - [\text{AMP}]_{p,\text{rest}})\,dt$ (drives `V_mito'` and `Cap_ratio'`)
   - $I_{\text{mech}, p} = \int F_{\text{mech}, p}(t)\,dt$ (drives `A_CSA'` and `Neural_drive'`)
2. **Per-segment redox impulse:**
   - $I_{\text{ROS,horm}, s} = \int J_{\text{ROS,sig}, s}(t)\,dt$ and $I_{\text{ROS,dmg}, s} = \int J_{\text{ROS,unscav}, s}(t)\,dt$ (drives `Q_mito_remodel'` and `Q_mito'`)
3. **Whole-body substrate & thermodynamic energy:**
   - $\Delta \text{Glyc}_{\text{use}} = \int J_{\text{glyc}}(t)\,dt$ (drives `Glycogen'`)
   - $E_{\text{ex,kcal}} = \int \dot{E}_{\text{ATP/O2}}(t)\,dt$ including real EPOC tail (drives `SusMS` and `Fat_Mass_kg'` with zero guessed `kcal_per_W_day` or `c_aero_repair_bmr` fudge factors)
4. **Central cardiac preload & output:**
   - $I_{Q,\text{submax}} = \int (Q_{\text{heart}}(t) - Q_{\text{rest}})\,dt$ and $I_{\text{preload}} = \int \text{stretch}_{\text{LV}}(t)\,dt$ (drives plasma-volume + myocardial remodeling of `VO2_max_scale'`, `SV_scale'`, `HR_rest'`)

### Layer 2: Slow State-Space Turnover = Stripped `models/adaptation.ant` (~150 lines instead of 500)
`models/adaptation.ant` retains **only** slow conservation/remodeling differential equations:
- `V_mito'`, `A_CSA'` (with `AMPK -> mTORC1` interference and `V_mito / A_CSA` dilution)
- `Cap_ratio'`, `Q_mito'`, `Q_mito_remodel'`, `Neural_drive'`
- Two-timescale central `VO2_max_scale` (`V_plasma` fast saturating preload + `V_myocard` eccentric chamber growth) + `SV_scale'`, `HR_rest'`
- `Glycogen'`, `SusMS_chronic'`, `Overtraining_load'`, `Nocturnal_Repair_Heat'`, `Fat_Mass_kg'`

Zero `eval_w_*`, zero `max(max(...))`, zero `min(1.0, r_spec)`, zero `wagner_norm`, zero `recruit_pool` duplication, and `wob_physio/multiscale.py` curve-fitting surrogates can be retired or reduced to parameter sharing.

---

## 4. Concrete Execution Checklist for Tomorrow

1. **Settle `main.ant` working tree:** Inspect and commit the unstaged `main.ant` / `muscle.ant` / `heart.ant` / `bloodstream.ant` / `acute.py` changes (`pytest tests/test_acute.py`).
2. **Expose acute impulse integrators (or accumulators) on `main.ant`:**
   - Verify runtime of a 60-min steady workout, a `4×8 min` HIT session, and an `8×20 s` sprint session (`scribbans_2014`) in `main.ant` (`< 25 ms`/session target), including the 30-min post-exercise EPOC/PCr resynthesis tail.
3. **Strip `adaptation.ant` down to pure slow-turnover ODEs:**
   - Remove all acute recruitment, O2-cascade, glycolytic-threshold, and modality readout algebra from `models/adaptation.ant`.
   - Move ergometer modality benchmark evaluation (`Maintained_Power_W`, `VO2peak` in cycling vs rowing vs arm-crank) into `wob_physio/acute.py` / `wob_physio/training.py` using `main.ant` directly.
4. **Support real interval prescriptions in `TrainingPhase`:**
   - Allow `work_sec` / `rest_sec` / `reps` on `TrainingPhase` (falling back to continuous `aerobic_duration_min` when omitted) so sprint/HIIT papers (`scribbans_2014`, `gunnarsson_2019`, `sorensen_2026`, `cardinale_2021`) run their actual work/rest physics through `main.ant` instead of duration-smeared averages.
5. **Re-validate against `pytest` + `wob-lit` (104 papers):**
   - Check which of the remaining 13 open targets (`scribbans_2014`, `stoggl_2014`, `filipas_2022`, `ronnestad_2025`, `granata_2016`) resolve automatically once `main.ant` drives post-sprint `[AMP]`/EPOC and two-compartment plasma/myocardial remodeling, and flag any paper protocol bugs (`cardinale_2021` smeared 15h @ 80%) for human inspection.
