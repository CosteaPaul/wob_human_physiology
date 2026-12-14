> **🐝 Want to play around right in your browser (no setup needed)? Check out [webofbees.com](https://webofbees.com)** — try the instant [VO2max & Mitochondrial Planner](https://webofbees.com/adaptations/planner/), explore [Group Priors & CI Narrowing](https://webofbees.com/adaptations/priors/), or launch a live Marimo sandbox and plug in your own AI key.

# `wob_human_physiology`

Mechanistic state-space ODE suite of **human acute exercise bioenergetics** (`models/main.ant`, time unit = 1 min) and **daily/multi-week training adaptation** (`models/adaptation.ant`, time unit = 1 day), paired with standalone population group intervals (`models/priors.yaml`) and interactive **Marimo** applications.

## Single-phenotype muscle (default)

```python
from wob_physio import TrainingPhase, TrainingProgram, load_adaptation_model, simulate_training_program
from wob_physio.diagnostics import diagnostic_battery

model = load_adaptation_model()
phase = TrainingPhase(weeks=1, modality="cycling", power_watts=119,
                      aerobic_sessions_per_week=4, direct_session=True)
run = simulate_training_program(TrainingProgram("Cycling", [phase]), r_adapt=model,
                                initial_state={"M_legs_alpha_slow": 0.6})
bouts, week = diagnostic_battery(reference_watts=182.85)
```

The default (`compressed=True`) uses one metabolic cell per muscle, with one activation,
metabolite history, fatigue and redox response. It implies reduced activation.
`alpha_slow` retains the repository convention (1 = slow, 0 = fast). It
interpolates ATP cost, pump share weighted by ATP cost, mitochondrial density
and lactate transport capacity. Activation is fractional segment power demand
or an explicit `M_legs_u_direct` when `M_legs_UseDirectDrive` is enabled.
There are no independent motor-unit trajectories. For drive `u` and slow
fraction `a`, the cost weights are proportional to `a` and `(1-a)*u`.
This favors economical contractions at low drive and recovers the tissue
mixture at full drive. It is not a fit to whole-muscle efficiency measurements.
Contraction-driven glycogenolysis yields 3 ATP per 2 lactate. The slow
phenotype's share of oxidative capacity approximates the fraction of spare
capacity accessible to non-PDH substrates; it does not oxidize lactate.

[Training adaptation](models/adaptation.ant) uses one tissue per segment with one
`Whole_V_mito` and `Whole_A_CSA` trajectory, composition-dependent synthesis
rates and shared quality, capillary and neural states. Composition stays
fixed during a program. Use `M_legs_V_mito_total`, `M_legs_A_CSA_total`
and `legs_Vv_mito` for comparisons. No fibre biopsy predictions are generated.
The surrogate uses its own acute sweep and cache; direct sessions integrate
one set of doses per segment. Set identical `reference_watts` for matched
workloads when comparing `diagnostic_battery` runs across layouts.

The planner, training simulations, acute ensembles and literature runner use
the same default. To compare against the old layout, explicitly pass
`compressed=False` to both loaders (also to `resolve_initial_state`,
`sample_biophysical_prior` and `simulate_acute_mc` when used separately).
Training simulations inherit the layout of the supplied adaptation instance.
The paired layout is still required for separate fibre assays and dual-drive
MuJoCo coupling. Run `python3 -m wob_physio.multiscale` to reproduce the
reference sweep: approximately 205 W at 2 mM, 252 W at 4 mM and 296 W at
98.2% of maximum simulated oxygen uptake. The 4 mM crossing is a proxy,
not a measured critical power. The surrogate uses the change in fractional
glycolysis from LT1 to peak and scales peak net ROS by the fraction of the
severe power range traversed. These are approximations, not measured
glycogen depletion or oxidant exposure. Both paths weight local glycolytic
demand by tissue mass, not by the fraction of external power produced.
The planner is experimental; even
the best candidate can predict a loss of fitness.

Calibration notes: `k_cap_syn` (0.015/day) was adjusted against six-week
capillary growth and cross-checked against trained cycling outcomes.
`f_noct_repair` (0.17) jointly fits the two sleep changes in each of the
Killer and Hausswirth overload protocols by minimizing squared residuals
divided by squared interval half-widths. These are calibration data, not
independent validation. The protocols approximate the original workloads.

## Experimental direct session coupling

```python
from wob_physio import TrainingPhase, TrainingProgram, simulate_training_program

phase = TrainingPhase(weeks=1, aerobic_sessions_per_week=3, power_watts=400,
                      work_sec=20, rest_sec=10, reps=8)
result = simulate_training_program(TrainingProgram("Intervals", [phase]))
```

Interval fields are all-or-none. They replace `aerobic_duration_min` and enable
direct simulation. Rest is unloaded **between** repetitions; the last work bout
flows into 30 minutes of recovery. For continuous work set `direct_session=True`.
Without either option the original fast training model is unchanged.

Each slow day starts a fresh representative session at the current structural
state. CVODE integrates cellular biogenesis, redox, normalized force, glycolysis,
heart rate and oxygen consumption above a 60-minute resting equilibration.
The slow model receives the weekly frequency averaged over seven days, with
signaling normalized to 30 minutes. Recovery oxygen is counted once. The runner
reuses compiled equations, not session results. It does not simulate a calendar
of consecutive bouts or carry acute fatigue between days.

This is a research comparison, not a calibrated replacement. Watts are requested
demand; muscle activation saturates and does not guarantee delivered power.
Relative intensity still uses the existing modality reference. HR reserve is
not ventricular preload, glycolytic demand is not measured glycogen use, and
oxygen-derived energy assumes mixed fuel without a separate anaerobic estimate.
Resistance training and performance readouts retain their original equations.

Run `python3 -m wob_physio.diagnostics` for a 24-hour rest check, fixed-reference
power sweep, intervals and a seven-day comparison with the surrogate. For other
cohorts or modalities, `wob_physio.diagnostics.diagnostic_battery(cohort, modality)`
returns two pandas tables. The first reports leg-pool responses, including
separate bout and recovery integrals of excess ROS in model units times minutes.
Peaks and minima are sampled during the bout, not during the recovery tail.
The second reports end-of-day states and the frequency-normalized daily signals
for 30 minutes at 65% of reference power four times per week. These fractions
are not measured percentages of VO2peak. The diagnostic does not fit parameters.

### Reduced activation

Reduced activation is native to the single-muscle model. The paired
comparison defaults to `calcium`; set `WOB_PHYSIO_ACTIVATION=reduced`
before starting Python to compare paired runs without calcium feedback.

The reduced loader fixes free and stored calcium as boundary species.
Their values and `a_Ca` are not predictions.
`activation` is bounded neural drive for force, PDH, NOX2 and biogenesis.
Linear recruitment is a hypothesis, not a single-fibre calcium dose response.
Whole-muscle force falls with the ATP hydrolysis reaction quotient
`ADP * Pi / ATP` above rest and with the lactate surrogate for acidosis.
The half-force quotient uses the original phosphate midpoint at reference
creatine kinase equilibrium, not the current creatine pool size. This
lets creatine loading spare force when it reduces ADP despite higher Pi.
It is an effective force law, not a calculation of ATP free energy.
Paired force retains its phosphate-only energetic term. Myosin retains the
weaker legacy phosphate suppression; activation cost has no such suppression.
Both active costs retain ATP availability protection. Total hydrolysis is
`J_ATPase` (basal + myosin) plus `J_pump_ATP` (effective activation cost,
not explicit transport). Do not combine this mode with measured SERCA.

At fresh, full drive the reference active budgets remain 9.5/48 mM/min.
These are effective scales, **not** unit conversions of isolated ATPase.
[Szentesi et al.](https://pmc.ncbi.nlm.nih.gov/articles/PMC2278479/) supply
only the pump fractions 51/(51+46) and 69/(69+139) from type I and IIA
fibres at 20 C. Their transfer to exercise and the mixed fast pool is unverified.

`M_legs_Whole_shortening_fraction` (likewise other muscles) is concentric speed
divided by unloaded speed. Watts alone leave it unspecified: zero means
no extra velocity correction, not that cycling is isometric. For `v` in
[0,1], force scales by `(1-v)/(1+v/0.25)` and open-loop myosin cost by `1+v`.
[Human fibre experiments](https://pubmed.ncbi.nlm.nih.gov/10920025/) support
the increasing ATP cost, not these provisional slope and curvature values.
Do not stack these corrections with external force or cadence corrections.

In the historical paired comparison at 119 W for 30 minutes, minimum fast
PCr rose from 0.60 to 14.46 mM, but seven-day leg mitochondrial quality
still fell to 0.53. The reduced model misses the continuous vs sprint
biopsy contrast and regresses on sprint ATP and critical-power PCr.
Keep it experimental; commanded power is still not achieved power.

### Experimental fixed-cadence power control

Use `load_global_model(closed_loop=True)` or `load_session_model(closed_loop=True)`
with the compressed model, not `energy_budget=True`. The planner and default
acute simulations retain the original open-loop calibration.

Closed-loop runs default to 31 mM PCr and 3.41 mM Pi at 8 mM ATP.
For either compressed loader, set `mrs_baseline=True` or `False` to choose
these pools or the older 26/2 mM pools independently of power control.
The same reference is applied to all segments, not measured separately.
With Cr/PCr = 0.375 at CK equilibrium, the [thigh MRS ranges](https://pmc.ncbi.nlm.nih.gov/articles/PMC8243949/table/nbm4246-tbl-0002/)
and the [creatine study](https://doi.org/10.1152/ajpendo.1996.271.1.E31)
screen of 32-43 mM total creatine jointly allow PCr of 30.48-31.27 mM.
Use 31 mM and the mean Pi/PCr ratio of 0.11 as calibration, not individual
measurements. The resulting 42.625 mM total creatine is conserved.

At fixed reference cadence, available watts equal fresh segment capacity
times fatigue and velocity factors. Drive rises to demand / available watts,
capped at one. Direct drive bypasses compensation. `M_legs_delivered_W` is
limited by both the request and recruited capacity; `M_legs_shortfall_W`
reports unmet demand. In this mode `supported_power_W` sums delivered watts
over the four segments. Include it in session `extra_outputs` for traces.

Unlike open loop, force reserve is `1 / (1 + max(0, Q/Q_rest - 1) / 47)`
for `Q = ADP * Pi / ATP`. The half-force scale is calibrated from the
[maximal knee-extension trial](https://doi.org/10.1113/expphysiol.2010.052688)
using end PCr and Pi at assumed CK equilibrium. Lactate still affects
metabolism but is not a separate force multiplier. The calibration does
not predict the end metabolites: a forward isometric replay retains too
much PCr and force. Transfer to dynamic exercise is experimental.

At matched fresh force, the isometric share `s = 0.0202 / 0.0333` comes
from the [isometric and shortening energy/force-time slopes](https://doi.org/10.1242/jeb.114512).
Transferring this hand-muscle ratio to other muscles and reference speeds
is provisional. For activation fraction `a` of isometric ATP, the active
cost multiplier is `s*a*drive + s*(1-a)*Force_norm + (1-s)*delivered_W/EffectiveMaxPower`.
Thus a static hold costs both activation and tension ATP. Fresh reference
cycling retains the original total. Delivered work replaces the open-loop
shortening surcharge; neither velocity nor Pi is charged a second time.
This is not a calibrated efficiency or endurance prediction: the
controller can saturate early, and continuing a simulation after failure
is **not** equivalent to completing a constant-power protocol.

### ATP and mechanical demand audit

`diagnostic_battery()` reports a leg budget at the end of the last work
step (in paired mode, repeated on both fibre rows; do not sum). At a reference 55 J/mmol
of ATP ([human exercise MRS](https://pubmed.ncbi.nlm.nih.gov/10562621/),
not a universal free energy), `60 * leg W / (55 * mM/min)` is the litres
of cell water required at **100%** conversion. The all-ATP column even
credits basal and pump expenditure. The contractile column excludes those
where resolved; legacy active ATP still includes unresolved activation.
This assumes the model's fibre fractions represent volume fractions and
ignores transient storage and transfer of mechanical energy.

Separately, if `c_atp_to_vo2` were purely stoichiometric, whole muscle
water would equal that coefficient times `2 * P/O / 0.022414` at STPD.
The [substrate-specific P/O scenarios](https://pubmed.ncbi.nlm.nih.gov/15620362/)
are sensitivity checks, not a measured exercise range. They imply 47-85 L
at the default coefficient. For scale, [whole-body MRI](https://pubmed.ncbi.nlm.nih.gov/10904038/)
reports mean total skeletal muscle masses of 33 kg in men and 21 kg in women,
including solids. Treat the conversion as an effective scale, not a measured
volume. Neither inverse-volume diagnostic changes recruitment, VO2 or training.

### Force-time plus positive work (standalone comparison)

`wob_physio.acute.contraction_atp_rate` predicts mean mmol ATP/s from
`basal_mmol_s + (tension_cost_w + work_cost * positive_work_w) / atp_j_per_mmol`.
Supply `tension_cost_w = k_F * force_time_integral_Ns / duration_s` and
positive work divided by the **same** duration. Tension cost includes
activation; do not add a pump charge. The initial work coefficient is
1 J chemical per additional joule of positive work, not 100% gross
efficiency. Absorbed work is not an ATP refund.

The [hand experiment](https://pmc.ncbi.nlm.nih.gov/articles/PMC6514452/)
supports adding positive work over a force-only model but also finds a
lengthening discount the law misses. In the
[knee-extension comparison](https://pmc.ncbi.nlm.nih.gov/articles/PMC2655428/)
holding the control non-work cost fixed misses a paired 185 mmol increase.
Power and cadence alone cannot separate a change in force-time from a
change in cost per unit force. This comparison does not replace the acute
ODE: its normalized force is not measured newtons and prescribed cycling
watts do not establish positive work per fibre.

### Forward energy budget (experimental)

Pass `energy_budget=True` to `load_global_model`, `load_session_model` or
`diagnostic_battery`. This requires and selects reduced activation. With
the diagnostic battery, reference watts stay fixed; acute oxygen delivery,
HR and direct training responses use the new conversion. The default
model and surrogate calibration are unchanged.

For each segment, multiply the fibre-weighted myosin flux (mmol/L/min)
by segment cell water (L), ATP free energy (J/mmol) and cycle-average
myosin efficiency, then divide by 60. Activation already scales the flux.
`supported_power_W` sums the smaller of this ceiling and requested positive
watts **per segment**, excluding the duplicate whole-body reference muscle.
`supported_end_W` and `shortfall_end_W` are last-work-step snapshots,
not averages. They do not solve force and cadence or increase recruitment
to meet a shortfall. A failed demand is not a completed workout.

The same volumes multiply mitochondrial ATP production, including basal
turnover. Divide by `ATP_per_O2` and multiply by 0.022414 L/mmol STPD,
then add non-muscle oxygen. Neither glycolysis nor creatine kinase is
charged immediate oxygen. The legacy glycolytic demand proxy is disabled.

Scenario assumptions, not fitted constants: 22 L muscle cell water split
48/22/18/12% as in the original oxygen aggregation (not cycling power
shares), 55 J/mmol, 5 ATP per O2 and 40% conversion of myosin energy
([isolated fibre peak efficiency](https://pubmed.ncbi.nlm.nih.gov/10920025/),
optimistic for a complete cycle). These are not individual measurements.
At 118.85 W requested after 30 minutes, only 15.84 W is supported with
the inherited ATP rates. Do not interpret the predicted oxygen uptake as
the oxygen cost of actually sustaining 118.85 W.

### Comparing calcium reuptake

`diagnostic_battery(compressed=False, measured_serca=True)` applies the experimental pump to
the acute bouts and direct training arm at unchanged reference watts. The
surrogate arm remains the comparator. For an isolated RoadRunner experiment
load `load_global_model(compressed=False)` and set `model["init(UseMeasuredSERCA)"] = 1` before configuring output selections
and resetting the model. For session integrals use
`load_session_model(compressed=False, measured_serca=True)` from `wob_physio.session`.

The experimental branch uses [human skinned-fibre measurements](https://pmc.ncbi.nlm.nih.gov/articles/PMC3961094/)
at about 23 C and 8 mM ATP: slow/fast pCa50 6.79/6.60, Hill slopes 1.73/1.68,
and estimated capacities 0.18/0.21 mmol Ca per litre fibre per second. There
is no assumed temperature correction to living muscle. A provisional 0.70 L
cell water per litre fibre converts uptake to cytoplasmic mM/min. SR calcium
is stored as a cell-water-equivalent pool, not a luminal concentration.
Rapid troponin buffering uses the existing activation curve and provisional
[mammalian model site densities, Table 2](https://pmc.ncbi.nlm.nih.gov/articles/PMC3315149/#tbl2)
(0.12/0.24 mM, not human measurements). This omits other buffers and resting
leak. Transport costs one ATP per two calcium ions in addition to the original
basal and cross-bridge flux. The phosphate inhibition term remains unvalidated.

**Not a validated exercise mode.** The existing minute-averaged RyR release
is much smaller than this pump's capacity. The model loses almost all force
under load; reduced PCr depletion or ROS is not evidence of better endurance.
The cycle-averaged pump remains the paired comparator pending independent release and
excitation measurements. The uptake assay is a calibration check, not a holdout.

## Design Philosophy ("Compression Is Intelligence")

- **Shared conserved physiological state:** Phenomenon-level training behaviors (polarized Zone 2 + Zone 5 superiority at high volume, hypertrophy dilution of mitochondria `Vv_mito = V_mito / A_CSA`, severe-domain ROS `Q_mito` dips vs. structural mitochondrial mass, Pontzer sustained metabolic scope `SusMS`) emerge from lower-order bioenergetic & recruitment laws—never lookup tables.
- **Standalone model-side priors:** `models/priors.yaml` defines population group distributions and explicit 95% intervals (`interval_95: [lo, hi]`) per `(sex, fitness_cohort)` stratum (with continuous `age_yr` / `age_range` conditioning for derived biological priors) and **zero runtime dependency on external literature repositories**.
- **External empirical courtroom:** Empirical paper packs (`wob_literature`) and the validation referee (`wob_testing_orchestration`) `pip install` this package and test its equations and group intervals against published cohorts.

## Repository Layout

```text
wob_human_physiology/
├── models/
│   ├── main.ant              # Integrated acute 4-segment + whole-body metabolic model (1 unit = 1 min)
│   ├── muscle.ant            # Whole-muscle phenotype, PCr/ATP/Pi, glycolysis & fatigue
│   ├── heart.ant             # Cardiac output, SV_scale, HR kinetics, myocardial lactate oxidation
│   ├── bloodstream.ant       # Systemic lactate shuttle & VO2 cap
│   ├── adaptation.ant        # Daily training adaptation ODE (1 unit = 1 day)
│   └── priors.yaml           # Standalone group priors & 95% reference intervals
├── wob_physio/               # Public Python API (also exposed as `utils.*` for compatibility)
├── utils/                    # Core loaders, priors resolver, training bridge, daily VO2max planner
├── notebooks/
│   ├── index.py              # Interactive landing & acute bioenergetics explorer
│   ├── vo2max_planner.py     # Day-by-day VO2max & mitochondrial training plan generator + MPC replanner
│   └── adaptation_priors.py  # 8-wk training adaptation & prior-narrowing Monte Carlo explorer
└── tests/                    # Fast standalone unit & Antimony model-linter tests
```

## Quickstart

```bash
pip install -e ".[dev,ai]"
pytest

# Run as clean interactive web apps (code hidden):
marimo run notebooks/index.py
marimo run notebooks/vo2max_planner.py
marimo run notebooks/adaptation_priors.py

# Or launch the full reactive Marimo lab (with BYO-AI assistant):
marimo edit notebooks/
```

### Acute ensembles (experimental)

`wob_physio.simulate_acute_mc` simulates sequential `AcuteStep`s using caller-supplied
joint samples of writable model parameters. It can condition those draws on lactate,
phosphate, oxygen or heart-rate `AcuteObservation`s with explicit Gaussian error SDs,
and reports weighted 68%/95% intervals and effective sample size. Optional measurement
noise is applied to future observations; omitted parameters and noise are fixed at
their defaults. The caller must provide defensible joint priors, including correlations,
and observation/model-discrepancy errors. Low effective sample size is warned about.

These are assumption-conditional intervals, **not calibrated predictive intervals**.
The Coyle extract is a group comparison, not a held-out individual coverage test.
Calibrating these intervals requires suitable independent individual step-test data.

## License

Copyright © Paul Costea (`CosteaPaul`).

Licensed under the **GNU Affero General Public License v3.0 (`AGPL-3.0-only`)** — see [`LICENSE`](./LICENSE). Free for open-source, academic, educational, and personal use; any network/SaaS deployment or derivative work must release its complete source code under AGPL-3.0.

For **commercial or proprietary licensing** without AGPL-3.0 copyleft obligations, contact Paul Costea via [GitHub (`@CosteaPaul`)](https://github.com/CosteaPaul). See [`CONTRIBUTING.md`](./CONTRIBUTING.md) for contributor licensing terms.

