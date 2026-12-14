# Handover: compressed muscle energetics (2026-12-14)

**Next experiment:** distinguish activation during a contraction from
cycle-average power. Test whether duty cycle and the cost of repeatedly
developing tension explain the discrepancy below. Do not multiply all ATP
costs by 4.45 or switch the planner to closed loop.

## What runs today

- [Muscle](models/muscle.ant) and [adaptation](models/adaptation.ant) use
  one metabolic and adaptive history per segment. `alpha_slow` changes
  effective properties, not the number of populations. Paired MuJoCo
  callers in `wob_sports` explicitly use `compressed=False`.
- The planner still uses open-loop calibration. Its 2/4 mM lactate
  landmarks are proxies, not measured critical power. This pass changed
  force reserve to use ADP*Pi/ATP, weighted surrogate glycolysis by tissue
  mass and calibrated capillary growth and overnight repair. See the
  [README](README.md) for assumptions. Literature protocol fixes and new
  assays live in the sibling `wob_literature` repository.
- Experimental: `load_global_model(closed_loop=True)` or
  `load_session_model(closed_loop=True)` from [model.py](wob_physio/model.py)
  and [session.py](wob_physio/session.py). At fixed cadence, drive rises
  until it saturates; direct neural drive bypasses compensation. Compare
  `M_legs_delivered_W`, `M_legs_shortfall_W` and `supported_power_W`
  with the request. Do not count failed work as completed. This is **not**
  the separate `energy_budget=True` conversion experiment.
- Closed loop defaults to 31 mM PCr, 3.41 Pi, 11.625 Cr and 8 ATP, satisfying
  the thigh MRS ratios, creatine screen and CK equilibrium. Open loop uses
  26/2/9.75/8. Set `mrs_baseline` explicitly to isolate controller effects.
  Changing the pools globally raised regressions from 9 to 14.

## Why the multiplier alone failed

The reference active cost includes both activation and force at zero work.
The isometric share is 0.0202/0.0333 (Ortega); activation is a fraction
of that share (Szentesi). Positive work uses delivered, not requested,
watts. These are provisional transfers across muscles and speeds.

In a temporary sweep, scale both `M_legs_base_Slow_k_ATPase` and
`M_legs_base_Fast_k_ATPase` together, preserving their ratio. For each
scale replay Burnley's 60 maximal 3 s contractions with 2 s rest, zero
external watts. Fit simulated contraction-end PCr at 3, 8, ..., 298 s to
`100 - 79*(1-exp(-t/38))` by least squares. This is the paper's fitted
group response, **not raw samples**. Set initial parameters before setting
the protocol: RoadRunner initial assignments can reset current inputs.

| Scale | Final PCr (% rest) | Pi (% rest) | Force (N) | Isolated leg W after 15 min requesting 100 W |
|---|---:|---:|---:|---:|
| 1 (retained) | 69.4 | 379 | 179 | 100 |
| 3.42 (force match) | 34.5 | 699 | 100 | 11.6 |
| 4.45 (PCr curve fit) | 20.7 | 827 | 60 | 5.3 |
| Burnley | 21 | 364 | 100 | not measured |

The 100 W comparison is a model sanity check, not a Burnley outcome.
Burnley normalized Pi and PCr separately. At constant ATP, one-to-one
transfer and the assumed pools, 79% PCr depletion implies ~818% Pi.
Do not infer an unobserved phosphate sink from relative group means.
The 47-fold excess quotient scale is calibrated on this study, not validated
independently. The retained PCr time constant is 43.6 s vs 38 +/- 10 s.

Spriet provides an independent check: at 51.2 s matched active time under
occlusion, observed continuous vs intermittent turnover was 3.80 vs 4.49
mmol/kg dry/s active. Model: 0.895 vs 0.895; even at 4.45x: 2.85 vs 2.85.
Full drive for 20 Hz stimulation, zero local oxygen and 3.3 L/kg dry are
approximations. The model has no explicit cost of repeated activation.

## Next session

1. Replay continuous and pulsed direct drive at matched force-time and
   zero work. Separately compare steady vs pulsed cycling at matched
   **delivered** work. Integrate hydrolysis, oxidative and glycolytic
   ATP through work and rest. Separate active seconds from elapsed time.
2. Check feasibility first: at duty fraction `d`, mean watts require
   `P_mean/d` during work. With a linear work cost, duty alone cannot
   change the cost of equal work. Check whether recruitment nonlinearity
   helps or worsens the mismatch before adding a transition cost.
3. Keep one muscle history. Use independent measurements, not per-paper
   switches or wider intervals. Refit the surrogate and check the planner
   before promoting any acute change. Temporary probes belong in `tmp/`.

## Reproduce from this repository

```bash
python3 -m pytest -q --tb=short
PYTHONPATH=. wob-lit run ../wob_literature \
  --paper burnley_2010_knee_extension_force \
  --paper spriet_1988_isometric_atp \
  --paper meyerspeer_2021_resting_thigh_mrs
PYTHONPATH=. wob-lit run ../wob_literature
```

52 physiology tests passed. Final bank: 112 papers, 73 passed, 9 newly
resolved, 21 tracked open, 9 regressions. Burnley and Spriet instantiate
closed loop; Meyerspeer checks the supplied default model, so it remains
open there. This is not a full closed-loop validation.

Remaining regressions: Bergman, Haseler, Jones, Sjogaard and Timmons
(physiology); Bogdanis, Botella, Howald and Moesgaard (simultaneous
fibre histories unavailable). Do not duplicate whole-muscle outputs to
stand in for independent fibre observations.
