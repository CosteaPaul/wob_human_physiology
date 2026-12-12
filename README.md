> **🐝 Want to play around right in your browser (no setup needed)? Check out [webofbees.com](https://webofbees.com)** — try the instant [VO2max & Mitochondrial Planner](https://webofbees.com/adaptations/planner/), explore [Group Priors & CI Narrowing](https://webofbees.com/adaptations/priors/), or launch a live Marimo sandbox and plug in your own AI key.

# `wob_human_physiology`

Mechanistic state-space ODE suite of **human acute exercise bioenergetics** (`models/main.ant`, time unit = 1 min) and **daily/multi-week training adaptation** (`models/adaptation.ant`, time unit = 1 day), paired with standalone population group intervals (`models/priors.yaml`) and interactive **Marimo** applications.

## Design Philosophy ("Compression Is Intelligence")

- **Shared conserved physiological state:** Phenomenon-level training behaviors (polarized Zone 2 + Zone 5 superiority at high volume, hypertrophy dilution of mitochondria `Vv_mito = V_mito / A_CSA`, severe-domain ROS `Q_mito` dips vs. structural mitochondrial mass, Pontzer sustained metabolic scope `SusMS`) emerge from lower-order bioenergetic & recruitment laws—never lookup tables.
- **Standalone model-side priors:** `models/priors.yaml` defines population group distributions and explicit 95% intervals (`interval_95: [lo, hi]`) per `(sex, fitness_cohort)` stratum (with continuous `age_yr` / `age_range` conditioning for derived biological priors) and **zero runtime dependency on external literature repositories**.
- **External empirical courtroom:** Empirical paper packs (`wob_literature`) and the validation referee (`wob_testing_orchestration`) `pip install` this package and test its equations and group intervals against published cohorts.

## Repository Layout

```text
wob_human_physiology/
├── models/
│   ├── main.ant              # Integrated acute 4-segment + whole-body metabolic model (1 unit = 1 min)
│   ├── muscle.ant            # Henneman Slow/Fast fiber pools, PCr/ATP/Pi, glycolysis & fatigue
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

