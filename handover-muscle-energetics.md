# Muscle energetics

The acute model and training model both use Slow and Fast per segment.
See [README](README.md) for the state definitions, area weighting and limitations.
Use `load_global_model()`, `load_session_model()` or `load_adaptation_model()`.
The literature runner and planner use this same layout.

## Restart here (2026-12-15)

Freeze the equations and priors. Audit the fast-fibre assay mappings before
another parameter search. The default pump now charges one ATP per two Ca
transported. The saturating pump was tested in isolation, not promoted.
Substituting maximal myosin rates for cycle-averaged demand increased the
literature regressions from 3 to 21 and was withdrawn. The remaining three
are Haseler, Hoppeler and Sylta. The contraction protocols are calibration
diagnostics, not independent validation once included in the search.

The active clamp set is Lamboley: its type I and type II measurements map to
the model's Slow and Fast pools. Defer Stienen and Szentesi because their
fast-fibre results distinguish subtypes beyond the model's single Fast pool.
Do not add fibre classes or map subtype-specific estimates to the pooled Fast
parameter.

The saturating uptake mode is still diagnostic only. First check whether its
shared two-pool pump parameters can match Lamboley's uptake curves and reload
rates; the linear default cannot reproduce the normalized curve shape.
The current clamp-only screen does fit all six Slow/Fast endpoints (minimax
0.141 half-widths; diagnostic Vmax values 0.18051 and 0.19536 mmol/L fibre/s).
However, those rates do not transfer to the held-out acute replays: Spriet
continuous ATP turnover is 0.0104 vs 3.80 reported, while Burnley plateau
force is 0.0058 vs 100 N. Do not promote the pump based on its clamp fit.

The calcium-free reduced-activation mode gives similar, somewhat better replay
values without Ca states: Spriet turnover 1.22/1.24 vs 3.80/4.49; Burnley
plateau force 63 vs 100 N, end PCr 39 vs 21%, and end Pi 966 vs 364%. It still
misses important endpoints, but explicit Ca trafficking has not improved the
current acute fit. Keep it optional unless twitch, relaxation or stimulation-
frequency predictions are needed and validated.

The explicit Ca branch is structurally incomplete, not merely under-fit:

- Release is `u_drive * k_ryr * Ca_SR` (`k_ryr = 0.25 min^-1`), a slow tonic
  flux rather than rapid action-potential-triggered RyR release.
- SERCA continues to pump at rest, but release is zero when `u_drive = 0`;
  there is no resting SR leak to balance uptake and hold resting cytosolic Ca.
- The measured SERCA Vmax is converted from fibre/s to cell-water/min, while
  release uses the same nominal concentration compartment without an explicit
  SR volume or pulse/duty-cycle mapping. At saturating Ca the pump scale is
  about 16 mM/min, versus 0.375 mM/min release at the current store and `k_ryr`.

A diagnostic sweep of `k_ryr` from 0.25 to 50 min^-1 moved some outputs toward
the acute observations but did not fit them together (at 50, end PCr passed,
but end Pi was 1221 vs 364 and plateau force 5.7 vs 100 N). Do not tune a
single rate to paper endpoints. Implement a mass-balanced resting leak and a
rapid stimulus-driven release law with consistent compartment units, then
validate against Ca-transient/twitch timing before replaying exercise data.

One configuration detail to check before changing the default: `main.ant`
declares reduced activation by default, while `load_global_model()` selects
the calcium branch unless `WOB_PHYSIO_ACTIVATION=reduced` is set.

## Calcium transient targets for the two-pool model

Use the intact-mouse Slow/Fast comparison from Hollingworth, Kim and Baylor
(2012; DOI `10.1113/jphysiol.2011.220780`, Table 2) as the first twitch
benchmark. It reports directly measured, furaptra-derived free-Ca transients
from one action potential at 16 C, with slow-twitch soleus fibres (`n=6`) and
fast-twitch EDL fibres (`n=18`):

| Pool | Peak delta[Ca2+] (uM) | delta[Ca2+] FDHM (ms) | Half-rise (ms) | Time to peak (ms) |
| --- | ---: | ---: | ---: | ---: |
| Slow | 9.8 +/- 0.9 | 7.6 +/- 0.5 | 3.3 +/- 0.2 | 4.6 +/- 0.2 |
| Fast | 18.4 +/- 0.6 | 4.9 +/- 0.2 | 3.2 +/- 0.1 | 4.4 +/- 0.1 |

The fast EDL measurements are from the companion Baylor and Hollingworth
study (2003; DOI `10.1113/jphysiol.2003.041608`), summarized alongside the new
slow-fibre experiments in the 2012 paper.

These are appropriate calibration targets for an AP-evoked Ca2+ transient;
they are not exercise-level validation and should not be transferred directly
to human 37 C parameters. The experiment used intact fibres, furaptra
micro-injection and 16 C conditions. Use the measured transient shape and
amplitude as observations. The inferred SR release waveform (e.g. peak release
flux or release FDHM) is model-dependent, not a direct measurement, and is
not independently identified by these observables alone. Constrain reuptake
with the separate Lamboley SERCA assay rather than making the twitch trace
identify both release and pump kinetics.

For an initial release-pulse shape only, the literature's model-based
estimates are about 200-225 uM/ms peak and 1.6 ms FDHM for fast mouse fibres
(Baylor and Hollingworth, 2007; DOI `10.1085/jgp.200709827`), and 107 uM
released per AP with 1.7 ms FDHM for slow mouse fibres (Hollingworth et al.,
2012). These are inferred through different models, not independent
measurements; treat them as broad mechanistic starting constraints, not
targets to refit. Convert carefully to the model's SR/cytosol volume
conventions before using any flux values.

Rincón et al. (2021; DOI `10.3390/ijms222212378`) is useful as a secondary
source for calibrated Mag-Fluo-4 traces and mechanism context, but its four
fiber-type results and release-rate table are not an independent two-pool
dataset: release rates and several pump capacities were estimated or adjusted
in the model against those traces. Do not copy its subtype-specific rates into
the single Fast pool. Likewise, the four-group Calderón et al. (2010) study
(DOI `10.1113/jphysiol.2009.180893`) resolves MHC subtypes and hybrids; do not
make those extra groups required model states. The directly observed
Slow-versus-Fast endpoints above are sufficient for the first two-pool
transient check. Raw numerical traces are not supplied with the cited table;
if pointwise waveform validation is needed, digitize the published traces or
request the authors' recordings and preserve the digitized data provenance.

From this repository with sibling checkouts:

```bash
PYTHONPATH=.:../wob_testing_orchestration python3 -m wob_testing.muscle_calibration ../wob_literature --saturating
PYTHONPATH=.:../wob_testing_orchestration python3 -m pytest -q ../wob_testing_orchestration/tests
```

Omit `--saturating` for the linear diagnostic. Add `--pump-q10 1` to
`--saturating` for the temperature-neutral check. The diagnostic only
changes in-memory parameters. No diagnostic fit is used by the planner.

Do not treat commanded power as measured work or promote the planner's
effective mitochondrial capacity proxy to an empirical result.

```bash
python3 -m pytest -q
PYTHONPATH=. wob-lit run ../wob_literature
```
