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

The clamp assays constrain four of six tested rates. Neither release rate
affects these endpoints. Linear uptake cannot reproduce normalized uptake
curves. With saturating uptake, fixed pump shape and myosin Q10 of 2.6, one
irreducible conflict remains among these screening windows:

- Stienen: type IIA myosin ATPase extrapolated to 35 C (already corrected).
- Szentesi: type IIA pump ATP share from the BDM intercept at 20 C.
- Lamboley: type II net store refill time at 23 C.

The exact clamp-only minimax score is 1.629 at pump Q10=3 and 1.100 at
Q10=1 (agreement requires <=1). The maximum compatible common pump Q10
is 0.8119 under these mappings. This is not a physiological estimate or
proof the papers disagree. The five-study dynamic search was exploratory
only (10 evaluations); it did not establish a global optimum.

Next: check the primary methods for net uptake versus gross pump turnover,
leak, fibre volume and swelling corrections, temperature transfer and type
II versus IIA sampling. Document any justified mapping change in the study
folder. Repeat the cheap clamp check first. Only revisit release kinetics
using Spriet and Burnley if the clamp conflict is resolved. Do not widen
windows or fit an inverse temperature response to force agreement.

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
