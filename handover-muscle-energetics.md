# Muscle energetics

The acute model and training model both use Slow and Fast per segment.
See [README](README.md) for the state definitions, area weighting and limitations.
Use `load_global_model()`, `load_session_model()` or `load_adaptation_model()`.
The literature runner and planner use this same layout.

Next: check calcium pump cost and myosin flux against the fibre measurements,
then test force and PCr during continuous and intermittent contractions.
Do not treat commanded power as measured work or promote the planner's
effective mitochondrial capacity proxy to an empirical result.

```bash
python3 -m pytest -q
PYTHONPATH=. wob-lit run ../wob_literature
```
