# Agent & Contributor Guide (`wob_human_physiology`)

## 1. Scientific Governance Rules

1. **Mechanistic Compression Only:** Never patch `models/*.ant` with non-overlapping threshold switches or unphysical high-order Hill exponents (`^9`, `^14`) to fit individual studies. Every new mechanism must compress across datasets or narrow calibrated predictive CIs.
2. **Deliberate Prior Governance:** `models/priors.yaml` holds frozen, model-side population group intervals (`interval_95: [lo, hi]`). Never auto-tune or widen `models/priors.yaml` just to make a failing external literature check pass—surface discrepancies and review deliberately.
3. **Zero Biomechanics / Zero Literature Coupling:** Keep this repository pure physiology (`tellurium`, `numpy`, `scipy`, `pandas`, `pyyaml`, `altair`, `marimo`). 3D MuJoCo twins belong in `wob_sports`; literature paper folders belong in `wob_literature`, orchestrated by `wob_testing_orchestration`. Do not put paper/author-year citations in `models/*.ant`—model comments should stay minimal and strictly explain why a physiological mechanism is legitimate, while empirical literature lives in the validation suite.

## 2. Validation Commands

```bash
pytest
python3 -m marimo check notebooks/index.py notebooks/vo2max_planner.py notebooks/adaptation_priors.py
```
