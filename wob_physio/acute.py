"""Acute model ensembles and step-test conditioning.

The caller supplies joint parameter draws and observation errors. The resulting
intervals are conditional on those assumptions and are not empirically calibrated.
"""

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Sequence
import warnings

import numpy as np

from wob_physio.model import load_global_model


ACUTE_OUTPUTS = (
    "[B_lactate]",
    "M_legs_PCr_total",
    "M_legs_Pi_total",
    "total_VO2_flux",
    "HR",
)


@dataclass(frozen=True)
class AcuteStep:
    power_w: float
    duration_min: float


@dataclass(frozen=True)
class AcuteObservation:
    step: int
    output: str
    value: float
    sd: float


def _weighted_interval(values: np.ndarray, weights: np.ndarray) -> Dict[str, float]:
    order = np.argsort(values)
    ordered = values[order]
    cumulative = np.cumsum(weights[order]) - 0.5 * weights[order]
    quantiles = np.interp([0.025, 0.16, 0.5, 0.84, 0.975], cumulative, ordered)
    return dict(zip(("ci95_lo", "ci68_lo", "median", "ci68_hi", "ci95_hi"), map(float, quantiles)))


def simulate_acute_mc(
    steps: Sequence[AcuteStep],
    parameter_samples: Mapping[str, Sequence[float]],
    observations: Sequence[AcuteObservation] = (),
    measurement_sd: Optional[Mapping[str, float]] = None,
    seed: int = 42,
) -> Dict:
    """Simulate joint model-parameter draws and optionally condition on step observations.

    Draws must already represent the caller's joint prior, including correlations.
    Unspecified parameters and initial states remain at their model defaults; include
    a rest step if a resting equilibration is needed. Parameter names are writable
    ``main.ant`` symbols. Observation errors are independent Gaussian SDs in the units
    of the selected output; they must include any appropriate model discrepancy.
    ``measurement_sd`` optionally
    adds independent Gaussian noise to *future* observations, separately from the
    latent model output. Each step begins at the preceding step's terminal state.

    Returns the simulated samples, prior and posterior weighted intervals, posterior
    weights and effective sample size. No empirical coverage is implied.
    """
    if not steps:
        raise ValueError("At least one step is required")
    for step in steps:
        if not np.isfinite(step.power_w) or step.power_w < 0:
            raise ValueError("Step power must be finite and nonnegative")
        if not np.isfinite(step.duration_min) or step.duration_min <= 0:
            raise ValueError("Step duration must be finite and positive")
    if not parameter_samples:
        raise ValueError("Provide joint parameter samples")
    samples = {key: np.asarray(value, dtype=float) for key, value in parameter_samples.items()}
    if any(arr.ndim != 1 or not np.all(np.isfinite(arr)) for arr in samples.values()):
        raise ValueError("Parameter samples must be finite one-dimensional arrays")
    sizes = {len(arr) for arr in samples.values()}
    if len(sizes) != 1 or next(iter(sizes)) < 2:
        raise ValueError("Parameter samples must have the same length of at least two")
    n = next(iter(sizes))
    reserved = {
        "GlobalPower", "UseSegmentPowers", "P_legs", "P_lower_back",
        "P_upper_back", "P_arms", "athlete_mito_scale",
    }
    if reserved.intersection(samples) or any("UseDirectDrive" in key for key in samples):
        raise ValueError("Step power and segment power controls cannot be sampled")
    for key, arr in samples.items():
        if key.endswith("_alpha_slow") and np.any((arr < 0) | (arr > 1)):
            raise ValueError(f"{key} must be a fraction in [0, 1]")
        if (key.endswith("_mito_scale") or key in {"VO2_max_cap", "H_SV_scale", "H_HR_rest", "H_HR_max"}) and np.any(arr <= 0):
            raise ValueError(f"{key} must be positive")
    for obs in observations:
        if not isinstance(obs.step, int) or not 0 <= obs.step < len(steps):
            raise ValueError("Observation step index is out of range")
        if obs.output not in ACUTE_OUTPUTS:
            raise ValueError(f"Unknown observation output: {obs.output}")
        if not np.isfinite(obs.value) or not np.isfinite(obs.sd) or obs.sd <= 0:
            raise ValueError("Observation values must be finite and SDs must be positive")
    noise = dict(measurement_sd or {})
    for key, sd in noise.items():
        if key not in ACUTE_OUTPUTS or not np.isfinite(sd) or sd < 0:
            raise ValueError(f"Invalid measurement SD for {key}")

    model = load_global_model()
    rest_hr = samples.get("H_HR_rest", np.full(n, float(model["H_HR_rest"])))
    max_hr = samples.get("H_HR_max", np.full(n, float(model["H_HR_max"])))
    if np.any(max_hr <= rest_hr):
        raise ValueError("Maximum heart rate must exceed resting heart rate")
    model.timeCourseSelections = ["time", *ACUTE_OUTPUTS]
    predicted = np.empty((n, len(steps), len(ACUTE_OUTPUTS)))
    for i in range(n):
        model.resetToOrigin()
        for key, arr in samples.items():
            model[key] = float(arr[i])
        time = 0.0
        for j, step in enumerate(steps):
            model["GlobalPower"] = float(step.power_w)
            end = time + float(step.duration_min)
            result = np.asarray(model.simulate(time, end, 2), dtype=float)
            predicted[i, j, :] = result[-1, 1:]
            time = end
    if not np.all(np.isfinite(predicted)):
        raise ValueError("Acute simulation produced non-finite output")

    log_weights = np.zeros(n)
    for obs in observations:
        column = ACUTE_OUTPUTS.index(obs.output)
        residual = (predicted[:, obs.step, column] - obs.value) / obs.sd
        log_weights -= 0.5 * residual * residual
    if not np.all(np.isfinite(log_weights)):
        raise ValueError("Observation likelihood is non-finite")
    weights = np.exp(log_weights - np.max(log_weights))
    weights /= np.sum(weights)
    ess = float(1.0 / np.sum(weights * weights))
    if observations and ess < max(2.0, 0.1 * n):
        warnings.warn(
            f"Low effective sample size ({ess:.1f}/{n}); posterior intervals may be unreliable",
            RuntimeWarning,
            stacklevel=2,
        )

    rng = np.random.default_rng(seed)
    future = predicted.copy()
    for key, sd in noise.items():
        column = ACUTE_OUTPUTS.index(key)
        future[:, :, column] += rng.normal(0.0, sd, size=(n, len(steps)))
    prior_weights = np.full(n, 1.0 / n)
    prior = []
    posterior = []
    for j in range(len(steps)):
        prior.append({key: _weighted_interval(future[:, j, k], prior_weights) for k, key in enumerate(ACUTE_OUTPUTS)})
        posterior.append({key: _weighted_interval(future[:, j, k], weights) for k, key in enumerate(ACUTE_OUTPUTS)})
    return {
        "outputs": ACUTE_OUTPUTS,
        "samples": predicted,
        "predictive_samples": future,
        "prior": prior,
        "posterior": posterior,
        "prior_parameters": {key: _weighted_interval(arr, prior_weights) for key, arr in samples.items()},
        "posterior_parameters": {key: _weighted_interval(arr, weights) for key, arr in samples.items()},
        "weights": weights,
        "effective_sample_size": ess,
    }
