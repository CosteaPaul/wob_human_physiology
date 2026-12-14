"""Integrate exercise responses in a dedicated copy of the acute model (minutes)."""

from typing import Mapping, Sequence

import numpy as np

from wob_physio.acute import AcuteStep
from wob_physio.model import SEGMENTS, load_global_model, muscle_pools


def load_session_model(extra_outputs: Sequence[str] = (), *, measured_serca: bool = False,
                       reduced_activation: bool | None = None, energy_budget: bool = False,
                       compressed: bool = True, closed_loop: bool = False,
                       mrs_baseline: bool | None = None):
    """Add CVODE quadratures only to the session runner, not to acute MC or MuJoCo."""
    model = load_global_model(reduced_activation=reduced_activation, energy_budget=energy_budget,
                              compressed=compressed, closed_loop=closed_loop, mrs_baseline=mrs_baseline)
    signals = (
        "total_VO2_flux", "HR",
        *(f"M_{seg}_{pool}_{signal}"
          for seg in SEGMENTS for pool in muscle_pools(compressed)
          for signal in ("S_cell_biogen", "S_cell_q_remodel", "J_ROS_excess",
                         "f_force", "v_gly")),
    )
    model._signals = signals
    if measured_serca and model["UseReducedActivation"]:
        raise ValueError("Measured SERCA and reduced activation are mutually exclusive")
    for signal in signals:
        model.addParameter("I_" + signal, 0.0, False)
        model.addRateRule("I_" + signal, signal, signal == signals[-1])
    if measured_serca:
        # Setting initial values rebuilds RoadRunner's selections; do it before selecting integrals.
        model["init(UseMeasuredSERCA)"] = 1.0
    model.timeCourseSelections = ["time", *("I_" + key for key in signals), *signals, *extra_outputs]
    return model


def integrate_session(model, steps: Sequence[AcuteStep], shares: Mapping[str, float],
                      recovery_min: float = 30.0, *,
                      trace: list[dict[str, float]] | None = None) -> dict[str, float]:
    """Run from freshly initialized structural state; return net signal-minutes.

    Powers are prescribed demands, not measured mechanical output. Oxygen is in
    litres, HR in beats. Recovery oxygen is a subset of total net oxygen.
    Optional traces sample work every five seconds and unloaded steps every minute
    (or more frequently for short steps), including both ends of each step,
    relative to the end of equilibration. Integrals still use CVODE rate rules.
    """
    if not steps or any(not np.isfinite(s.duration_min) or s.duration_min <= 0
                        or not np.isfinite(s.power_w) or s.power_w < 0 for s in steps):
        raise ValueError("Expected nonnegative power and positive duration for each step")
    if not np.isfinite(recovery_min) or recovery_min < 0:
        raise ValueError("Recovery minutes must be finite and nonnegative")
    if (set(shares) - set(SEGMENTS) or any(v < 0 for v in shares.values())
            or not np.isclose(sum(shares.values()), 1.0)):
        raise ValueError("Segment shares must be nonnegative and sum to one")

    model.UseSegmentPowers = 1
    model.GlobalPower = 0
    keys = [f"P_{seg}" for seg in SEGMENTS]
    weights = np.array([shares.get(seg, 0.0) for seg in SEGMENTS])
    model.setValues(keys, np.zeros(len(keys)))
    start = 60.0
    rest = model.simulate(0, start, 2)[-1]
    signals = model._signals
    initial, baseline = np.split(np.asarray(rest[1:1 + 2 * len(signals)]), 2)
    t = start
    protocol = list(steps)
    if recovery_min:
        protocol.append(AcuteStep(0, recovery_min))
    for i, step in enumerate(protocol):
        model.setValues(keys, weights * step.power_w)
        end = t + step.duration_min
        samples_per_min = 12 if step.power_w else 1
        points = 2 if trace is None else 1 + int(np.ceil(step.duration_min * samples_per_min))
        result = model.simulate(t, end, points)
        row = result[-1]
        if trace is not None:
            columns = result.colnames
            for sample in result:
                record = dict(zip(columns, map(float, sample)))
                record["time"] -= start
                record["power_w"] = step.power_w
                record["recovery"] = float(i == len(steps))
                trace.append(record)
        t = end
        if i == len(steps) - 1:
            work_o2 = row[1] - initial[0] - (t - start) * baseline[0]
    net = row[1:1 + len(signals)] - initial - (t - start) * baseline
    if not np.all(np.isfinite(net)):
        raise ValueError("Non-finite acute session integral")
    return {**dict(zip(signals, map(float, net))), "recovery_o2_l": float(net[0] - work_o2)}
