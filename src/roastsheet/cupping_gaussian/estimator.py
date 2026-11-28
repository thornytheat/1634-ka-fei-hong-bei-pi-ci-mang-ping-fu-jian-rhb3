from collections import defaultdict
from math import exp, fsum, log, pi
from statistics import mean


def _sensory_signature(s):
    development, tone, moisture, heat = s.vector
    return (development, tone, moisture, heat, (development + tone) * (0.3 + heat))


def train(rows):
    reference = defaultdict(list)
    for row in rows:
        reference[int(row.y)].append(_sensory_signature(row.signal))
    all_data = [point for samples in reference.values() for point in samples]
    pooled = []
    for col in zip(*all_data):
        center = mean(col)
        pooled.append(
            max(0.0008, fsum((x - center) ** 2 for x in col) / len(col) * 0.11)
        )
    densities = {}
    for label, samples in reference.items():
        columns = tuple(zip(*samples))
        expectation = tuple(mean(col) for col in columns)
        variance = tuple(
            max(floor, fsum((x - m) ** 2 for x in col) / max(1, len(samples) - 1))
            for col, m, floor in zip(columns, expectation, pooled)
        )
        densities[label] = (
            expectation,
            variance,
            log((len(samples) + 0.5) / (len(rows) + 1)),
        )
    return {
        "sensory_density": densities,
        "variance_floor": tuple(pooled),
        "marginal_support": {str(k): len(v) for k, v in reference.items()},
    }


def infer(state, signal):
    values = _sensory_signature(signal)
    posterior = []
    for label in (0, 1):
        centers, variance, log_prior = state["sensory_density"][label]
        posterior.append(
            log_prior
            - fsum(
                (log(2 * pi * v) + (x - m) ** 2 / v) / 2
                for x, m, v in zip(values, centers, variance)
            )
        )
    base = max(posterior)
    normal, flag = [exp(value - base) for value in posterior]
    return flag / (normal + flag)


def explain(state):
    return {
        "sensory_density": state["sensory_density"],
        "variance_floor": state["variance_floor"],
        "samples_by_outcome": state["marginal_support"],
    }
