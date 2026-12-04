"""Stream the MIDAS-R count statistic over ordered typed observations."""

import numpy as np

EPSILON = 1e-12


def grouped_keys(times, keys):
    order = np.lexsort((times, keys))
    ordered_times = times[order]
    ordered_keys = keys[order]
    switches = (np.diff(ordered_times) != 0) | (np.diff(ordered_keys) != 0)
    starts = np.r_[0, np.flatnonzero(switches) + 1]
    sizes = np.diff(np.r_[starts, len(times)])
    return order, ordered_keys[starts], ordered_times[starts], sizes


def midas_scope(groups, origin, width, alpha):
    order, keys, times, sizes = groups
    ticks = (times - origin) // width + 1
    scores = np.zeros(len(keys))
    previous_key = None
    previous_tick = 0
    total = 0
    recent = 0.0
    for index, (key, tick, size) in enumerate(zip(keys.tolist(), ticks.tolist(), sizes.tolist())):
        if key != previous_key:
            total = 0
            recent = 0.0
        elif tick != previous_tick:
            recent *= alpha ** (tick - previous_tick)
        cumulative = total + 1
        excess = recent + 1 - cumulative / tick
        if tick > 1 and excess > EPSILON:
            scores[index] = excess**2 * tick**2 / (cumulative * (tick - 1))
        total += size
        recent += size
        previous_key = key
        previous_tick = tick
    result = np.empty(len(order))
    result[order] = np.repeat(scores, sizes)
    return result
