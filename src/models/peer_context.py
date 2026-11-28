"""Compare current categorical attributes to the most recent record of each other actor."""


def peer_profile(records, attributes):
    peers = {row.user: (row.role, row.department) for row in records}
    result = []
    for indices in ((0,), (1,), (0, 1)):
        observed = [values for values in peers.values()
                    if all(values[j] >= 0 and attributes[j] >= 0 for j in indices)]
        hits = sum(all(values[j] == attributes[j] for j in indices) for values in observed)
        result.extend(((hits + .5) / (len(observed) + 1), len(observed) / 64))
    return tuple(result)
