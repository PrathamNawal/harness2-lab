"""Pass rates and the interval on the difference between two harnesses.

Outcomes are {case_id: [bool, ...]}: one bool per repeat, True = the case fully passed.
An errored run is not an outcome (the model never answered), so it is refused rather than
counted as a failure. Standard library only.
"""

import random


def _check(runs):
    if not runs:
        raise ValueError("no cases")
    for case, reps in runs.items():
        if not reps or not all(isinstance(x, bool) for x in reps):
            raise ValueError(f"case {case!r} needs a non-empty list of True/False (rerun errored repeats): {reps!r}")


def _mean(xs):
    return sum(xs) / len(xs)


def outcomes(saved):
    """Turn a saved run (old one-run format or repeats) into {case_id: [bool, ...]}."""
    out = {}
    for r in saved["results"]:
        if r.get("error"):
            raise ValueError(f"case {r['id']!r} errored, so this run can't be scored: {r['error'][:200]}")
        out.setdefault(r["id"], []).append(bool(r["all_passed"]))
    return out


def pass_rate(runs):
    """Share of cases fully passed, averaged over repeats (every case weighs the same)."""
    _check(runs)
    return _mean([_mean(reps) for reps in runs.values()])


def paired_diff(a, b, n=5000, seed=0):
    """(diff, low, high) for pass_rate(b) - pass_rate(a): positive means b is better.

    95% percentile interval from a paired bootstrap: resample cases, then the repeats of
    each side within a sampled case. Both sides must cover the same cases.
    """
    _check(a)
    _check(b)
    if set(a) != set(b):
        raise ValueError(f"the two runs cover different cases: {sorted(set(a) ^ set(b))}")
    rng = random.Random(seed)
    cases = sorted(a)

    def resampled(reps):
        return _mean(rng.choices(reps, k=len(reps)))

    samples = []
    for _ in range(n):
        picked = rng.choices(cases, k=len(cases))
        samples.append(_mean([resampled(b[c]) - resampled(a[c]) for c in picked]))
    samples.sort()
    return pass_rate(b) - pass_rate(a), samples[int(0.025 * (n - 1))], samples[int(round(0.975 * (n - 1)))]
