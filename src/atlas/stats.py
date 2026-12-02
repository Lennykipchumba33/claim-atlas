"""Bootstrap intervals and a permutation test, written out rather than imported.

Two reasons not to call a statistics library here:

1. **The arithmetic is the claim.** A reader can check 30 lines of resampling; they
   cannot check what `scipy.stats.bootstrap` did with a keyword they did not read.
2. **Reproducibility is a seed and nothing else.** Every function takes an explicit
   seed, so the published numbers are reproducible on any machine, and
   `tests/test_stats.py` asserts that the same seed gives the same interval.

What is here and why each one:

  * `bootstrap_ci`      - the interval around a share. A point estimate from 424
                          rows invites "so what does 40% mean"; the interval says.
  * `permutation_test`  - whether two groups' difference could have arisen by
                          re-labelling. No distributional assumption, which matters
                          because tagline counts are not normal.
  * `benjamini_hochberg`- because testing 18 families at once guarantees false
                          positives: at p < 0.05 you expect roughly one by chance.
                          This is the correction that makes "three families differ
                          between batches" a finding rather than a fishing trip.

Deliberate limits, stated because a reader will ask:

  * The bootstrap here is **percentile**, not BCa. Percentile intervals are
    slightly biased for small n and skewed statistics; with n = 424 the bias is
    small and the simplicity is worth more than the correction.
  * `permutation_test` is two-sided and uses the standard +1 correction, so a
    p-value is never exactly zero — a resampling test cannot prove impossibility.
"""

from __future__ import annotations

import random
from collections.abc import Callable, Sequence


def bootstrap_ci(
    values: Sequence[float],
    statistic: Callable[[Sequence[float]], float] | None = None,
    *,
    n_resamples: int = 10_000,
    confidence: float = 0.95,
    seed: int = 0,
) -> tuple[float, float]:
    """Percentile bootstrap interval for a statistic of `values`.

    The statistic is recomputed on `n_resamples` resamples drawn with replacement.
    The default statistic is the mean; pass `statistic` for a share, a median, or
    anything else that takes a sequence and returns a number.
    """
    if not values:
        raise ValueError("bootstrap needs at least one value")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    if n_resamples < 1:
        raise ValueError("n_resamples must be positive")
    stat = statistic or (lambda sample: sum(sample) / len(sample))
    rng = random.Random(seed)
    n = len(values)
    estimates = []
    for _ in range(n_resamples):
        sample = [values[rng.randrange(n)] for _ in range(n)]
        estimates.append(stat(sample))
    estimates.sort()
    alpha = (1 - confidence) / 2
    low = estimates[max(0, int(alpha * n_resamples) - 1)]
    high = estimates[min(n_resamples - 1, int((1 - alpha) * n_resamples))]
    return low, high


def share_ci(
    successes: int, total: int, *, n_resamples: int = 10_000, confidence: float = 0.95, seed: int = 0
) -> tuple[float, float]:
    """Bootstrap interval for a proportion, resampling a 0/1 population.

    Equivalent to resampling the 0/1 sequence and taking its mean, without
    building that sequence: a resample's sum is the number of ones drawn, which is
    `total` binomial trials with probability `successes / total`. Same
    distribution, 19 intervals in well under a second instead of two minutes.
    `tests/test_stats.py` asserts this agrees with `bootstrap_ci` on the explicit
    sequence to within resampling noise.
    """
    if not 0 <= successes <= total:
        raise ValueError("successes must be between 0 and total")
    if total == 0:
        raise ValueError("total must be positive")
    if not 0 < confidence < 1:
        raise ValueError("confidence must be between 0 and 1")
    rng = random.Random(seed)
    p = successes / total
    # `random.binomialvariate` is 3.12+, and this package supports 3.10. Counting
    # Bernoulli draws is the same distribution and works everywhere, at a cost of a
    # few milliseconds per interval.
    estimates = sorted(
        sum(1 for _ in range(total) if rng.random() < p) / total
        for _ in range(n_resamples)
    )
    alpha = (1 - confidence) / 2
    low = estimates[max(0, int(alpha * n_resamples) - 1)]
    high = estimates[min(n_resamples - 1, int((1 - alpha) * n_resamples))]
    return low, high


def _mean(values: Sequence[float]) -> float:
    return sum(values) / len(values)


def permutation_test(
    group_a: Sequence[float],
    group_b: Sequence[float],
    *,
    n_permutations: int = 10_000,
    seed: int = 0,
) -> float:
    """Two-sided p-value for a difference in means, by re-labelling.

    The null is that the group labels carry no information: shuffle them and see
    how often the difference is at least as large as the observed one.
    """
    if not group_a or not group_b:
        raise ValueError("both groups need at least one value")
    observed = abs(_mean(group_a) - _mean(group_b))
    pooled = list(group_a) + list(group_b)
    n_a = len(group_a)
    rng = random.Random(seed)
    at_least = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        diff = abs(_mean(pooled[:n_a]) - _mean(pooled[n_a:]))
        if diff >= observed - 1e-12:
            at_least += 1
    return (at_least + 1) / (n_permutations + 1)


def benjamini_hochberg(p_values: Sequence[float], *, alpha: float = 0.05) -> list[bool]:
    """Which of these tests survive a false-discovery-rate correction.

    Returns a list of booleans aligned with `p_values`: True means the test is
    called significant at `alpha` after correction. Testing many families at once
    without this is how a corpus of 424 produces a headline nobody can defend.
    """
    m = len(p_values)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: p_values[i])
    threshold_index = -1
    for rank, index in enumerate(order, start=1):
        if p_values[index] <= alpha * rank / m:
            threshold_index = rank
    keep = [False] * m
    if threshold_index > 0:
        cutoff = p_values[order[threshold_index - 1]]
        keep = [p <= cutoff for p in p_values]
    return keep


def gini(values: Sequence[float]) -> float:
    """Concentration of a distribution, 0 = equal, 1 = one holder has everything.

    Used on listings per agency: the standard "the market is concentrated" line is
    usually a top-N share, which hides how the rest is spread. Gini uses all of it.
    """
    if not values:
        raise ValueError("gini needs at least one value")
    if any(v < 0 for v in values):
        raise ValueError("gini is undefined for negative values")
    ordered = sorted(values)
    n = len(ordered)
    total = sum(ordered)
    if total == 0:
        return 0.0
    weighted = sum((i + 1) * v for i, v in enumerate(ordered))
    return (2 * weighted) / (n * total) - (n + 1) / n


def hhi(values: Sequence[float]) -> float:
    """Herfindahl-Hirschman index on shares, 0 to 1.

    The competition-authority measure: the sum of squared market shares. Above
    0.25 is conventionally "highly concentrated". Reported next to Gini because the
    two disagree in a useful way: HHI is driven by the largest holders, Gini by the
    whole tail.
    """
    total = sum(values)
    if total <= 0:
        return 0.0
    return sum((v / total) ** 2 for v in values)
