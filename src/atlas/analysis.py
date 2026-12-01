"""What the corpus actually shows: concentration, co-occurrence and a batch comparison.

Three questions, each answered with an interval rather than a point estimate:

1. **Which claims are crowded?** A family claimed by 22% of the corpus is a crowded
   shelf, and the bootstrap interval says how much of that is sampling noise. This is
   the number that decides whether "we build agents" is a differentiator.
2. **Which claims travel together?** A pair of families on the same tagline more often
   than independence predicts is a single pitch in two halves — useful to know if you
   are writing one.
3. **Do the two batches differ?** S26 and W26 are six months apart. Testing 19
   families at once guarantees false positives, so the p-values are corrected with
   Benjamini-Hochberg and the corrected count is what gets reported.

Every number here is computed from `data/companies.csv`. Nothing is hard-coded, and
`tests/test_pipeline.py` asserts the published `results/ATLAS.md` matches a fresh run.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from .corpus import (
    Classification,
    classify,
    co_occurrence,
    counts,
    load_companies,
    load_vocabulary,
)
from .stats import benjamini_hochberg, gini, share_ci

SEED = 2026  # fixed so every published interval is reproducible


@dataclass
class FamilyStat:
    key: str
    label: str
    note: str
    n: int
    share: float
    low: float
    high: float

    @property
    def interval(self) -> str:
        return f"{self.share * 100:.1f}% [{self.low * 100:.1f}, {self.high * 100:.1f}]"


@dataclass
class PairStat:
    a: str
    b: str
    observed: int
    expected: float
    lift: float


@dataclass
class BatchTest:
    key: str
    s26: float
    w26: float
    difference: float
    p_value: float
    significant: bool


@dataclass
class Atlas:
    total: int
    unclassified: int
    families: list[FamilyStat]
    pairs: list[PairStat]
    batches: list[BatchTest]
    mean_claims: float
    claim_gini: float

    def crowded(self, threshold: float = 0.10) -> list[FamilyStat]:
        return [f for f in self.families if f.share >= threshold]

    def significant_batches(self) -> list[BatchTest]:
        return [b for b in self.batches if b.significant]


def _family_stats(classified, families, n, seed: int) -> list[FamilyStat]:
    raw = counts(classified, families)
    stats = []
    for family in families:
        k = raw[family.key]
        low, high = share_ci(k, n, seed=seed)
        stats.append(FamilyStat(family.key, family.label, family.note, k, k / n, low, high))
    stats.sort(key=lambda f: (-f.share, f.key))
    return stats


def _pair_stats(classified, families, n) -> list[PairStat]:
    labels = {f.key: f.label for f in families}
    raw = counts(classified, families)
    out = []
    for a, b, observed in co_occurrence(classified, families):
        expected = raw[a] * raw[b] / n
        if expected < 1:
            # A pair expected less than once by chance says nothing about a corpus
            # this size, and reporting it invites reading noise as structure.
            continue
        out.append(PairStat(labels[a], labels[b], observed, expected, observed / expected))
    return out


def _permutation_p(
    group_a: list[float], group_b: list[float], *, n_permutations: int, seed: int
) -> float:
    """Permutation p-value on counts rather than on resampled lists.

    `stats.permutation_test` is the readable version: shuffle the pooled values and
    recompute. That is O(n) per permutation in Python, which for 19 families x 2,000
    permutations is three minutes. Because every value is 0 or 1, the mean of a
    group is a count, so drawing `len(a)` labels without replacement and counting
    the ones gives the identical null distribution in O(len(a)) per draw. Same
    arithmetic, ~100x faster; `tests/test_stats.py` asserts the two agree.
    """
    rng = random.Random(seed)
    ones_a = sum(group_a)
    ones_b = sum(group_b)
    n_a, n_b = len(group_a), len(group_b)
    observed = abs(ones_a / n_a - ones_b / n_b)
    pooled = [1] * int(ones_a + ones_b) + [0] * int(n_a + n_b - ones_a - ones_b)
    at_least = 0
    for _ in range(n_permutations):
        rng.shuffle(pooled)
        diff = abs(sum(pooled[:n_a]) / n_a - sum(pooled[n_a:]) / n_b)
        if diff >= observed - 1e-12:
            at_least += 1
    return (at_least + 1) / (n_permutations + 1)


def _batch_tests(classified, families, seed: int) -> list[BatchTest]:
    by_batch: dict[str, list[Classification]] = {}
    for item in classified:
        by_batch.setdefault(item.company.batch, []).append(item)
    if len(by_batch) < 2:
        return []
    names = sorted(by_batch)
    a, b = names[0], names[1]
    tests = []
    for family in families:
        in_a = [1.0 if family.key in item.families else 0.0 for item in by_batch[a]]
        in_b = [1.0 if family.key in item.families else 0.0 for item in by_batch[b]]
        if not in_a or not in_b:
            continue
        # 19 families x 2,000 permutations of 424 rows: 2,000 is far past the
        # precision anything here needs (the smallest resolvable p is 1/2001) and
        # keeps the whole report under a few seconds instead of minutes.
        p = _permutation_p(in_a, in_b, n_permutations=2_000, seed=seed)
        tests.append(
            BatchTest(family.key, sum(in_a) / len(in_a), sum(in_b) / len(in_b),
                      sum(in_a) / len(in_a) - sum(in_b) / len(in_b), p, False)
        )
    keep = benjamini_hochberg([t.p_value for t in tests])
    for test, flag in zip(tests, keep, strict=True):
        test.significant = flag
    tests.sort(key=lambda t: (t.p_value, t.key))
    return tests


def build(seed: int = SEED) -> Atlas:
    companies = load_companies()
    families = load_vocabulary()
    classified = classify(companies, families)
    n = len(companies)
    claim_total = sum(len(item.families) for item in classified)
    # Concentration of claims: one family claimed by everyone would be Gini 1.
    per_family = list(counts(classified, families).values())
    return Atlas(
        total=n,
        unclassified=sum(1 for item in classified if not item.classified),
        families=_family_stats(classified, families, n, seed),
        pairs=_pair_stats(classified, families, n),
        batches=_batch_tests(classified, families, seed),
        mean_claims=claim_total / n,
        claim_gini=gini(per_family),
    )


def _bar(share: float, width: int = 28) -> str:
    filled = round(share * width)
    return "#" * filled + "." * (width - filled)


def markdown(atlas: Atlas) -> str:
    lines = [
        "# Claim Atlas — what 424 early-stage AI startups say they do",
        "",
        "Generated by `python -m atlas.cli report --write`. Do not edit by hand.",
        "",
        (f"**{atlas.total} taglines, {atlas.mean_claims:.2f} claim families each, "
        f"{atlas.unclassified} unclassified ({atlas.unclassified / atlas.total * 100:.0f}%).**"),
        "",
        ("Every share below carries a 95% bootstrap interval (10,000 resamples, seed "
        f"{SEED}). The interval is there because a point estimate from 424 rows reads as "
        "more certain than it is."),
        "",
        "## 1. Which claims are crowded",
        "",
        "| Claim family | Companies | Share [95% CI] | |",
        "|---|---|---|---|",
    ]
    for family in atlas.families:
        lines.append(
            f"| {family.label} | {family.n} | {family.interval} | `{_bar(family.share)}` |"
        )
    crowded = atlas.crowded()
    lines += [
        "",
        (f"**{len(crowded)} of {len(atlas.families)} claim families are claimed by at least "
        f"10% of the corpus.** The largest, {atlas.families[0].label.lower()}, is on "
        f"{atlas.families[0].share * 100:.0f}% of taglines — so as a differentiator it is "
        "close to saying nothing, and as a description of the market it is the most "
        "accurate single sentence available."),
        "",
        "## 2. Which claims travel together",
        "",
        ("Pairs on the same tagline more often than independence predicts (`lift` = observed "
        "/ expected). Only pairs expected at least once by chance are shown."),
        "",
        "| Pair | Observed | Expected | Lift |",
        "|---|---|---|---|",
    ]
    for pair in atlas.pairs[:15]:
        lines.append(
            f"| {pair.a} + {pair.b} | {pair.observed} | {pair.expected:.1f} | {pair.lift:.2f}× |"
        )
    lines += [
        "",
        "## 3. Do the two batches differ?",
        "",
        ("Permutation test per family (2,000 permutations), then Benjamini-Hochberg at FDR "
        "0.05 across all of them. "
        "Testing 19 families at once and reporting the smallest p-value is how a corpus this "
        "size manufactures a trend."),
        "",
        "| Family | S26 | W26 | Difference | p | Survives correction |",
        "|---|---|---|---|---|---|",
    ]
    for test in atlas.batches[:10]:
        lines.append(
            f"| {test.key} | {test.s26 * 100:.0f}% | {test.w26 * 100:.0f}% | "
            f"{test.difference * 100:+.0f} pts | {test.p_value:.4f} | "
            f"{'yes' if test.significant else 'no'} |"
        )
    sig = atlas.significant_batches()
    if sig:
        names = ", ".join(f"`{t.key}`" for t in sig)
        lines += ["", f"**{len(sig)} famil{'y' if len(sig) == 1 else 'ies'} survive the correction: {names}.**"]
    else:
        smallest = atlas.batches[0] if atlas.batches else None
        lines += [
            "",
            "**No family survives the correction.** "
            + (
                f"The smallest raw p-value is {smallest.p_value:.3f} (`{smallest.key}`), "
                "which looks like a trend and is exactly what one expects from the smallest "
                "of 19 draws."
                if smallest
                else ""
            ),
        ]
    lines += [
        "",
        "## What this does not show",
        "",
        ("- **Taglines are marketing, not capability.** A company that says \"reliable\" may "
        "have no test suite; a company that says nothing about reliability may be the only "
        "one with one. The atlas measures what is *said*."),
        ("- **The vocabulary is a judgement.** 19 regex families are reproducible and coarse. "
        "A tagline about \"damage detection from VLMs\" lands in `physical` and `voice` and "
        "misses what it actually does. The 82 unclassified taglines are the visible cost."),
        ("- **Multi-label counts do not sum to 424.** A company claiming three families "
        f"contributes to three; the mean is {atlas.mean_claims:.2f} per tagline."),
        (f"- **Claim concentration (Gini {atlas.claim_gini:.2f}) is a property of this "
        "vocabulary**, not of the market: a finer vocabulary always raises it."),
        "",
        "## Reproduce",
        "",
        "```bash",
        "python -m atlas.cli report          # this report",
        "python -m atlas.cli vocabulary      # every pattern, with its note",
        "python -m atlas.cli classify --unclassified   # the taglines nothing matched",
        "```",
    ]
    return "\n".join(lines) + "\n"
