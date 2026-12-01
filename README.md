# Claim Atlas

**What do 424 early-stage AI startups actually claim to do — and which claims are so crowded they have stopped meaning anything?**

The corpus is 424 one-line taglines from two consecutive startup batches (W26, S26), each labelled with a sector by the organiser. Every tagline is classified against a fixed, published vocabulary of 19 *claim families*, and every share is reported with a bootstrap confidence interval rather than as a bare percentage. Nothing here is hand-labelled per row: the vocabulary is in [`data/claim_vocabulary.json`](data/claim_vocabulary.json) and you can read every pattern.

```bash
python -m atlas.cli report                     # the whole analysis
python -m atlas.cli classify --unclassified    # the 82 taglines nothing matched
python -m atlas.cli vocabulary                 # every family, note and regex
python -m atlas.cli report --check             # fail if results/ATLAS.md is stale
```

No dependencies outside the standard library. `pytest` and `ruff` for development.

## Findings

Full report: [`results/ATLAS.md`](results/ATLAS.md). Generated, never hand-edited — `--check` in CI fails the build if the committed report drifts from the data.

### 1. "We build agents" is on 22% of taglines — and it is the most accurate thing you can say

| Claim family | Companies | Share [95% CI] |
|---|---|---|
| Agents / autonomy | 95 | 22.4% [18.4, 26.4] |
| Vertical / industry-specific | 70 | 16.5% [13.0, 20.0] |
| Physical world / hardware | 59 | 13.9% [10.6, 17.2] |
| Models / training | 51 | 12.0% [9.0, 15.1] |
| AI-native / AI-first | 50 | 11.8% [8.7, 14.9] |
| Infrastructure / platform / API | 47 | 11.1% [8.3, 14.2] |
| Data / datasets | 30 | 7.1% [4.7, 9.7] |
| Reliability / safety / assurance | 22 | 5.2% [3.3, 7.3] |
| Cost / efficiency | 13 | 3.1% [1.7, 4.7] |
| Observability / monitoring | 5 | 1.2% [0.2, 2.4] |

Six of 19 families appear on at least 10% of taglines. The two most crowded claims — *agents* and *AI-native* — are the two that distinguish least. The two least crowded — *observability* at 1.2% and *open source* at 0.9% — are the two a buyer can check on day one.

### 2. The claims that travel together are not the obvious ones

Pairs on the same tagline more often than independence predicts (`lift` = observed / expected, only pairs expected ≥1 by chance):

| Pair | Observed | Expected | Lift |
|---|---|---|---|
| Models + Simulation / world models | 9 | 1.9 | **4.7×** |
| Models + Frontier / research | 13 | 3.0 | **4.3×** |
| Data + Models | 9 | 3.6 | **2.5×** |
| AI-native + Vertical | 18 | 8.3 | **2.2×** |
| Agents + Reliability | 8 | 4.9 | **1.6×** |
| Agents + Vertical | 11 | 15.7 | **0.70×** |

Two things worth noticing. *Model work* co-occurs with *research* and *simulation* at 4× — a real cluster, and one you can find in the data rather than by intuition. And *agents* is **negatively** associated with *vertical* (0.70×) and *infrastructure* (0.76×): the tagline that says "agents" is usually saying it *instead of* a market or a system, not as well as one.

### 3. The two batches do not differ — and that is the finding

19 families, permutation test each, then Benjamini-Hochberg at FDR 0.05:

| Family | S26 | W26 | Difference | raw p | survives correction |
|---|---|---|---|---|---|
| workflow | 4% | 10% | −6 pts | 0.017 | no |
| vertical_tools | 2% | 5% | −3 pts | 0.058 | no |

**Zero families survive the correction.** The smallest raw p-value (0.017, *workflow*) is precisely what you expect from the smallest of 19 draws when nothing is happening — at FDR 0.05 you would need roughly p < 0.003 for the strongest single result. Reporting "workflow is up 2.5×" would have been a defensible-looking headline and a wrong one.

This is the part of the project that matters most: the machinery to say *no* is the same machinery that would have said yes.

## What this does not show

- **Taglines are marketing, not capability.** A company claiming "reliable" may have no test suite; one claiming nothing about reliability may be the only one that does. The atlas measures what is *said*.
- **The vocabulary is a judgement, and a coarse one.** 19 regex families are reproducible; they are not subtle. A tagline about "damage detection from VLMs" lands in `physical` and `voice` and misses what it does. The 82 unclassified taglines (19%) are the visible cost, and they are reported rather than swept into an "Other" bucket.
- **Multi-label counts do not sum to 424.** Mean 1.38 claims per tagline.
- **Claim concentration (Gini 0.42) is a property of the vocabulary**, not of the market: any finer vocabulary raises it. It is reported for completeness, not as a market claim.
- **One name is duplicated** (`Palisade`, two rows, two different pitches). Row number is the identity, and a test pins that.

## How it is built

```
src/atlas/corpus.py    load, validate and classify; multi-label, no catch-all bucket
src/atlas/stats.py     bootstrap CI, permutation test, Benjamini-Hochberg, Gini, HHI
src/atlas/analysis.py  the three questions, and the markdown report
src/atlas/cli.py       report / vocabulary / classify / json, plus --check
tests/test_atlas.py    27 tests
data/companies.csv     424 taglines, as published by the batches
data/claim_vocabulary.json  19 families, 120 patterns, a note on each
```

The statistics are written out rather than imported, because the arithmetic *is* the claim — 30 lines a reader can check beats a library call they have to trust. Two implementation choices are pinned by tests so they cannot silently drift:

- `share_ci` resamples the binomial directly instead of building a 424-element 0/1 list; a test asserts it agrees with the explicit bootstrap to within resampling noise. (Same arithmetic, 19 intervals in 0.4s instead of 139s.)
- The batch permutation test works on counts; a test asserts it agrees with the general shuffle version.

## Reproducing

```bash
git clone https://github.com/Lennykipchumba33/claim-atlas && cd claim-atlas
python -m pytest -q
python -m atlas.cli report --check      # the committed report is a fresh run
```

Every interval uses seed `2026`; the same seed gives byte-identical output on any machine, which is what `--check` relies on.
