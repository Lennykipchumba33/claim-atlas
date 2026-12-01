"""Tests for the claim atlas.

Two things are pinned here and they are different:

1. **The statistics are right.** A bootstrap that silently returns the point
   estimate, or a Benjamini-Hochberg that calls everything significant, would make
   every published number wrong while the tests stayed green. Each function is
   checked against a case whose answer is known by hand.
2. **The classification is what the report says it is.** A corpus that silently
   loses rows, or a vocabulary whose patterns stopped compiling, changes the
   headline without changing any code.
"""

from __future__ import annotations

import json
import random
import statistics
from pathlib import Path

import pytest

from atlas.analysis import SEED, _permutation_p, build, markdown
from atlas.cli import main
from atlas.corpus import (
    Company,
    classify,
    co_occurrence,
    counts,
    load_companies,
    load_vocabulary,
)
from atlas.stats import (
    benjamini_hochberg,
    bootstrap_ci,
    gini,
    hhi,
    permutation_test,
    share_ci,
)

ROOT = Path(__file__).resolve().parents[1]


# --- the corpus --------------------------------------------------------------


def test_the_corpus_loads_every_row():
    companies = load_companies()
    assert len(companies) == 424
    # One name appears twice with two different pitches, so the row number is the
    # identity, not the name. Counting names would have hidden that.
    assert len({c.row for c in companies}) == 424
    duplicates = [c.name for c in companies if [d.name for d in companies].count(c.name) > 1]
    assert set(duplicates) == {"Palisade"}
    assert {c.batch for c in companies} == {"S26", "W26"}


def test_a_row_without_a_pitch_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text(
        "#,Company,What it does,Sector,Batch\n1,No Pitch,,AI,S26\n", encoding="utf-8"
    )
    with pytest.raises(ValueError, match="no company name or no pitch"):
        load_companies(path)


def test_a_csv_missing_a_column_is_rejected(tmp_path):
    path = tmp_path / "bad.csv"
    path.write_text("Company,What it does\nX,does things\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing columns"):
        load_companies(path)


# --- the vocabulary ----------------------------------------------------------


def test_the_vocabulary_compiles_and_has_unique_keys():
    families = load_vocabulary()
    assert len(families) >= 15
    assert len({f.key for f in families}) == len(families)
    assert all(f.patterns for f in families)


def test_a_duplicate_family_key_is_rejected(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"families": [
        {"key": "a", "patterns": ["x"]},
        {"key": "a", "patterns": ["y"]},
    ]}), encoding="utf-8")
    from atlas.corpus import load_vocabulary as load

    with pytest.raises(ValueError, match="duplicate family key"):
        load(path)


def test_an_invalid_pattern_is_rejected_with_its_family(tmp_path):
    path = tmp_path / "vocab.json"
    path.write_text(json.dumps({"families": [{"key": "broken", "patterns": ["(unclosed"]}]}),
                    encoding="utf-8")
    from atlas.corpus import load_vocabulary as load

    with pytest.raises(ValueError, match="family broken has an invalid pattern"):
        load(path)


def test_classification_is_multi_label_and_counts_once_per_family():
    families = load_vocabulary()
    company = Company(1, "X", "AI-native agents for insurance claims", "AI", "S26")
    result = classify([company], families)[0]
    assert {"ai_native", "agents", "vertical_ops"} <= set(result.families)
    assert len(result.families) == len(set(result.families))


def test_a_tagline_matching_nothing_is_unclassified_not_forced():
    families = load_vocabulary()
    company = Company(1, "X", "Kebra", "Other", "S26")
    assert classify([company], families)[0].families == []


def test_co_occurrence_counts_each_pair_once_per_company():
    families = load_vocabulary()
    companies = [
        Company(1, "A", "agents and infrastructure", "AI", "S26"),
        Company(2, "B", "agents and infrastructure", "AI", "S26"),
    ]
    pairs = {(a, b): n for a, b, n in co_occurrence(classify(companies, families), families)}
    assert pairs[("agents", "infrastructure")] == 2
    raw = counts(classify(companies, families), families)
    assert raw["agents"] == 2
    assert raw["infrastructure"] == 2


# --- the statistics ----------------------------------------------------------


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible():
    values = [float(v) for v in range(1, 101)]
    low, high = bootstrap_ci(values, seed=7)
    assert low < statistics.mean(values) < high
    assert (low, high) == bootstrap_ci(values, seed=7)
    assert bootstrap_ci(values, seed=8) != (low, high)


def test_a_tighter_confidence_level_gives_a_narrower_interval():
    values = [float(v) for v in range(1, 101)]
    narrow = bootstrap_ci(values, confidence=0.80, seed=3)
    wide = bootstrap_ci(values, confidence=0.99, seed=3)
    assert (narrow[1] - narrow[0]) < (wide[1] - wide[0])


def test_bootstrap_of_a_constant_is_that_constant():
    assert bootstrap_ci([5.0] * 20, seed=1) == (5.0, 5.0)


def test_bootstrap_rejects_empty_input():
    with pytest.raises(ValueError, match="at least one value"):
        bootstrap_ci([])


def test_share_ci_agrees_with_bootstrapping_the_explicit_sequence():
    # The fast path must be the same arithmetic, not a different estimator.
    explicit = bootstrap_ci([1.0] * 95 + [0.0] * 329, seed=11)
    fast = share_ci(95, 424, seed=11)
    assert abs(fast[0] - explicit[0]) < 0.02
    assert abs(fast[1] - explicit[1]) < 0.02


def test_share_ci_rejects_impossible_counts():
    with pytest.raises(ValueError, match="between 0 and total"):
        share_ci(5, 3)


def test_permutation_test_finds_a_large_difference_and_not_a_small_one():
    rng = random.Random(0)
    a = [1.0 if rng.random() < 0.6 else 0.0 for _ in range(200)]
    b = [1.0 if rng.random() < 0.1 else 0.0 for _ in range(200)]
    assert permutation_test(a, b, n_permutations=500, seed=1) < 0.01
    c = [1.0 if rng.random() < 0.5 else 0.0 for _ in range(200)]
    d = [1.0 if rng.random() < 0.5 else 0.0 for _ in range(200)]
    assert permutation_test(c, d, n_permutations=500, seed=1) > 0.05


def test_the_count_based_permutation_agrees_with_the_generic_one():
    rng = random.Random(4)
    a = [1.0 if rng.random() < 0.3 else 0.0 for _ in range(180)]
    b = [1.0 if rng.random() < 0.2 else 0.0 for _ in range(240)]
    slow = permutation_test(a, b, n_permutations=800, seed=9)
    fast = _permutation_p(a, b, n_permutations=800, seed=9)
    assert abs(slow - fast) < 0.05


def test_a_permutation_p_value_is_never_exactly_zero():
    # A resampling test cannot prove impossibility, and a p of 0 would be a lie.
    p = permutation_test([1.0] * 50, [0.0] * 50, n_permutations=100, seed=2)
    assert p > 0


def test_benjamini_hochberg_rejects_the_smallest_of_many_nulls():
    # 19 tests, all noise: the smallest raw p is expected to look interesting and
    # must not be called significant.
    nulls = [0.021, 0.062, 0.111, 0.114, 0.151, 0.189, 0.224, 0.241, 0.347, 0.383]
    assert not any(benjamini_hochberg(nulls))
    strong = [0.0001, 0.002] + nulls
    assert all(benjamini_hochberg(strong)[:2])


def test_benjamini_hochberg_keeps_the_order_of_its_input():
    p_values = [0.5, 0.001, 0.3]
    keep = benjamini_hochberg(p_values)
    assert len(keep) == 3
    assert keep[1] is True


def test_gini_spans_equal_to_concentrated():
    assert gini([1, 1, 1, 1]) == pytest.approx(0.0)
    assert gini([0, 0, 0, 100]) > 0.7
    assert gini([0, 0]) == 0.0


def test_hhi_flags_a_concentrated_market():
    assert hhi([1, 1, 1, 1]) == pytest.approx(0.25)
    assert hhi([0, 0, 0, 100]) == pytest.approx(1.0)


# --- the published report ----------------------------------------------------


def test_the_report_is_reproducible_and_states_its_limits():
    first = markdown(build(seed=SEED))
    assert first == markdown(build(seed=SEED))
    assert "What this does not show" in first
    assert "Taglines are marketing, not capability" in first


def test_every_family_appears_in_the_report_once():
    atlas = build(seed=SEED)
    text = markdown(atlas)
    for family in atlas.families:
        assert f"| {family.label} | {family.n} |" in text


def test_the_published_report_matches_a_fresh_run():
    published = (ROOT / "results" / "ATLAS.md").read_text(encoding="utf-8")
    assert published == markdown(build(seed=SEED))


def test_the_check_command_fails_when_the_report_is_stale(monkeypatch, tmp_path, capsys):
    stale = tmp_path / "ATLAS.md"
    stale.write_text("out of date\n", encoding="utf-8")
    from atlas import cli

    monkeypatch.setattr(cli, "REPORT", stale)
    # The message names the file relative to the repo; a temp path is not inside it.
    monkeypatch.setattr(Path, "relative_to", lambda self, other: self.name)
    assert main(["report", "--check"]) == 1
    assert "out of date" in capsys.readouterr().out


def test_the_json_command_emits_every_family(capsys):
    assert main(["json"]) == 0
    data = json.loads(capsys.readouterr().out)
    assert data["total"] == 424
    assert len(data["families"]) == len(load_vocabulary())
    assert 0 <= data["claim_gini"] <= 1
