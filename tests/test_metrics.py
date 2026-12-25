"""Unit tests for alignment, unshared recall and the bootstrap."""

from phonint import phones
from phonint import recall
from phonint import stats


def test_align_folds_for_matching_but_returns_raw_symbols():
    realized, _ = phones.columns(["p", "t", "n"], ["p", "tʰ", "n"])
    assert realized[1] == "tʰ"


def test_fold_strips_length_and_keeps_aspiration():
    assert recall.fold("aː") == "a"
    assert recall.fold("tʰ") == "tʰ"
    assert recall.fold("ʀ") == "ʁ"


def test_unshared_sets_need_three_uses_and_none_in_the_partner():
    counts = {
        "en": {"ɹ": 3, "θ": 2, "a": 5},
        "fr": {"ʁ": 4, "a": 5},
    }
    sets = recall.unshared_sets(counts)
    assert sets["unshared"]["en"] == {"ɹ"}
    assert sets["unshared"]["fr"] == {"ʁ"}


def test_score_span_counts_partner_substitutions():
    gold = ["ɹ", "a", "ɹ", "a"]
    hyp = ["ʁ", "a", "ɹ", "a"]
    s = recall.score_span(gold, hyp, {"ɹ"}, {"ʁ", "a"}, {"ʁ"})
    assert s["lenient"] == 0.5
    assert s["outcomes"]["exact"] == 1
    assert s["outcomes"]["partner_sub"] == 1


def test_bootstrap_is_seeded_from_the_keys():
    pairs = [(f"k{i % 7}", (i * 37 % 11) / 10) for i in range(30)]
    assert stats.boot_ci(pairs) == (
        0.48333333333333334,
        0.3870967741935484,
        0.5827586206896552,
    )
    triples = [(f"k{i % 5}", (i * 13 % 7) / 7, 1 + (i % 3)) for i in range(20)]
    assert stats.boot_ratio(triples) == (
        0.22710622710622713,
        0.18928571428571425,
        0.27027027027027023,
    )
