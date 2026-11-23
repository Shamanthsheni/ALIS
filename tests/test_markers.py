"""Case markers: negation handling, and the honesty of the measured stats."""
import json
import pathlib

import pytest

from alis.markers import MARKERS, NEGATION, Marker, Side

STATS = pathlib.Path(__file__).resolve().parents[1] / "data" / "corpus" / "marker_stats.json"


# ------------------------------------------------------------------- negation

@pytest.mark.parametrize("text", [
    "The petitioner has no criminal antecedents.",
    "There are no criminal antecedents against the petitioner.",
    "The petitioner does not have any criminal antecedents.",
    "Nothing to show that the accused have criminal antecedents.",
])
def test_negated_mentions_do_not_count_as_present(text):
    """89 of 117 corpus mentions were negated; counting them inverted the result."""
    assert not MARKERS["antecedents"].present(text)


@pytest.mark.parametrize("text", [
    "The petitioner is a person with criminal antecedents.",
    "Three other cases are registered against the accused.",
])
def test_unnegated_mentions_count_as_present(text):
    assert MARKERS["antecedents"].present(text)


def test_negation_window_does_not_reach_across_a_sentence_boundary():
    """A 'no' in a previous sentence must not negate this one."""
    t = ("There is no dispute about the payment. The accused has criminal "
         "antecedents in two matters.")
    assert MARKERS["antecedents"].present(t)


def test_negative_phrase_markers_are_not_double_negated():
    """'no dishonest intention' IS the marker; negation must not cancel it."""
    m = MARKERS["no_inception_intent"]
    assert m.negative_phrase
    assert m.present("There was no dishonest intention at the inception.")


def test_hits_report_offsets_so_a_quote_can_be_located():
    hits = MARKERS["civil_dispute"].present, MARKERS["civil_dispute"].hits(
        "The matter is purely civil in nature and a breach of contract.")
    assert hits[1]
    off, text = hits[1][0]
    assert off >= 0 and text


# ----------------------------------------------------------------- the schema

def test_every_marker_declares_a_side():
    for key, m in MARKERS.items():
        assert isinstance(m, Marker)
        assert m.side in (Side.ACCUSED, Side.PROSECUTION), key


def test_disposal_artefacts_are_flagged_circular():
    """Markers that track how the order is written, not the case's merits."""
    for key in ("settlement", "no_objection", "amount_repaid", "disputed_questions"):
        assert MARKERS[key].circular, f"{key} should be flagged circular"


def test_substantive_markers_are_not_flagged_circular():
    for key in ("civil_dispute", "documentary_evidence", "multiple_victims",
                "forgery_alleged", "omnibus_allegation"):
        assert not MARKERS[key].circular, key


# --------------------------------------------------------- measured statistics

@pytest.mark.skipif(not STATS.exists(),
                    reason="run scripts/measure_markers.py first")
class TestMeasuredStats:
    @pytest.fixture(scope="class")
    @classmethod
    def stats(cls):
        return json.load(open(STATS))

    def test_strata_are_separated_and_differ_materially(self, stats):
        """Pooling settlement and contested cases would mislead a lawyer."""
        s, m = stats["strata"]["settlement"], stats["strata"]["merits"]
        assert s["n"] > 0 and m["n"] > 0
        assert s["allow_rate"] - m["allow_rate"] > 0.25, (
            "the strata should differ enough to matter; if they converge, the "
            "stratification claim in the docs needs revisiting")

    def test_pooled_rate_lies_between_the_strata(self, stats):
        pooled = stats["overall_allow_rate"]
        lo = stats["strata"]["merits"]["allow_rate"]
        hi = stats["strata"]["settlement"]["allow_rate"]
        assert lo < pooled < hi

    def test_scoreable_markers_are_significant_and_non_circular(self, stats):
        rows = {r["key"]: r for r in stats["merits_stratum"]}
        for key in stats["scoreable_in_merits"]:
            r = rows[key]
            assert r["p_value"] < 0.05, key
            assert not r["circular"], key
            assert not MARKERS[key].circular, key

    def test_no_circular_marker_is_ever_scoreable(self, stats):
        circular = {k for k, m in MARKERS.items() if m.circular}
        assert not (set(stats["scoreable_in_merits"]) & circular)

    def test_confidence_intervals_bracket_the_point_estimate(self, stats):
        for bucket in ("all_cases", "merits_stratum"):
            for r in stats[bucket]:
                assert r["ci_low"] <= r["allow_rate_present"] <= r["ci_high"], r["key"]

    def test_cells_are_large_enough_to_report(self, stats):
        for bucket in ("all_cases", "merits_stratum"):
            for r in stats[bucket]:
                assert r["n_present"] >= 25 and r["n_absent"] >= 25, r["key"]

    def test_delta_matches_the_two_reported_rates(self, stats):
        # delta is computed before rounding, so two values each rounded to
        # 4dp can legitimately differ from it by up to 1e-4 apiece.
        for bucket in ("all_cases", "merits_stratum"):
            for r in stats[bucket]:
                expected = r["allow_rate_present"] - r["allow_rate_absent"]
                assert abs(r["delta"] - expected) < 2.1e-4, r["key"]
