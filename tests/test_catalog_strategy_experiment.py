from types import SimpleNamespace

from evidence_planner.revamp.catalog_retrieval import MAX_PAYLOAD_BYTES, CatalogIndex, size
from scripts.compare_catalog_strategies import StrategyIndex


def index():
    catalog = SimpleNamespace(papers={'a': {'short_name': 'Alpha'}, 'b': {'short_name': 'Beta'}},
                              attributes={}, attribute_states={}, columns={})
    return CatalogIndex(catalog, {
        'r1': {'paper': 'a', 'caption': 'Latency comparison', 'headers': ['Latency']},
        'r2': {'paper': 'a', 'caption': 'Continuation', 'headers': ['Latency'], 'continuation_of': 'r1'},
        'r3': {'paper': 'b', 'caption': 'Latency comparison', 'headers': ['Latency']},
        'r4': {'paper': 'a', 'caption': 'Unrelated experiment', 'headers': ['Cost']},
    })


class Classifier:
    calls = []
    def __init__(self, scores):
        self.probabilities = scores
        self.seen = []
    def score(self, question, entries):
        self.seen.extend(entries)
        return {rid: self.probabilities.get(rid, 0) for rid in entries}


def test_all_entry_variant_scores_every_entry_but_preserves_source_bounds_and_dependencies():
    classifier = Classifier({'r1': .9, 'r2': 0, 'r3': 1})
    strategy = StrategyIndex(index(), 'jev_all', classifier)
    payload, info = strategy.retrieve('Latency', ['a'])
    assert set(classifier.seen) == {'r1', 'r2', 'r3', 'r4'}
    assert set(payload['source_regions']) == {'r1', 'r2'}
    assert set(payload['papers']) == {'a'}
    assert not info['candidate_catalog_complete']
    assert size(payload) <= MAX_PAYLOAD_BYTES


def test_filtering_never_turns_rejected_entries_into_complete_catalog_coverage():
    classifier = Classifier({})
    payload, info = StrategyIndex(index(), 'current_then_jev', classifier).retrieve('Latency')
    assert not payload['source_regions']
    assert not info['candidate_catalog_complete']
    assert info['eligible_regions'] == 4 and info['omitted_regions'] == 4


def test_expansion_keeps_previously_offered_evidence():
    classifier = Classifier({})
    payload, info = StrategyIndex(index(), 'jev_all', classifier).retrieve(
        'Latency', ['a'], round_number=1, previous_regions=['r1'])
    assert set(payload['source_regions']) == {'r1', 'r2'}
    assert not info['candidate_catalog_complete']
