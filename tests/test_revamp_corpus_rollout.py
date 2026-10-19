from fractions import Fraction

import pytest

from evidence_planner.revamp import corpus_publication as publication
from evidence_planner.revamp import corpus_qa as qa
from evidence_planner.revamp.corpus_evaluation import numeric_diagnostics


def facts():
    return [{'id': 'm1', 'row': 'A', 'value': '0.1', 'unit': 'percent'},
            {'id': 'm2', 'row': 'B', 'value': '0.2', 'unit': 'percent'},
            {'id': 'm3', 'row': 'C', 'value': '0.2', 'unit': 'percent'}]


def test_independent_oracle_keeps_exact_repeating_mean_and_all_tied_winners():
    assert Fraction(qa.numerical_reference('mean', facts())['exact_fraction']) == Fraction(1, 6)
    assert qa.numerical_reference('max', facts())['selected_rows'] == ['B', 'C']
    assert qa.numerical_reference('sum', facts())['exact_fraction'] == '1/2'
    assert qa.numerical_reference('count', facts())['unit'] is None
    with pytest.raises(ValueError, match='Empty'):
        qa.numerical_reference('mean', [])


def test_matching_aggregate_value_does_not_hide_wrong_population():
    reference = qa.numerical_reference('sum', facts())
    result = {'result': {'analytical': {'groups': [{'value': '0.5', 'unit': 'percent',
               'member_ids': ['unrelated'], 'numerator': '1', 'denominator': '2', 'operation': 'sum'}]}}}
    check = numeric_diagnostics(reference, result)['groups'][0]
    assert check['value_equal'] and check['unit_equal']
    assert check['population_equal'] is False


def test_publication_refuses_missing_or_duplicate_regions_before_reading_inputs():
    with pytest.raises(ValueError, match='finish'):
        publication.assemble({'status': 'partial'})
    for outputs in [[{'region_id': 'a'}], [{'region_id': 'a'}, {'region_id': 'a'}]]:
        with pytest.raises(ValueError, match='coverage'):
            publication.assemble({'status': 'staged', 'new_regions': 2, 'outputs': outputs})


def test_publication_refuses_tampered_source_pack(tmp_path):
    path = tmp_path / 'source.json'
    path.write_text('{}')
    with pytest.raises(ValueError, match='Source pack changed'):
        publication.assemble({'status': 'staged', 'new_regions': 0, 'outputs': [],
                              'packs': [{'path': str(path), 'sha256': 'different'}]})


def test_unsupported_prose_quote_is_retained_but_not_approved(tmp_path, monkeypatch):
    monkeypatch.setattr(qa, 'QA', tmp_path)
    task = {'task_id': 'p:text:0', 'kind': 'method', 'source_text': 'The method plans before acting.'}
    monkeypatch.setattr(qa, 'source_tasks', lambda *args: [task])
    drafts = qa.Drafts(questions=[qa.Draft(task_id=task['task_id'], question='How does Method P choose its actions?',
                                         answer='It plans first.', quote='It invents facts.')])
    reviews = qa.Reviews(reviews=[qa.Review(task_id=task['task_id'], unambiguous=True,
                                           source_supported=True, explanation='approved by model')])
    monkeypatch.setattr(qa, 'model', lambda schema, *args: (drafts if schema is qa.Drafts else reviews, {}))
    saved = qa.annotate('p', [])
    assert len(saved['questions']) == 1
    assert saved['questions'][0]['reference_valid'] is False
    monkeypatch.setattr(qa, 'model', lambda *args: pytest.fail('Resume must not re-annotate'))
    assert qa.annotate('p', []) == saved


def test_publication_checks_actual_pdf_not_only_a_pack_hash(tmp_path):
    path = tmp_path / 'paper.pdf'
    path.write_bytes(b'original source')
    row = {'kind': 'paper', 'data': {'pdf_path': str(path), 'pdf_sha256': publication.sha(path)}}
    assert publication.source_bindings([row]) == {str(path): row['data']['pdf_sha256']}
    path.write_bytes(b'replaced source')
    with pytest.raises(ValueError, match='Pinned source file changed'):
        publication.source_bindings([row])


def test_region_count_cannot_be_satisfied_by_a_different_source(tmp_path):
    pack = tmp_path / 'pack.json'
    pack.write_text('{"paper":{"paper_id":"p"},"regions":[{"id":"p-table-0"}]}')
    with pytest.raises(ValueError, match='exactly the pinned'):
        publication.assemble({'status': 'staged', 'new_regions': 1,
            'outputs': [{'region_id': 'wrong-region'}],
            'packs': [{'path': str(pack), 'sha256': publication.sha(pack)}]})
