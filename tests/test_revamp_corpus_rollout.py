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


def test_wording_pass_cannot_promote_an_unsupported_reference():
    from evidence_planner.revamp.corpus_qa_revision import repairable
    item = {'reference_valid': False, 'review': {'unambiguous': True, 'source_supported': False}}
    assert repairable(item) is False
    item['review']['source_supported'] = True
    assert repairable(item) is True
    item['reference_valid'] = True
    assert repairable(item) is False


def test_revision_preserves_numeric_oracle_and_rejects_table_number_questions():
    from evidence_planner.revamp.corpus_qa_revision import checked_revision
    original = {'id': 'p:numeric', 'reference_valid': False, 'task': {
        'kind': 'numerical', 'title': 'Research Paper', 'reference': qa.numerical_reference('max', facts())}}
    draft = qa.Draft(task_id='p:numeric', question='In Research Paper, which reported row has the maximum success percentage?',
                     answer='B and C, 0.2 percent.', quote='')
    review = {'unambiguous': True, 'source_supported': True}
    fixed = checked_revision(original, draft, review)
    assert fixed['reference_valid'] and fixed['reference'] == original['task']['reference']
    assert fixed['original_id'] == 'p:numeric'
    assert original['reference_valid'] is False
    draft.question = 'In Research Paper Table 1, what is the maximum success percentage?'
    assert checked_revision(original, draft, review)['reference_valid'] is False


def test_published_numerical_answer_uses_the_independent_reference_not_draft():
    from evidence_planner.revamp.corpus_qa_revision import reference_answer
    question = {'answer': 'A model guessed 900.', 'reference': qa.numerical_reference('sum', facts())}
    answer = reference_answer(question)
    assert '900' not in answer
    assert '0.5 percent' in answer and 'exact rational value 1/2' in answer


def test_annotation_recovery_preserves_failed_batch_and_resumes_without_new_calls(tmp_path, monkeypatch):
    import json

    from evidence_planner.revamp import corpus_qa_completion as completion

    task = {'task_id': 'p:text:0', 'kind': 'method', 'title': 'Study P',
            'source_text': 'The agent plans first and then executes.'}
    path = tmp_path / 'p.json'
    path.write_text(json.dumps({'paper_id': 'p', 'status': 'annotation_error', 'questions': [], 'tasks': [task]}))
    original = path.read_bytes()
    monkeypatch.setattr(completion, 'QA', tmp_path / 'qa')
    draft = qa.Draft(task_id=task['task_id'], question='In Study P, what happens before the agent executes?',
                     answer='The agent plans first.', quote='The agent plans first')
    review = qa.Review(task_id=task['task_id'], unambiguous=True, source_supported=True, explanation='Source-supported.')
    monkeypatch.setattr(completion, 'model', lambda schema, *args: (draft if schema is qa.Draft else review, {}))
    result = completion.recover_paper(path)
    assert result['status'] == 'recovered_once'
    assert result['questions'][0]['reference_valid'] is True
    assert path.read_bytes() == original
    monkeypatch.setattr(completion, 'model', lambda *args: pytest.fail('Do not retry saved recovery'))
    assert completion.recover_paper(path) == result
