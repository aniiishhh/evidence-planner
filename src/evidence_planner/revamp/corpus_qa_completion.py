"""Recover annotation protocol failures once, without overwriting failed batches.

Single-question objects prevent a batch response from silently omitting tasks.
No engine predictions or scores enter this pre-evaluation recovery.
"""

import json
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed

from evidence_planner.revamp.corpus_qa import DRAFT, QA, REVIEW, Draft, Review, model
from evidence_planner.revamp.corpus_qa_revision import REVISED, reference_answer
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

FINAL = QA / 'references-final.json'


def recover_paper(path):
    original = read(path)
    binding = {'source_path': str(path), 'source_sha256': sha(path), 'implementation': sha(__file__)}
    target = QA / 'completions' / path.name
    if target.exists():
        saved = read(target)
        if saved['bindings'] != binding:
            raise ValueError('Saved annotation recovery inputs changed')
        return saved
    if original['status'] != 'annotation_error':
        raise ValueError('Only a failed annotation protocol may use recovery')
    questions, attempts = [], []
    for task in original['tasks']:
        calls = []
        try:
            draft, call = model(Draft, DRAFT + '\nGenerate exactly ONE Draft object for this one task. '
                'Return the exact offered task_id. Include the offered paper TITLE verbatim once in the question. '
                'Use experiment or method descriptions instead of table/figure numbers. Do not return a list.', task)
            calls.append(call)
            if draft.task_id != task['task_id']:
                raise ValueError('Single-question recovery changed its task identity')
            review, call = model(Review, REVIEW + '\nReturn exactly ONE Review object for this one task, '
                'using its exact task_id. Do not return a list.', {'task': task, 'draft': draft.model_dump()})
            calls.append(call)
            if review.task_id != task['task_id']:
                raise ValueError('Single-question review changed its task identity')
            question_ok = (8 <= len(draft.question) <= 3800
                and task['title'].casefold() in draft.question.casefold()
                and not re.search(r'\b(?:table|figure|fig\.)\s*\d', draft.question, re.I))
            quote_ok = task['kind'] == 'numerical' or bool(draft.quote and draft.quote in task['source_text'])
            row = draft.model_dump() | {'id': task['task_id'] + ':recovered', 'paper_ids': [original['paper_id']],
                'kind': task['kind'], 'task': task, 'review': review.model_dump(),
                'reference_valid': bool(question_ok and quote_ok and review.unambiguous and review.source_supported),
                'reference': task.get('reference') or {'answer': draft.answer, 'source_quote': draft.quote},
                'qualification': 'One source-only single-question recovery after a retained annotation protocol failure; automatic development reference, not human gold.'}
            if row['reference_valid'] and row['kind'] == 'numerical':
                row.update(draft_answer=row['answer'], answer=reference_answer(row))
            questions.append(row)
            attempts.append({'task_id': task['task_id'], 'status': 'checked', 'calls': calls})
        except Exception as error:
            attempts.append({'task_id': task['task_id'], 'status': 'recovery_error', 'calls': calls,
                             'error_type': type(error).__name__, 'message': str(error)[:240]})
    result = {'paper_id': original['paper_id'], 'bindings': binding, 'questions': questions, 'attempts': attempts,
              'status': 'recovered_once' if all(a['status'] == 'checked' for a in attempts) else 'incomplete_recovery'}
    target.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(target, result)
    return result


def complete():
    source_path = REVISED if REVISED.exists() else QA / 'references.json'
    source = read(source_path)
    if FINAL.exists():
        saved = read(FINAL)
        if saved['recovery']['source_sha256'] != sha(source_path) or saved['recovery']['implementation'] != sha(__file__):
            raise ValueError('Frozen final QA inputs changed')
        return saved
    failed = [p for p in sorted((QA / 'papers').glob('*.json')) if read(p)['status'] == 'annotation_error']
    recovered = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(recover_paper, p) for p in failed]
        for future in as_completed(pending):
            result = future.result()
            recovered.append(result)
            print(json.dumps({'phase': 'qa_recovery', 'done': len(recovered), 'total': len(failed),
                              'paper_id': result['paper_id'], 'status': result['status']}), flush=True)
    recovered.sort(key=lambda r: r['paper_id'])
    questions = source['questions'] + [q for p in recovered for q in p['questions']]
    expected = {p['paper_id'] for p in source['paper_files']}
    covered = {pid for q in questions if q['reference_valid'] for pid in q.get('paper_ids', [])}
    result = source | {'questions': questions, 'question_count': len(questions),
        'reference_valid': sum(q['reference_valid'] for q in questions),
        'kind_counts': dict(Counter(q['kind'] for q in questions)),
        'paper_files': source['paper_files'] + [{'paper_id': p['paper_id'],
            'path': str(QA / 'completions' / (p['paper_id']+'.json')),
            'sha256': sha(QA / 'completions' / (p['paper_id']+'.json'))} for p in recovered],
        'recovery': {'source_path': str(source_path), 'source_sha256': sha(source_path),
            'implementation': sha(__file__), 'statuses': dict(Counter(p['status'] for p in recovered)),
            'papers_without_valid_references': sorted(expected - covered),
            'policy': 'One source-only individual recovery for each task in a failed batch; original failures retained, no prediction/score-based retries.',
            'inputs_digest': digest([p['bindings'] for p in recovered])}}
    atomic_json(FINAL, result)
    atomic_json(QA / 'questions-final.json', [{'id': q['id'], 'question': q['question']}
                                           for q in questions if q['reference_valid']])
    return result
