"""One pre-evaluation wording repair for source-approved but malformed QA.

Original annotation files and invalid questions remain untouched. Unsupported
references are never promoted by rephrasing; engine predictions are unavailable.
"""

import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed

from evidence_planner.revamp.corpus_qa import DRAFT, QA, REVIEW, Drafts, Reviews, model
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

REVISED = QA / 'references-revised.json'


def reference_answer(question):
    reference = question['reference']
    if 'parts' in reference:
        return ' Separately: '.join(reference_answer(p) for p in reference['parts'])
    if 'exact_fraction' not in reference:
        return question['answer']
    rows = '; source rows: ' + ', '.join(reference['selected_rows']) if reference['selected_rows'] else ''
    return (f"{reference['operation']}: {reference['decimal_approximation']} {reference['unit'] or 'rows'} "
            f"(exact rational value {reference['exact_fraction']}; contributing count {reference['count']}){rows}.")


def repairable(question):
    review = question.get('review', {})
    return (not question['reference_valid'] and review.get('source_supported') is True
            and review.get('unambiguous') is True)


def checked_revision(original, draft, review):
    task = original['task']
    question_ok = (8 <= len(draft.question) <= 3800
        and not re.search(r'\b(?:table|figure|fig\.)\s*\d', draft.question, re.I)
        and task['title'].casefold() in draft.question.casefold())
    quote_ok = task['kind'] == 'numerical' or bool(draft.quote and draft.quote in task['source_text'])
    return original | draft.model_dump() | {
        'id': original['id'] + ':rephrased', 'original_id': original['id'], 'review': review,
        'reference_valid': bool(question_ok and quote_ok and review['unambiguous'] and review['source_supported']),
        'reference': task.get('reference') or {'answer': draft.answer, 'source_quote': draft.quote},
        'qualification': 'One source-only wording revision before inference; original invalid draft retained. Automatic development reference, not human gold.'}


def revise_paper(pid, originals):
    path = QA / 'revisions' / (pid + '.json')
    binding = {'originals': digest(originals), 'implementation': sha(__file__)}
    if path.exists():
        saved = read(path)
        if saved['bindings'] != binding:
            raise ValueError('Saved QA revision inputs changed')
        return saved
    calls, rows = [], []
    try:
        tasks = [q['task'] for q in originals]
        drafts, call = model(Drafts, DRAFT + '\nThis is ONE formatting repair of already source-approved drafts. '
            'Every question MUST include the offered paper TITLE verbatim once. Replace table/figure-number '
            'references with a meaningful experiment or method description from the offered source. '
            'Do not use phrases like Table 1, Figure 2, or according to Figure 3. '
            'Keep the same answer, scope and operation. For prose, copy one exact source substring as quote.',
            {'tasks': tasks, 'original_drafts': originals})
        calls.append(call)
        expected = sorted(t['task_id'] for t in tasks)
        if sorted(d.task_id for d in drafts.questions) != expected:
            raise ValueError('Wording repair omitted or duplicated tasks')
        reviews, call = model(Reviews, REVIEW + '\nA question without the offered paper title/name is ambiguous. '
            'Reject any changed operation, missing conditions or claim unsupported by the offered source.',
            {'tasks': tasks, 'drafts': drafts.model_dump()})
        calls.append(call)
        if sorted(r.task_id for r in reviews.reviews) != expected:
            raise ValueError('Wording repair review coverage changed')
        by_task = {q['task']['task_id']: q for q in originals}
        by_review = {r.task_id: r.model_dump() for r in reviews.reviews}
        rows = [checked_revision(by_task[d.task_id], d, by_review[d.task_id]) for d in drafts.questions]
        saved = {'paper_id': pid, 'bindings': binding, 'questions': rows, 'calls': calls, 'status': 'revised_once'}
    except Exception as error:
        saved = {'paper_id': pid, 'bindings': binding, 'questions': rows, 'calls': calls,
                 'status': 'revision_error', 'error_type': type(error).__name__, 'message': str(error)[:240]}
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, saved)
    return saved


def improve():
    source_path = QA / 'references.json'
    source = read(source_path)
    if REVISED.exists():
        saved = read(REVISED)
        if (saved['revision']['source_sha256'] != sha(source_path)
                or saved['revision']['implementation'] != sha(__file__)):
            raise ValueError('Frozen effective QA collection changed')
        return saved
    groups = defaultdict(list)
    for question in source['questions']:
        if repairable(question):
            groups[question['paper_ids'][0]].append(question)
    revisions = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        pending = [pool.submit(revise_paper, pid, rows) for pid, rows in sorted(groups.items())]
        for future in as_completed(pending):
            result = future.result()
            revisions.append(result)
            print(json.dumps({'phase': 'qa_wording', 'done': len(revisions), 'total': len(groups),
                              'paper_id': result['paper_id'], 'status': result['status']}), flush=True)
    questions = source['questions'] + [q for r in revisions for q in r['questions']]
    questions = [q | {'draft_answer': q['answer'], 'answer': reference_answer(q)}
                 if q['reference_valid'] and q['kind'] in {'numerical', 'multi_source'} else q for q in questions]
    paper_files = source['paper_files'] + [{'paper_id': r['paper_id'],
        'path': str(QA / 'revisions' / (r['paper_id'] + '.json')),
        'sha256': sha(QA / 'revisions' / (r['paper_id'] + '.json'))} for r in revisions]
    covered = {pid for q in questions if q['reference_valid'] for pid in q.get('paper_ids', [])}
    expected = {e['paper_id'] for e in source['paper_files']}
    result = source | {'questions': questions, 'paper_files': paper_files,
        'question_count': len(questions), 'reference_valid': sum(q['reference_valid'] for q in questions),
        'kind_counts': dict(Counter(q['kind'] for q in questions)),
        'revision': {'source_path': str(source_path), 'source_sha256': sha(source_path), 'implementation': sha(__file__),
            'policy': 'One wording-only repair for drafts already approved for source support and scope; no engine answers or QA scores.',
            'status_counts': dict(Counter(r['status'] for r in revisions)),
            'papers_without_valid_references': sorted(expected - covered),
            'original_invalid_questions_retained': sum(not q['reference_valid'] for q in source['questions']),
            'valid_rephrased_questions': sum(q['reference_valid'] for r in revisions for q in r['questions'])}}
    atomic_json(REVISED, result)
    atomic_json(QA / 'questions-effective.json', [{'id': q['id'], 'question': q['question']}
                                               for q in questions if q['reference_valid']])
    return result
