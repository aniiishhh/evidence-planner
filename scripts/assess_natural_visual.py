"""Correct the assessment scope once, retaining all predictions and original labels."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import evaluate_visual_evidence as bench

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.source_adapter import read, sha

OUT = Path('artifacts/revamp/visual-evidence-v2')
QA = Path('data/revamp/corpus-v1/qa/visual-chart-v2.json')
POLICY = ('Assess ONLY what the natural-language QUESTION asks. References may contain supplemental '
    'numeric anchors; those are NOT mandatory answer details unless the question explicitly requests values. '
    'A qualitative trend or a model ranking can be COMPLETE without percentages, endpoint coordinates, '
    'all intermediate values, or numerical gap sizes. Numeric settings mentioned in the question do not '
    'request every measured score. Do not add requirements from reference.required_facts. '
    'The final engine answer is ONLY answer.sentences[*].text; answer.sources are supporting evidence, '
    'never extra user-visible assertions. A rejected answer without sentences is unanswered, not wrong '
    'because an unused source/draft contains an incorrect assertion. A passage-only answer is answer.answer. '
    'Do not excuse actual reversed rankings, incorrect trends, mismatched benchmark scopes or unsupported '
    'claims. If the question is ambiguous across benchmarks and the reference assumes one unstated scope, '
    'flag reference_problem rather than imposing that hidden scope.')


def main():
    manifest = {'questions_sha256': sha(QA), 'script_sha256': sha(__file__),
        'policy': POLICY, 'original_judgments': str(OUT / 'judgments'),
        'note': 'One assessment correction applied to BOTH variants. No answer, question, reference, engine or estimator changes. Initial labels retained.'}
    target = OUT / 'question-scoped-assessment.json'
    if target.exists() and read(target) != manifest:
        raise ValueError('Assessment bindings changed')
    bench.save(target, manifest)

    def case(item):
        q, variant = item
        path = OUT / 'judgments-question-scoped' / variant / (q['id'] + '.json')
        if path.exists():
            return
        pred = read(OUT / variant / (q['id'] + '.json'))['response']
        answer = pred.get('answer') or {}
        payload = {'status': pred.get('status'), 'message': pred.get('message'), 'answer': answer}
        if variant == 'engine':
            cited = {c for s in answer.get('sentences', []) for c in s.get('citations', [])}
            payload['answer'] = answer | {'sources': {k: v for k, v in answer.get('sources', {}).items() if k in cited}}
        else:
            ctx = read(OUT / 'contexts' / (q['id'] + '.json'))
            payload['cited_evidence'] = {c: ctx['sources'][c] for c in answer.get('citations', []) if c in ctx['sources']}
        if variant == 'engine' and not answer.get('sentences'):
            value = {'grade': 'unanswered', 'failure_stage': 'unclear',
                     'explanation': 'No user-visible answer sentences were returned; unused source/draft assertions are not the final answer.'}
        else:
            try:
                value = bench.call(JUDGE + '\n' + POLICY, bench.image_message(q['source'], {
                    'question': q['question'], 'reference': q['reference'], 'prediction': payload}), Judgment)
            except Exception as exc:
                value = {'grade': 'unassessed', 'error_type': type(exc).__name__}
        bench.save(path, value)
        print(json.dumps({'assessed': q['id'], 'variant': variant, 'grade': value['grade']}), flush=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(case, [(q, v) for q in read(QA)['questions'] for v in ('engine', 'text')]))


if __name__ == '__main__':
    main()
