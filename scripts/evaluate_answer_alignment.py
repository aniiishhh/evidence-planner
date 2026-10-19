"""One frozen regression pass: same questions, previous/current engine, fresh text RAG."""

import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import evaluate_visual_evidence as visual
from assess_natural_visual import POLICY
from evaluate_corpus_text_rag import TEXT_SYSTEM, prepare_context, scoring_reference
from finish_quality_assessment import BASELINE_SCHEMA
from pydantic import BaseModel, ConfigDict

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha

OUT = Path('artifacts/revamp/answer-alignment-v1')
RESULTS = Path('docs/results/answer-alignment-v1')
WORKLOAD = Path('data/revamp/corpus-v1/qa/answer-alignment-v1.json')


class Grades(BaseModel):
    model_config = ConfigDict(extra='forbid')
    A: Judgment
    B: Judgment
    C: Judgment


def freeze():
    if WORKLOAD.exists():
        return read(WORKLOAD)
    corpus = {q['id']: q for q in read('data/revamp/corpus-v1/qa/references-final.json')['questions']}
    old = read('docs/results/corpus-text-rag-v2.json')['cases']
    targeted = ['2210.03945v2:text:1', '2305.16653v1:text:1', '2406.12814v3:text:1',
        '2504.07079v1:text:1:rephrased', '2605.24785v2:text:0', '2605.24786v1:text:0',
        '2311.18751v3:text:0:rephrased']
    controls = []
    for kind, count in [('method', 4), ('figure_context', 3), ('numerical', 4)]:
        pool = sorted([r['id'] for r in old if r['kind'] == kind and r['full_grade'] == 'complete'
                       and r['id'] != '2406.14596v6:numeric'], key=digest)
        controls.extend(pool[:count])
    rows = []
    for q in read('data/revamp/corpus-v1/qa/visual-chart-v2.json')['questions']:
        rows.append(q | {'selection': 'entire frozen natural visual set', 'previous_path':
            f"artifacts/revamp/visual-evidence-v2/engine/{q['id']}.json"})
    for qid in targeted + controls:
        q = scoring_reference(corpus[qid])
        rows.append(q | {'selection': 'previous failure' if qid in targeted else 'previous success control',
            'previous_path': 'artifacts/revamp/corpus-v1/evaluation/responses/' + qid.replace(':', '_') + '.json'})
    for q in rows:
        q['previous_sha256'] = sha(q['previous_path'])
    value = {'protocol': 'answer-alignment-v1', 'questions': rows,
        'policy': 'All 26 unchanged natural visual questions; 4 method failures +4 successes, 3 caption failures +3 successes, 4 numerical successes. Controls selected by stable hash before inference. Targeted regression workload, not a representative corpus-wide accuracy estimate. One fresh answer per system; no score-based retries. Previous predictions reassessed under the same question-scoped rubric, anonymously alongside current engine and text RAG.'}
    visual.save(WORKLOAD, value)
    return value


def visible(pred, *, sources=None):
    answer = pred.get('answer') or {}
    if 'sentences' in answer:
        cited = {c for s in answer['sentences'] for c in s.get('citations', [])}
        answer = answer | {'sources': {c: v for c, v in answer.get('sources', {}).items() if c in cited}}
    elif sources is not None:
        answer = answer | {'cited_evidence': {c: sources[c] for c in answer.get('citations', []) if c in sources}}
    return {'status': pred.get('status'), 'message': pred.get('message'), 'answer': answer}


def evaluate():
    workload = read(WORKLOAD)
    manifest = {'questions_sha256': sha(WORKLOAD), 'script_sha256': sha(__file__),
        'generation': read(visual.DESCRIPTOR)['generation_id'], 'model': MODEL, 'provider': PROVIDER,
        'code': {str(p): sha(p) for p in sorted(Path('src/evidence_planner/revamp').glob('*.py'))}}
    path = OUT / 'manifest.json'
    if path.exists() and read(path) != manifest:
        raise ValueError('Frozen run bindings changed')
    visual.save(path, manifest)
    api = EvidenceAPI(Path.cwd(), descriptor_path=visual.DESCRIPTOR)
    if not api.cost_model:
        raise ValueError('Existing physical cost estimator must remain active')
    original, local, lock = FastProvider.request, threading.local(), threading.Lock()
    engine_calls = None

    def tracked(provider, endpoint, payload, **kwargs):
        started = perf_counter()
        try:
            raw = original(provider, endpoint, payload, **(kwargs | {'replay': False}))
            event = {'usage': raw['response'].get('usage', {}), 'elapsed_ms': raw['elapsed_ms']}
            return raw
        except Exception as exc:
            event = {'error_type': type(exc).__name__, 'elapsed_ms': (perf_counter()-started)*1000}
            raise
        finally:
            visual.record_call(local, engine_calls, lock, event)

    try:
        with patch.object(FastProvider, 'request', tracked):
            for i, q in enumerate(workload['questions']):
                name = digest(q['id'])[:20] + '.json'
                target = OUT / 'engine' / name
                if not target.exists():
                    engine_calls = []
                    start = perf_counter()
                    try:
                        response = api.run({'question': q['question'], 'synthesize': True})
                    except Exception as exc:
                        response = {'status': 'run_error', 'error_type': type(exc).__name__, 'message': str(exc)[:300]}
                    visual.save(target, {'id': q['id'], 'response': response, 'model_calls': engine_calls,
                                         'wall_ms': (perf_counter()-start)*1000})
                    engine_calls = None
                    print(json.dumps({'engine': i+1, 'total': len(workload['questions']), 'id': q['id'],
                                      'status': response.get('status')}), flush=True)
                path = OUT / 'contexts' / name
                if not path.exists():
                    visual.save(path, prepare_context(api, q['question']))

            def baseline_and_assess(q):
                local.calls = []
                name = digest(q['id'])[:20] + '.json'
                ctx = read(OUT / 'contexts' / name)
                path = OUT / 'text' / name
                if not path.exists():
                    provider = FastProvider(timeout=45)
                    start = perf_counter()
                    try:
                        raw = provider.chat([{'role': 'system', 'content': TEXT_SYSTEM}, {'role': 'user',
                            'content': json.dumps({'question': q['question'], 'sources': ctx['sources']})}],
                            schema=BASELINE_SCHEMA, max_tokens=1800)
                        answer = json.loads(raw['response']['choices'][0]['message']['content'])
                        if set(answer['citations']) - ctx['sources'].keys():
                            raise ValueError('Unknown source citation')
                        response = {'status': 'ok', 'answer': answer}
                    except Exception as exc:
                        response = {'status': 'run_error', 'error_type': type(exc).__name__}
                    finally:
                        provider.close()
                    visual.save(path, {'id': q['id'], 'response': response, 'model_calls': local.calls.copy(),
                                       'wall_ms': (perf_counter()-start)*1000 + ctx['retrieval_ms']})
                path = OUT / 'judgments' / name
                if path.exists():
                    return
                if sha(q['previous_path']) != q['previous_sha256']:
                    raise ValueError('Previous prediction changed')
                predictions = {'previous': visible(read(q['previous_path'])['response']),
                    'current': visible(read(OUT / 'engine' / name)['response']),
                    'text': visible(read(OUT / 'text' / name)['response'], sources=ctx['sources'])}
                order = sorted(predictions, key=lambda v: digest([q['id'], v]))
                mapping = dict(zip(('A', 'B', 'C'), order, strict=True))
                payload = {'question': q['question'], 'reference': q['reference'],
                           'predictions': {letter: predictions[v] for letter, v in mapping.items()}}
                instruction = JUDGE + '\n' + POLICY + ('\nAssess A, B and C independently with the SAME rubric. '
                    'Their identities/order are blinded. Do not reward one system relative to another. '
                    'Only final answer sentences count; unused support records are not an answer. '
                    'For exact-operation questions check the requested result, metric, population and units. '
                    'For qualitative questions do not require supplemental reference numbers.')
                try:
                    content = visual.image_message(q['source'], payload) if q['kind'] == 'visual_chart' else json.dumps(payload)
                    grades = visual.call(instruction, content, Grades)
                    result = {v: grades[letter] for letter, v in mapping.items()}
                except Exception as exc:
                    result = {v: {'grade': 'unassessed', 'error_type': type(exc).__name__} for v in predictions}
                visual.save(path, {'id': q['id'], 'mapping': mapping, 'grades': result})
                print(json.dumps({'judged': q['id'], 'grades': {v: g['grade'] for v, g in result.items()}}), flush=True)

            with ThreadPoolExecutor(max_workers=4) as pool:
                list(pool.map(baseline_and_assess, workload['questions']))
    finally:
        api.close()
    report()


def report():
    workload = read(WORKLOAD)
    rows, routes = [], Counter()
    for q in workload['questions']:
        name = digest(q['id'])[:20] + '.json'
        current = read(OUT / 'engine' / name)
        grades = read(OUT / 'judgments' / name)['grades']
        response = current['response']
        routes.update(t['selected'] for t in response.get('steps', []))
        row = {'id': q['id'], 'kind': q['kind'], 'selection': q['selection'], 'question': q['question'],
            'grades': {v: g['grade'] for v, g in grades.items()}, 'assessment': grades,
            'current_status': response.get('status'), 'message': response.get('message'),
            'chart_status': response.get('resolution', {}).get('chart_reading', {}).get('status'),
            'seconds': current['wall_ms']/1000}
        rows.append(row)
    result = {'protocol': OUT.name, 'policy': workload['policy'], 'model': MODEL, 'provider': PROVIDER,
        'questions': len(rows),
        'categories': {k: {v: dict(Counter(r['grades'][v] for r in rows if r['kind'] == k))
                           for v in ('previous', 'current', 'text')} for k in sorted({r['kind'] for r in rows})},
        'selected_routes': dict(routes), 'median_current_seconds': median(r['seconds'] for r in rows),
        'regressions': [r['id'] for r in rows if r['grades']['previous'] == 'complete' and r['grades']['current'] != 'complete'],
        'recovered': [r['id'] for r in rows if r['grades']['previous'] != 'complete' and r['grades']['current'] == 'complete'],
        'manifest_sha256': sha(OUT / 'manifest.json'), 'rows': rows}
    visual.save(RESULTS.with_suffix('.json'), result)
    lines = ['Answer alignment: one frozen pass', workload['policy'],
             'Automatic, blinded joint assessment; fallible development labels, not human gold.',
             'The chart slice is the full unchanged 26-question set; other categories are targeted regression checks.',
             json.dumps(result['categories'], indent=2), f"Routes: {dict(routes)}",
             f"Recovered: {result['recovered']}", f"Regressions: {result['regressions']}", '']
    lines.extend(f"{r['id']} {r['kind']} {r['grades']} | {r['question']}" for r in rows)
    RESULTS.with_suffix('.txt').write_text('\n'.join(lines)+'\n')
    print(json.dumps({k:v for k,v in result.items() if k != 'rows'}), flush=True)


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['freeze', 'evaluate', 'report'])
    parser.add_argument('--out', type=Path, default=OUT)
    parser.add_argument('--results', type=Path, default=RESULTS)
    args = parser.parse_args()
    OUT, RESULTS = args.out, args.results
    {'freeze': freeze, 'evaluate': evaluate, 'report': report}[args.action]()
