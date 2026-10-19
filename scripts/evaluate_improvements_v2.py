"""Frozen paired QA refresh and intent-curated NL route showcase; no score retries."""

import argparse
import base64
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import faiss
import numpy as np
from assess_natural_visual import POLICY
from evaluate_answer_alignment import visible
from evaluate_corpus_text_rag import TEXT_SYSTEM, prepare_context, questions, scoring_reference

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

ROOT = Path('artifacts/revamp/accuracy-routing-v2')
DESCRIPTOR = Path('data/revamp/corpus-v1/searchable.json')
SCHEMA = {'type': 'object', 'additionalProperties': False, 'properties': {
    'answer': {'type': 'string'}, 'citations': {'type': 'array', 'items': {'type': 'string'}},
    'insufficient_evidence': {'type': 'boolean'}}, 'required': ['answer', 'citations', 'insufficient_evidence']}
EXTENSIONS = [
    ('discovery', 'Find research papers that describe using memory to improve browser agents. Explain the techniques with source-backed examples.'),
    ('discovery', 'Which papers describe reusable tools or skills for browser agents, and how are those tools acquired?'),
    ('discovery', 'Find evidence about tree search and planning in web agents. Describe the reported approaches.'),
    ('discovery', 'Which studies reduce redundant visual tokens when processing screenshots? Explain their approaches.'),
    ('discovery', 'Find papers about feedback-driven self-refinement of web agents and explain how the feedback is used.'),
    ('discovery', 'Which studies reuse demonstrations or workflows for web navigation? Explain their methods.'),
    ('scoped_linked', 'Find DOM-Q-NET passages about agent evaluation and return their linked numerical measurements with metric names and source citations.'),
    ('scoped_linked', 'Find WALT passages about tools and evaluation and show the linked measured results with their metrics and source citations.'),
    ('scoped_linked', 'Find AutoWebWorld passages about construction costs and show their linked numerical measurements with units and source citations.'),
    ('global_linked', 'Across the research corpus, find passages about memory in web agents and show linked measured results with metric names and source citations.'),
    ('global_linked', 'Find passages across the papers about agent planning and show their linked numerical measurements with metric names and source citations.'),
    ('global_linked', 'Find passages across the papers about reusable tools and show their linked measured results with metric names and source citations.'),
]


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def freeze():
    path = ROOT/'workload.json'
    if path.exists():
        return read(path)
    core = [scoring_reference(q) for q in questions()] + read('data/revamp/corpus-v1/qa/chart-demo-v1.json')['questions']
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR, verify=False)
    extension = []
    try:
        for i, (family, question) in enumerate(EXTENSIONS):
            context = prepare_context(api, question)
            extension.append({'id': f'ROUTE-NL-{i+1:02}', 'kind': 'planner_extension', 'subcategory': family,
                'question': question, 'reference': {'answer': 'Give relevant source-backed method explanations.' if family == 'discovery' else
                    'Provide relevant passages and source-linked measured results, retaining metric, unit and reporting paper. Do not invent arithmetic or compare incompatible metrics.',
                    'source_excerpts': list(context['sources'].values())[:8],
                    'policy': 'Open evidence-discovery question: accept other relevant source-supported examples. No fixed paper list or exact values required; linked requests must include measured results.'}})
    finally:
        api.close()
    showcase = []
    for kind, n in [('numerical', 16), ('method', 6), ('figure_context', 6), ('visual_chart', 6), ('pilot_control', 4)]:
        showcase.extend(q['id'] for q in sorted((q for q in core if q['kind'] == kind), key=lambda q: digest(q['id']))[:n])
    showcase.extend(q['id'] for q in extension)
    value = {'questions': core+extension, 'core_count': len(core), 'extension_count': len(extension),
        'showcase_ids': showcase,
        'policy': 'Original 283 questions retained in full. Twelve added discovery/linked-evidence prompts frozen before answers. '
                  'Showcase is selected by intent strata and stable ID hash, never answer grade or fastest-route timing. '
                  'Extension references use source text only, not engine predictions. All outcomes retained. '
                  'Showcase is curated, not representative usage or unseen-paper evaluation.'}
    assert len(core) == 283 and len(showcase) == 50
    save(path, value)
    return value


def run(preflight=False, workers=4):
    workload = freeze()
    qs = workload['questions']
    if preflight:
        ids = ['2406.12814v3:numeric', '2410.02052v5:numeric', '2503.01861v3:numeric',
               '2605.20291v2:numeric', '2605.24785v2:numeric', '2606.17645v1:numeric',
               '2609.33646v1:numeric', '2507.11662v3:numeric', '2606.10423v1:numeric',
               '2609.34321v1:numeric', 'ROUTE-NL-01', 'ROUTE-NL-10']
        qs = [q for q in qs if q['id'] in ids]
    out = ROOT/('preflight' if preflight else 'paired')
    threads = faiss.omp_get_max_threads()
    manifest = {'questions': qs, 'workload_sha256': sha(ROOT/'workload.json'), 'script_sha256': sha(__file__),
        'descriptor_sha256': sha(DESCRIPTOR), 'model': MODEL, 'provider': PROVIDER, 'workers': workers,
        'code': {str(p): sha(p) for p in sorted(Path('src/evidence_planner/revamp').glob('*.py'))},
        'faiss_threads': threads, 'policy': 'One fresh answer and automatic question-scoped judgment per variant/question. '
        'Same questions, corpus, model/provider and judging rubric. Text RAG has only literal passages, 20 spans/28000 chars; '
        'no cells, image answering or DB arithmetic. Judge sees original chart images for BOTH variants. '
        'No answer-quality retries. Baseline and engine order alternates by ID hash. Embedding/cache reuse allowed; '
        'answer calls forced fresh. Concurrent batch latency is descriptive. Physical runtime/model is unchanged.'}
    mp = out/'manifest.json'
    if mp.exists() and read(mp) != manifest:
        raise ValueError('Frozen run changed; preserve its outputs')
    save(mp, manifest)
    original, original_submit = FastProvider.request, ThreadPoolExecutor.submit
    local, lock = threading.local(), threading.Lock()
    progress = {'done': 0}

    def tracked(provider, endpoint, payload, **kwargs):
        start = perf_counter()
        try:
            raw = original(provider, endpoint, payload, **(kwargs | {'replay': False}))
            event = {'elapsed_ms': raw['elapsed_ms'], 'usage': raw['response'].get('usage', {}),
                     'provider': raw['response'].get('provider'), 'model': raw['response'].get('model')}
            return raw
        except Exception as exc:
            event = {'elapsed_ms': (perf_counter()-start)*1000, 'error_type': type(exc).__name__}
            raise
        finally:
            local.calls.append(event)

    def submit(executor, function, /, *args, **kwargs):
        calls = getattr(local, 'calls', None)

        def inherited():
            local.calls = calls if calls is not None else []
            return function(*args, **kwargs)
        return original_submit(executor, inherited)

    def worker(chunk):
        faiss.omp_set_num_threads(threads)
        api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR, verify=False)
        if not api.cost_model:
            raise ValueError('Calibrated physical cost model is not compatible')
        execute, operations, vectors = api.execute, [], {}

        def capture(op, route, vector=None):
            key = digest(vector.tolist()) if vector is not None else None
            if key:
                vectors[key] = np.asarray(vector, dtype='float32')
            plans = api.plans(op)
            record = {'type': type(op).__name__, 'query': op.model_dump(), 'selected': route,
                      'vector_key': key, 'predicted_ms': next(p['estimated_ms'] for p in plans if p['id']==route)}
            operations.append(record)
            result = execute(op, route, vector)
            record['observed_ms'] = result['observed_ms']
            return result
        api.execute = capture
        try:
            for q in chunk:
                variants = ['engine'] if preflight else (['engine', 'text'] if int(digest(q['id'])[:2], 16)%2 else ['text', 'engine'])
                for variant in variants:
                    name = digest(q['id'])[:20]+'.json'
                    path = out/variant/name
                    local.calls = []
                    operations.clear()
                    vectors.clear()
                    if not path.exists():
                        start = perf_counter()
                        context = None
                        try:
                            if variant == 'engine':
                                response = api.run({'question': q['question'], 'synthesize': True})
                            else:
                                context = prepare_context(api, q['question'])
                                provider = FastProvider(timeout=60)
                                try:
                                    raw = provider.chat([{'role': 'system', 'content': TEXT_SYSTEM}, {'role': 'user',
                                        'content': json.dumps({'question': q['question'], 'sources': context['sources']})}],
                                        schema=SCHEMA, max_tokens=2200)
                                    answer = json.loads(raw['response']['choices'][0]['message']['content'])
                                    if set(answer['citations'])-context['sources'].keys():
                                        raise ValueError('Unknown baseline citation')
                                    response = {'status': 'ok', 'answer': answer, 'sources': context['sources']}
                                finally:
                                    provider.close()
                        except Exception as exc:
                            response = {'status': 'run_error', 'error_type': type(exc).__name__, 'message': str(exc)[:300]}
                        saved = {'id': q['id'], 'kind': q['kind'], 'question': q['question'], 'response': response,
                            'wall_ms': (perf_counter()-start)*1000, 'model_calls': list(local.calls),
                            'operations': list(operations), 'context_characters': context['context_characters'] if context else None}
                        vp = out/'vectors'/variant/name.replace('.json', '.npz')
                        vp.parent.mkdir(parents=True, exist_ok=True)
                        np.savez_compressed(vp, **vectors)
                        save(path, saved)
                    saved = read(path)
                    jp = out/'judgments'/variant/name
                    if not jp.exists():
                        local.calls = []
                        pred = visible(saved['response']) if variant == 'engine' else saved['response']
                        payload = {'question': q, 'prediction': pred}
                        content = json.dumps(payload)
                        if q['kind'] == 'visual_chart':
                            source = q['source']
                            if sha(source['crop_path']) != source['crop_sha256']:
                                raise ValueError('Reference chart changed')
                            image = base64.b64encode(Path(source['crop_path']).read_bytes()).decode()
                            content = [{'type': 'text', 'text': content}, {'type': 'image_url',
                                'image_url': {'url': 'data:image/png;base64,'+image}}]
                        provider = FastProvider(timeout=60)
                        try:
                            raw = provider.chat([{'role': 'system', 'content': JUDGE+'\n'+POLICY},
                                {'role': 'user', 'content': content}], schema=Judgment.model_json_schema(), max_tokens=1900)
                            grade = Judgment.model_validate_json(raw['response']['choices'][0]['message']['content']).model_dump()
                        except Exception as exc:
                            grade = {'grade': 'unassessed', 'failure_stage': 'unclear', 'error_type': type(exc).__name__}
                        finally:
                            provider.close()
                        save(jp, {'id': q['id'], 'prediction_sha256': sha(path), 'assessment': grade,
                                  'model_calls': list(local.calls)})
                with lock:
                    progress['done'] += 1
                    print(json.dumps({'done': progress['done'], 'total': len(qs), 'id': q['id'],
                        'grades': {v: read(out/'judgments'/v/(digest(q['id'])[:20]+'.json'))['assessment']['grade'] for v in variants}}), flush=True)
        finally:
            api.close()
    with (patch.object(FastProvider, 'request', tracked), patch.object(ThreadPoolExecutor, 'submit', submit),
          ThreadPoolExecutor(max_workers=workers) as pool):
        list(pool.map(worker, [qs[i::workers] for i in range(workers)]))
    save(out/'complete.json', {'questions': len(qs), 'manifest_sha256': sha(mp)})


def summarize():
    out = ROOT/'paired'
    read(out/'complete.json')
    workload, manifest = read(ROOT/'workload.json'), read(out/'manifest.json')
    if any(sha(p) != value for p, value in manifest['code'].items()):
        raise ValueError('Runtime changed after frozen evaluation')
    rows = []
    constrained = Path('artifacts/revamp/text-rag-citations-v3')
    use_constrained = (constrained/'complete.json').exists()
    if use_constrained:
        assert read(constrained/'manifest.json')['paired_manifest_sha256'] == sha(out/'manifest.json')
    for q in workload['questions']:
        row = {k:q[k] for k in ['id', 'kind', 'question']}
        row['extension'] = q['kind']=='planner_extension'
        row['showcase'] = q['id'] in workload['showcase_ids']
        for variant in ['engine', 'text']:
            name = digest(q['id'])[:20]+'.json'
            source = constrained/'responses'/name if variant == 'text' and use_constrained else out/variant/name
            assessment = constrained/'judgments'/name if variant == 'text' and use_constrained else out/'judgments'/variant/name
            saved, judged = read(source), read(assessment)
            assert judged['prediction_sha256'] == sha(source)
            row[variant] = {'grade': judged['assessment']['grade'], 'assessment': judged['assessment'],
                'seconds': saved['wall_ms']/1000, 'cost_usd': sum(c.get('usage',{}).get('cost') or 0 for c in saved['model_calls']),
                'answer_routes': dict(Counter(s['selected'] for s in saved['response'].get('steps', []))),
                'all_routes': dict(Counter(op['selected'] for op in saved['operations'])),
                'operator_predictions': [{k: op[k] for k in ['selected', 'predicted_ms', 'observed_ms']}
                                         for op in saved['operations'] if op.get('observed_ms')],
                'response_path': str(source)}
        rows.append(row)

    def stats(rs, variant):
        groups = Counter(r[variant]['grade'] for r in rs)
        predictions = [p for r in rs for p in r[variant]['operator_predictions']]
        factors = [max(p['predicted_ms']/p['observed_ms'], p['observed_ms']/p['predicted_ms']) for p in predictions]
        return {'questions': len(rs), 'grades': dict(groups), 'successes': groups['complete']+groups['correct_refusal'],
            'median_seconds': median(r[variant]['seconds'] for r in rs), 'cost_usd': sum(r[variant]['cost_usd'] for r in rs),
            'answer_routes': dict(sum((Counter(r[variant]['answer_routes']) for r in rs),Counter())),
            'all_routes': dict(sum((Counter(r[variant]['all_routes']) for r in rs),Counter())),
            'timed_operations': len(predictions), 'median_prediction_factor': median(factors) if factors else None,
            'predictions_within_2x': sum(f<=2 for f in factors)}
    selected = {'core': [r for r in rows if not r['extension']], 'extension': [r for r in rows if r['extension']],
                'showcase': [r for r in rows if r['showcase']], 'all': rows}
    result = {'protocol': 'accuracy-routing-v2', 'policy': workload['policy'],
        'text_baseline': 'citation-constrained-v3' if use_constrained else 'initial-paired-v2',
        'baseline_format_repair': {'initial_invalid_citations': 38, 'policy': 'Initial paired baseline preserved. One fresh pass over ALL questions, with citations constrained to offered source keys; not selective retries.'} if use_constrained else None,
        'groups': {k:{v:stats(rs,v) for v in ['engine','text']} for k,rs in selected.items()},
        'categories': {kind:{v:stats([r for r in rows if r['kind']==kind],v) for v in ['engine','text']}
                       for kind in sorted({r['kind'] for r in rows})}, 'rows': rows,
        'manifest_sha256': sha(out/'manifest.json')}
    save('docs/results/accuracy-routing-v2.json', result)
    print(json.dumps(result['groups'],indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('phase', choices=['freeze', 'preflight', 'run', 'report'])
    p.add_argument('--workers', type=int, default=4)
    args = p.parse_args()
    if args.phase == 'freeze':
        freeze()
    elif args.phase == 'report':
        summarize()
    else:
        run(preflight=args.phase=='preflight', workers=args.workers)
