"""One passage-only DeepSeek baseline on the frozen 257 questions; no answer tuning."""

import importlib.util
import json
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import numpy as np

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment, pilot_controls
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

OUT = Path('artifacts/revamp/corpus-text-rag-v1')
DESCRIPTOR = 'data/revamp/corpus-v1/searchable.json'
ORIGINAL = Path('artifacts/revamp/corpus-v1/evaluation')


def questions():
    source = read('data/revamp/corpus-v1/qa/references-final.json')
    return [deepcopy(q) for q in source['questions'] if q['reference_valid']] + pilot_controls()


def scoring_reference(q):
    result = deepcopy(q)
    errata = read('data/revamp/corpus-v1/qa/reference-errata.json')['errata']
    for item in errata:
        if item['id'] != q['id']:
            continue
        result['reference'].update(exact_fraction=item['corrected_fraction'],
            decimal_approximation=item['corrected_decimal'], count=item['contributing_count'],
            operands=item['source_operands'])
        result['answer'] = item['corrected_decimal'] + ' ' + item['unit']
        result.pop('draft_answer', None)
        result['scoring_erratum'] = item['reason']
    return result


def main():
    spec = importlib.util.spec_from_file_location('historical_text_baseline', 'scripts/finish_quality_assessment.py')
    baseline = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(baseline)
    qs = questions()
    manifest = {'protocol': 'corpus-text-rag-v1', 'generation': read(DESCRIPTOR)['generation_id'],
        'questions': [{'id': q['id'], 'question': q['question']} for q in qs],
        'model': MODEL, 'provider': PROVIDER,
        'bindings': {p: sha(p) for p in [__file__, 'scripts/finish_quality_assessment.py',
            'data/revamp/corpus-v1/qa/references-final.json', 'data/revamp/corpus-v1/qa/reference-errata.json',
            str(ORIGINAL/'manifest.json'), DESCRIPTOR]},
        'policy': ['One fresh passage-only answer and one automatic assessment; save every failure; no score retries.',
            'Same frozen natural-language questions and corpus; references never enter answering or retrieval.',
            'Global lexical/exact-vector fusion, 20 spans, 28000 characters, one DeepSeek answering call.',
            'No structured cells, generated visual descriptions, image calls, compiler or database arithmetic.',
            'Existing compatible query embeddings may replay; answer calls must be fresh.',
            'Compare with preserved full-engine responses, including the separate verified reference erratum.',
            'Automatic development judging; not human gold. Separate runs, not controlled paired latency.']}
    OUT.mkdir(parents=True, exist_ok=True)
    if (OUT/'manifest.json').exists() and read(OUT/'manifest.json') != manifest:
        raise ValueError('Baseline bindings changed; preserve the existing run')
    atomic_json(OUT/'manifest.json', manifest)
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    # Multiple provider calls can run concurrently, but shared source/FAISS retrieval is serialized.
    retrieval_lock = threading.Lock()
    local = threading.local()
    original_request = FastProvider.request

    def tracked(provider, endpoint, payload, **kwargs):
        start = perf_counter()
        try:
            raw = original_request(provider, endpoint, payload, **(kwargs | {'replay': False}))
        except Exception as exc:
            local.calls.append({'elapsed_ms': (perf_counter()-start)*1000, 'error_type': type(exc).__name__})
            raise
        local.calls.append({'elapsed_ms': raw['elapsed_ms'], 'usage': raw['response'].get('usage', {}),
                            'model': raw['response'].get('model'), 'provider': raw['response'].get('provider'),
                            'replayed': raw['replayed']})
        return raw

    # Only retrieval takes the shared lock, rather than holding it during network inference.
    # Existing baseline does retrieval before opening its answering provider. Wrap that provider's
    # construction to release the lock, preserving its exact retrieval/answer implementation.
    original_provider = baseline.FastProvider

    def answering_provider(*args, **kwargs):
        retrieval_lock.release()
        local.retrieval_released = True
        return original_provider(*args, **kwargs)

    baseline.FastProvider = answering_provider

    def case(q):
        name = q['id'].replace(':', '_')+'.json'
        path = OUT/'responses'/name
        local.calls = []
        if path.exists():
            saved = read(path)
            if saved['question'] != q['question']:
                raise ValueError('Frozen question changed')
        else:
            retrieval_lock.acquire()
            local.retrieval_released = False
            started = perf_counter()
            try:
                response = baseline.text_baseline(api, q['question'])
            except Exception as exc:
                response = {'status': 'run_error', 'error_type': type(exc).__name__, 'message': str(exc)[:300]}
            finally:
                if not local.retrieval_released:
                    retrieval_lock.release()
            saved = {'id': q['id'], 'question': q['question'], 'kind': q['kind'], 'response': response,
                     'wall_ms': (perf_counter()-started)*1000, 'model_calls': local.calls.copy()}
            atomic_json(path, saved)
        grade_path = OUT/'judgments'/name
        reference = scoring_reference(q)
        identity = digest([saved, reference])
        if grade_path.exists():
            if read(grade_path)['input_identity'] != identity:
                raise ValueError('Assessment inputs changed')
        else:
            provider = FastProvider(timeout=120)
            before = len(local.calls)
            try:
                raw = provider.chat([{'role': 'system', 'content': JUDGE},
                    {'role': 'user', 'content': json.dumps({'question': reference, 'prediction': saved['response']})}],
                    schema=Judgment.model_json_schema(), max_tokens=2200)
                if raw['response']['choices'][0].get('finish_reason') != 'stop':
                    raise ValueError('Incomplete baseline assessment')
                judgment = Judgment.model_validate_json(raw['response']['choices'][0]['message']['content'])
                grade = judgment.model_dump()
            except Exception as exc:
                grade = {'grade': 'unassessed', 'failure_stage': 'reference', 'error_type': type(exc).__name__}
            finally:
                provider.close()
            atomic_json(grade_path, {'input_identity': identity, **grade, 'model_calls': local.calls[before:]})
        return {'id': q['id'], 'grade': read(grade_path)['grade'], 'seconds': round(saved['wall_ms']/1000, 2)}

    try:
        with patch.object(FastProvider, 'request', tracked), ThreadPoolExecutor(max_workers=4) as pool:
            futures = [pool.submit(case, q) for q in qs]
            for i, future in enumerate(as_completed(futures)):
                result = future.result()
                if i % 10 == 0 or i+1==len(qs):
                    print(json.dumps({'done': i+1, 'total': len(qs), **result}), flush=True)
    finally:
        api.close()
    summarize(qs, manifest)


def summarize(qs, manifest):
    rows = []
    for q in qs:
        name = q['id'].replace(':', '_')+'.json'
        text, grade = read(OUT/'responses'/name), read(OUT/'judgments'/name)
        full = read(ORIGINAL/'responses'/name)
        full_grade = read(ORIGINAL/'judgments'/name)['grade']
        if q['id']=='2406.14596v6:numeric':
            full_grade='complete'  # Verified, separate reference erratum; raw files remain unchanged.
        rows.append({'id': q['id'], 'kind': q['kind'], 'text_grade': grade['grade'], 'full_grade': full_grade,
                     'text_seconds': text['wall_ms']/1000, 'full_seconds': full['wall_ms']/1000,
                     'response_sha256': sha(OUT/'responses'/name), 'judgment_sha256': sha(OUT/'judgments'/name),
                     'text_calls': text['model_calls'], 'full_calls': full['model_calls']})
    groups = {}
    for name, selected in [('new', [r for r in rows if r['kind']!='pilot_control']),
                           ('pilot', [r for r in rows if r['kind']=='pilot_control']), ('all', rows)]:
        groups[name] = {}
        for variant in ('full', 'text'):
            counts = Counter(r[variant+'_grade'] for r in selected)
            calls = [c for r in selected for c in r[variant+'_calls']]
            groups[name][variant] = {'questions': len(selected), 'grades': dict(counts),
                'strict_successes': counts['complete']+counts['correct_refusal'],
                'median_seconds': median(r[variant+'_seconds'] for r in selected),
                'p95_seconds': float(np.percentile([r[variant+'_seconds'] for r in selected],95)),
                'reported_answering_cost_usd': sum(c.get('usage', {}).get('cost', 0) or 0 for c in calls),
                'calls_without_reported_cost': sum(c.get('usage', {}).get('cost') is None for c in calls),
                'answering_calls': len(calls)}
    categories = defaultdict(dict)
    for kind in sorted({r['kind'] for r in rows}):
        selected = [r for r in rows if r['kind']==kind]
        for variant in ('full', 'text'):
            c = Counter(r[variant+'_grade'] for r in selected)
            categories[kind][variant] = {'questions': len(selected), 'successes': c['complete']+c['correct_refusal'],
                                         'grades': dict(c)}
    report = {'protocol': manifest['protocol'], 'policy': manifest['policy'], 'groups': groups,
              'categories': dict(categories), 'cases': rows}
    atomic_json(OUT/'report.json', report)
    atomic_json('docs/results/corpus-text-rag-v1.json', report)
    print(json.dumps(groups, indent=2), flush=True)


if __name__ == '__main__':
    main()
