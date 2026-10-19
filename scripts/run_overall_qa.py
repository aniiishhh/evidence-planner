"""Fresh non-chart QA for the overall report; no tuning or score-based retries."""

import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import faiss
import numpy as np
from assess_natural_visual import POLICY
from evaluate_answer_alignment import visible
from evaluate_corpus_text_rag import questions, scoring_reference

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

OUT = Path('artifacts/revamp/overall-qa-v1')
DESCRIPTOR = Path('data/revamp/corpus-v1/searchable.json')
WORKERS = 3


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def main():
    qs = [scoring_reference(q) for q in questions()]
    faiss_threads = faiss.omp_get_max_threads()
    assert len(qs) == 257 and len({q['id'] for q in qs}) == 257
    manifest = {'protocol': OUT.name, 'model': MODEL, 'provider': PROVIDER,
        'descriptor_sha256': sha(DESCRIPTOR), 'questions': qs, 'script_sha256': sha(__file__),
        'code': {str(p): sha(p) for p in sorted(Path('src/evidence_planner/revamp').glob('*.py'))},
        'workers': WORKERS, 'faiss_threads': faiss_threads,
        'policy': 'One fresh production answer and automatic assessment per non-chart question. '
        'No source hints/references in answering, no answer-quality retries, all failures saved. '
        'A tracker-only thread propagation repair is documented in instrumentation-repair.json; '
        'only tracker-caused failures were archived and rerun. '
        'Three independent read-only API instances; concurrent batch latency is descriptive, not an isolated benchmark. '
        'Actual physical operations/vectors captured for offline auditing. No cost-model fitting or route overrides. '
        'Existing final 26 chart answers are reused only after checking all runtime code hashes.'}
    target = OUT/'manifest.json'
    if target.exists() and read(target) != manifest:
        raise ValueError('Frozen overall run changed; preserve it')
    save(target, manifest)
    chart = read('artifacts/revamp/curated-chart-v1/manifest.json')
    if chart['code'] != manifest['code']:
        raise ValueError('Existing chart run no longer matches production')
    verify_generation(read(DESCRIPTOR))
    original, local, output_lock = FastProvider.request, threading.local(), threading.Lock()
    progress = {'done': 0}

    def tracked(provider, endpoint, payload, **kwargs):
        started = perf_counter()
        try:
            raw = original(provider, endpoint, payload, **(kwargs | {'replay': False}))
            event = {'elapsed_ms': raw['elapsed_ms'], 'usage': raw['response'].get('usage', {}),
                'provider': raw['response'].get('provider'), 'model': raw['response'].get('model'),
                'replayed': raw['replayed']}
            return raw
        except Exception as exc:
            event = {'elapsed_ms': (perf_counter()-started)*1000, 'error_type': type(exc).__name__}
            raise
        finally:
            local.calls.append(event)

    original_submit = ThreadPoolExecutor.submit

    def submit(executor, function, /, *args, **kwargs):
        calls = getattr(local, 'calls', None)

        def inherited():
            local.calls = calls if calls is not None else []
            return function(*args, **kwargs)

        return original_submit(executor, inherited)

    def worker(chunk):
        faiss.omp_set_num_threads(faiss_threads)
        api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR, verify=False)
        if not api.cost_model:
            api.close()
            raise ValueError('Calibrated estimator did not load')
        execute, captured, vectors = api.execute, [], {}

        def capture(operation, route, vector=None):
            key = None
            if vector is not None:
                vector = np.asarray(vector, dtype='float32')
                key = digest(vector.tolist())
                vectors[key] = vector
            captured.append({'type': type(operation).__name__, 'query': operation.model_dump(),
                             'selected': route, 'vector_key': key})
            return execute(operation, route, vector)

        api.execute = capture
        try:
            for q in chunk:
                name = digest(q['id'])[:20]+'.json'
                path = OUT/'engine'/name
                local.calls = []
                if not path.exists():
                    captured.clear()
                    vectors.clear()
                    started = perf_counter()
                    try:
                        response = api.run({'question': q['question'], 'synthesize': True})
                    except Exception as exc:
                        response = {'status': 'run_error', 'error_type': type(exc).__name__,
                                    'message': str(exc)[:300]}
                    saved = {'id': q['id'], 'kind': q['kind'], 'question': q['question'],
                        'response': response, 'wall_ms': (perf_counter()-started)*1000,
                        'model_calls': list(local.calls), 'operations': list(captured)}
                    vector_path = OUT/'vectors'/name.replace('.json', '.npz')
                    vector_path.parent.mkdir(parents=True, exist_ok=True)
                    np.savez_compressed(vector_path, **vectors)
                    save(path, saved)
                else:
                    saved = read(path)
                target = OUT/'judgments'/name
                if not target.exists():
                    local.calls = []
                    provider = FastProvider(timeout=60)
                    try:
                        raw = provider.chat([{'role': 'system', 'content': JUDGE+'\n'+POLICY},
                            {'role': 'user', 'content': json.dumps({'question': q,
                                                                  'prediction': visible(saved['response'])})}],
                            schema=Judgment.model_json_schema(), max_tokens=1500)
                        if raw['response']['choices'][0].get('finish_reason') != 'stop':
                            raise ValueError('Incomplete assessment')
                        grade = Judgment.model_validate_json(
                            raw['response']['choices'][0]['message']['content']).model_dump()
                    except Exception as exc:
                        grade = {'grade': 'unassessed', 'failure_stage': 'unclear',
                                 'error_type': type(exc).__name__}
                    finally:
                        provider.close()
                    save(target, {'id': q['id'], 'prediction_sha256': sha(path),
                                  'assessment': grade, 'model_calls': list(local.calls)})
                with output_lock:
                    progress['done'] += 1
                    print(json.dumps({'done': progress['done'], 'total': len(qs), 'id': q['id'],
                        'kind': q['kind'], 'grade': read(target)['assessment']['grade']}), flush=True)
        finally:
            api.close()

    with (patch.object(FastProvider, 'request', tracked),
          patch.object(ThreadPoolExecutor, 'submit', submit),
          ThreadPoolExecutor(max_workers=WORKERS) as pool):
        list(pool.map(worker, [qs[i::WORKERS] for i in range(WORKERS)]))
    save(OUT/'complete.json', {'questions': len(qs), 'manifest_sha256': sha(OUT/'manifest.json')})


if __name__ == '__main__':
    main()
