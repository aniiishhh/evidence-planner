"""One fresh chart-only production run for direct Codex source-image review."""

import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

OUT = Path('artifacts/revamp/chart-codex-review-v1')
QA = Path('data/revamp/corpus-v1/qa/visual-chart-v2.json')
DESCRIPTOR = Path('data/revamp/corpus-v1/searchable.json')


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, value)


def main():
    workload = read(QA)
    manifest = {'protocol': OUT.name, 'questions_sha256': sha(QA),
        'script_sha256': sha(__file__), 'descriptor_sha256': sha(DESCRIPTOR),
        'model': MODEL, 'provider': PROVIDER,
        'code': {str(p): sha(p) for p in sorted(Path('src/evidence_planner/revamp').glob('*.py'))},
        'policy': 'One fresh production answer per unchanged chart question, no reference or region hints. '
        'Production reading/writing/checking unchanged. No automatic evaluation calls or fresh text-RAG run. '
        'Codex directly inspects source pixels and final answers; drafts are diagnostic only. '
        'No answer-quality retries. Existing bounded transport retries remain unchanged.'}
    target = OUT / 'manifest.json'
    if target.exists() and read(target) != manifest:
        raise ValueError('Run bindings changed; preserve this run')
    save(target, manifest)
    api = EvidenceAPI(Path.cwd(), descriptor_path=DESCRIPTOR)
    original, calls = FastProvider.request, []

    def tracked(provider, endpoint, payload, **kwargs):
        started = perf_counter()
        event = {'system': payload.get('messages', [{}])[0].get('content', '')}
        try:
            raw = original(provider, endpoint, payload, **(kwargs | {'replay': False}))
            response = raw['response']
            event.update(provider=response.get('provider'), model=response.get('model'),
                elapsed_ms=raw['elapsed_ms'], replayed=raw['replayed'],
                request_sha256=digest(raw['request']), usage=response.get('usage', {}),
                choices=response.get('choices', []))
            return raw
        except Exception as exc:
            event.update(error_type=type(exc).__name__, elapsed_ms=(perf_counter()-started)*1000)
            raise
        finally:
            calls.append(event)

    try:
        if not api.cost_model:
            raise ValueError('Calibrated database estimator must remain loaded')
        with patch.object(FastProvider, 'request', tracked):
            for i, q in enumerate(workload['questions'], 1):
                target = OUT / 'engine' / (q['id']+'.json')
                if target.exists():
                    continue
                calls.clear()
                started = perf_counter()
                try:
                    response = api.run({'question': q['question'], 'synthesize': True})
                except Exception as exc:
                    response = {'status': 'run_error', 'error_type': type(exc).__name__,
                                'message': str(exc)[:300]}
                save(target, {'id': q['id'], 'question': q['question'], 'response': response,
                    'model_calls': calls, 'wall_ms': (perf_counter()-started)*1000})
                print(json.dumps({'completed': i, 'total': len(workload['questions']),
                    'id': q['id'], 'status': response.get('answer', {}).get('status', response.get('status'))}),
                    flush=True)
    finally:
        api.close()


if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--qa', type=Path, default=QA)
    parser.add_argument('--out', type=Path, default=OUT)
    args = parser.parse_args()
    QA, OUT = args.qa, args.out
    main()
