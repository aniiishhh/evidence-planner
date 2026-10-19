"""One cooldown/retry for transport failures only; never retry answer-quality failures."""

import threading
import time
from concurrent.futures import ThreadPoolExecutor

import evaluate_answer_alignment as run
import evaluate_visual_evidence as bench

from evidence_planner.revamp.fast_provider import FastProvider
from evidence_planner.revamp.source_adapter import digest, read, sha


def main():
    marker = run.OUT / 'transport-retry.json'
    if marker.exists():
        raise ValueError('Transport retry was already attempted; no retry loop')
    changed = []
    transport_errors = {'RuntimeError', 'ReadTimeout', 'ConnectError', 'ConnectTimeout'}
    for q in read(run.WORKLOAD)['questions']:
        name = digest(q['id'])[:20]+'.json'
        replace = []
        saved_engine = read(run.OUT/'engine'/name)
        engine = saved_engine['response']
        # Reading/synthesis may catch a provider exception internally while
        # retaining status=ok. The request log still records the failed call.
        if 'HTTP 429' in engine.get('message', '') or any(
                c.get('error_type') in transport_errors for c in saved_engine.get('model_calls', [])):
            replace.append('engine')
        text = read(run.OUT/'text'/name)['response']
        if text.get('status') == 'run_error' and text.get('error_type') in transport_errors:
            replace.append('text')
        grades = read(run.OUT/'judgments'/name)['grades']
        judge_transport = all(g.get('grade') == 'unassessed' and g.get('error_type') in transport_errors for g in grades.values())
        if replace or judge_transport:
            for folder in [*replace, 'judgments']:
                path = run.OUT/folder/name
                backup = run.OUT/'transport-originals'/folder/name
                backup.parent.mkdir(parents=True, exist_ok=True)
                path.replace(backup)
            changed.append({'id': q['id'], 'repeat': replace, 'judgment_transport_error': judge_transport})
    bench.save(marker, {'cases': changed, 'script_sha256': sha(__file__), 'cooldown_seconds': 60,
        'minimum_request_interval_seconds': 6,
        'policy': 'Exactly one retry of requests containing provider/transport failures, including internally caught reading/synthesis failures; eligibility never uses answer grades. Original attempts retained. Requests without transport failures and all reference labels unchanged. No score-based retries.'})
    original, lock = FastProvider.request, threading.Lock()
    next_request = time.perf_counter()+60

    def paced(provider, *args, **kwargs):
        nonlocal next_request
        with lock:
            time.sleep(max(0, next_request-time.perf_counter()))
            try:
                return original(provider, *args, **kwargs)
            finally:
                next_request = time.perf_counter()+6

    class SerialPool(ThreadPoolExecutor):
        def __init__(self, **kwargs):
            super().__init__(max_workers=1)

    FastProvider.request = paced
    run.ThreadPoolExecutor = SerialPool
    run.evaluate()


if __name__ == '__main__':
    main()
