"""Check benchmark isolation and fair physical replay without network/database setup."""

import importlib
import threading
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest


@pytest.fixture
def harness(monkeypatch):
    monkeypatch.syspath_prepend('scripts')
    return importlib.import_module('evaluate_visual_evidence')


def test_caption_sufficient_and_unverified_drafts_are_excluded(harness):
    row = {'draft': {'usable': True, 'caption_insufficient': True},
           'check': {'valid': True, 'image_required': True, 'reference_supported': True}}
    assert harness.accepted(row)
    row['check']['image_required'] = False
    assert not harness.accepted(row)
    assert not harness.accepted({'draft': row['draft']})


def test_source_hash_is_checked_before_image_annotation(harness, tmp_path):
    image = tmp_path / 'crop.png'
    image.write_bytes(b'changed source')
    with pytest.raises(ValueError, match='source image changed'):
        harness.image_message({'crop_path': str(image), 'crop_sha256': 'incorrect'}, {})


def test_compiler_worker_calls_belong_to_engine_log(harness):
    local, lock, engine = threading.local(), threading.Lock(), []
    local.calls = []
    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(lambda n: harness.record_call(local, engine, lock, {'n': n}), range(4)))
    assert sorted(c['n'] for c in engine) == list(range(4))
    assert local.calls == []


@pytest.mark.parametrize('disagree', [False, True])
def test_route_audit_idles_equally_reverses_order_and_checks_outputs(harness, monkeypatch, disagree):
    events = []
    plans = [{'id': 'P05', 'eligible': True, 'estimated_ms': 5},
             {'id': 'P06', 'eligible': True, 'estimated_ms': 10}]

    def execute(query, route, vector):
        events.append(route)
        return {'observed_ms': 5 if route == 'P05' else 10,
                'signature': {'ids': [2 if disagree and route == 'P06' else 1]}}

    monkeypatch.setattr(harness.time, 'sleep', lambda seconds: events.append(seconds))
    api = SimpleNamespace(plans=lambda q: plans, execute=execute)
    op = {'id': 'visual:1', 'type': 'RetrievalQuery',
          'query': {'question': 'Which curve rises?', 'kind': 'semantic'}, 'vector_key': None,
          'plans': plans, 'selected': 'P05', 'observed_ms': 5,
          'signature': harness.semantic_signature({'ids': [1]})}
    result = harness.audit_operation(api, op, {})
    assert events == [1, 'P05', 1, 'P06', 1, 'P06', 1, 'P05']
    assert result['signature_agreement'] is not disagree
    assert result['fastest'] == 'P05'
    assert result['selected_regret'] == result['idle_q_error'] == result['in_run_q_error'] == 1
