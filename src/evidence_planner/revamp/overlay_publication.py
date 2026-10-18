"""Atomic metadata-only overlays: preserve canonical evidence and exact existing embeddings."""

import fcntl
import hashlib
import json
import tempfile
from pathlib import Path

import numpy as np

from evidence_planner.revamp.ordered_store import EvidenceStore
from evidence_planner.revamp.publication import verify_generation, verify_vectors
from evidence_planner.revamp.representations import validate_records
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json
from evidence_planner.vectors import VectorStore


def _publish(stage_path, additions, *, code_paths, activate=False):
    stage_path = Path(stage_path)
    staged = read(stage_path)
    for path, expected in staged['bindings'].items():
        if sha(path) != expected:
            raise ValueError('Overlay source or interpretation implementation changed')
    for entry in staged['outputs']:
        if sha(entry['path']) != entry['sha256']:
            raise ValueError('Staged overlay output changed')
    base = read(staged['base_descriptor'])
    verify_generation(base)
    old_path = Path(base['path'])
    old_manifest = read(old_path / 'manifest.json')
    originals = [json.loads(line) for line in (old_path / 'canonical.jsonl').open()]
    if {r['id'] for r in originals} & {r['id'] for r in additions}:
        raise ValueError('Metadata overlay must not replace source records')
    records = sorted([*originals, *additions], key=lambda r: r['id'])
    reps = read(old_path / 'search-records.json')
    validate_records(records, reps)
    vectors = VectorStore(old_path / 'faiss')
    try:
        by_id = {r['id']: i for i, r in enumerate(vectors.records)}
        matrix = np.asarray([vectors.vectors[by_id[r['id']]] for r in reps], dtype='float32')
    finally:
        vectors.close()
    bindings = {**old_manifest['bindings'], **staged['bindings'], str(stage_path): sha(stage_path),
                **{p: sha(p) for p in [*code_paths, 'src/evidence_planner/revamp/overlay_publication.py']},
                **{e['path']: e['sha256'] for e in staged['outputs']}}
    provenance = read(old_path / 'embedding-provenance.json')
    gid = digest({'bindings': bindings, 'canonical': digest(records), 'search': digest(reps),
                  'matrix': hashlib.sha256(matrix.tobytes()).hexdigest(), 'contract': provenance['contract']})
    root = Path('data/revamp/generations/pilot-expanded')
    target = root / gid[:24]
    if not target.exists():
        with tempfile.TemporaryDirectory(prefix='overlay-building-', dir=root) as temp:
            path = Path(temp) / 'generation'
            path.mkdir()
            (path / 'canonical.jsonl').write_text(''.join(json.dumps(r) + '\n' for r in records))
            atomic_json(path / 'search-records.json', reps)
            stats = EvidenceStore.build(path / 'rocksdb', records, reps, gid)
            atomic_json(path / 'statistics.json', stats)
            VectorStore.build(path / 'faiss', reps, matrix, model='qwen3-embedding-4b', source_generation=gid)
            np.save(path / 'compatibility-anchor.npy', np.load(old_path / 'compatibility-anchor.npy', allow_pickle=False), allow_pickle=False)
            atomic_json(path / 'embedding-provenance.json', provenance | {'overlay_reused_vectors': len(reps), 'overlay_fresh_requests': 0})
            with EvidenceStore(path / 'rocksdb', generation_id=gid) as store:
                verification = store.verify(records, reps)
            vectors = VectorStore(path / 'faiss')
            try:
                verify_vectors(vectors, records, reps, gid)
            finally:
                vectors.close()
            files = {str(p.relative_to(path)): sha(p) for p in path.rglob('*') if p.is_file() and 'rocksdb' not in p.parts and 'metadata.rocks' not in p.parts}
            manifest = {**old_manifest, 'generation_id': gid, 'bindings': bindings, 'files': files,
                        'canonical_sha256': digest(records), 'search_sha256': digest(reps), 'counts': stats,
                        'verification': verification, 'metadata_overlay': {'protocol': staged['protocol'],
                            'added_records': len(additions), 'papers_processed': len(staged['outputs']),
                            'source_records_preserved': True, 'embedding_inputs_unchanged': True}}
            atomic_json(path / 'manifest.json', manifest)
            atomic_json(path / 'ready.json', {'generation_id': gid, 'manifest_sha256': sha(path / 'manifest.json')})
            path.rename(target)
    descriptor = {'protocol': base['protocol'], 'status': 'metadata_overlay_published', 'generation_id': gid,
                  'path': str(target), 'manifest_sha256': sha(target / 'manifest.json'), 'ready_sha256': sha(target / 'ready.json')}
    verify_generation(descriptor)
    descriptor_path = str(stage_path.parent / 'searchable.json')
    atomic_json(descriptor_path, descriptor)
    if activate:
        atomic_json(Path('artifacts/revamp/active.json'), {'runtime': 'grounded_relational_v2', 'descriptor': descriptor_path,
                    'generation_id': gid, 'manifest_sha256': descriptor['manifest_sha256'],
                    'coverage': '15 real papers; explicit source attributes with automatically agreed ownership; unbound configurations remain unknown'})
    return descriptor


def publish(stage_path, additions, *, code_paths, activate=False):
    root = Path('data/revamp/generations/pilot-expanded')
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'publication.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError('An overlay publication is already running') from None
        return _publish(stage_path, additions, code_paths=code_paths, activate=activate)
