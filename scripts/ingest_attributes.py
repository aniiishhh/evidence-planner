"""Stage source-only attributes for selected published papers; no QA inputs."""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from evidence_planner.revamp.attributes import ingest
from evidence_planner.revamp.publication import verify_generation
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json


def run(papers):
    descriptor_path = read('artifacts/revamp/active.json')['descriptor']
    base = read(descriptor_path)
    verify_generation(base)
    records = [json.loads(line) for line in (Path(base['path']) / 'canonical.jsonl').open()]
    available = sorted(r['paper_id'] for r in records if r['kind'] == 'paper')
    if set(papers) - set(available):
        raise ValueError('Unknown paper')
    bindings = {p: sha(p) for p in [descriptor_path, 'src/evidence_planner/revamp/attributes.py', __file__.split('Group Project/')[-1]]}
    root = Path('data/revamp/attributes-v1')
    (root / 'papers').mkdir(parents=True, exist_ok=True)

    def one(pid):
        path = root / 'papers' / (pid + '.json')
        identity = digest({'base': base['generation_id'], 'bindings': bindings, 'paper': pid})
        if path.exists() and read(path).get('input_identity') == identity:
            result = read(path)
        else:
            result = ingest(records, pid) | {'input_identity': identity}
            atomic_json(path, result)
        entry = {'paper_id': pid, 'path': str(path), 'sha256': sha(path),
                 'declarations': len(result['declarations']), 'memberships': len(result['memberships'])}
        print(json.dumps(entry), flush=True)
        return entry

    with ThreadPoolExecutor(max_workers=2) as pool:
        outputs = list(pool.map(one, papers or available))
    stage_path = root / 'stage.json'
    previous = read(stage_path) if stage_path.exists() else {}
    if previous and previous['bindings'] != bindings:
        raise ValueError('Existing attribute stage belongs to different source/code')
    entries = {e['paper_id']: e for e in previous.get('outputs', [])}
    entries.update({e['paper_id']: e for e in outputs})
    stage = {'protocol': 'source-attributes-v1', 'base_descriptor': descriptor_path,
             'base_generation': base['generation_id'], 'bindings': bindings,
             'outputs': [entries[p] for p in sorted(entries)]}
    atomic_json(stage_path, stage)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--papers', nargs='*', default=[])
    run(parser.parse_args().papers)
