"""Versioned mock correctness and physical scaling probes; no model calls.

Exact numeric expectations come from separate generator truth. Retrieval uses
stored document vectors to measure access paths, not natural-language quality.
"""

import argparse
import json
import sqlite3
from collections import Counter
from fractions import Fraction
from pathlib import Path

import faiss
import numpy as np
from check_revamp_mocks import ExactMean

from evidence_planner.revamp.grounded_query import Selection, Step
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json


def benchmark(descriptor, repetitions):
    stage = read(Path(descriptor).parent / 'stage.json')
    truth_path = Path(stage['scoring_truth_path'])
    if sha(truth_path) != read(truth_path.parent / 'manifest.json')['files']['evaluation-truth.json']:
        raise ValueError('Independent generator truth changed')
    db = sqlite3.connect(':memory:')
    db.create_aggregate('exact_mean', 1, ExactMean)
    db.execute('create table truth(id text,paper text,value text)')
    db.executemany('insert into truth values (?,?,?)', [
        (r['measurement_id'], r['paper_id'], r['value']) for r in read(truth_path)
        if r['metric'] == 'Success (%)' and not r['conflict']])
    api = EvidenceAPI(Path.cwd(), descriptor_path=descriptor)
    try:
        pid = sorted(api.papers)[0]
        alias = next(a for a, gid in api.native.aliases.items()
                     if api.native.columns[gid]['paper_id'] == pid
                     and api.native.columns[gid]['header'] == 'Success (%)')
        cases = []
        for operation, count_mode in [('max', 'numeric'), ('mean', 'numeric'), ('count', 'missing')]:
            q = Step(label='Independent mock oracle', operation=operation,
                     selections=[Selection(column=alias, rows=[])], direction='higher', limit=1,
                     lower='', upper='', lower_inclusive=True, upper_inclusive=True,
                     count_mode=count_mode, group_by=[], distinct_field='value', conditions=[])
            sql = {'max': 'select id from truth where paper=? and value is not null order by cast(value as real) desc,id limit 1',
                   'mean': 'select exact_mean(value) from truth where paper=? and value is not null',
                   'count': 'select count(*) from truth where paper=? and value is null'}[operation]
            expected = str(db.execute(sql, [pid]).fetchone()[0])
            cases.append((operation, q, None, expected))
        for kind in ('semantic', 'hybrid'):
            for scoped in (True, False):
                q = RetrievalQuery(question='Physical mock retrieval probe', kind=kind,
                                   paper_ids=(pid,) if scoped else (), labels=('passage',), limit=10)
                eligible = api.eligible_vectors(q)
                pos = api.vectors.positions[eligible[len(eligible) // 2]]
                cases.append((kind + ('_scoped' if scoped else '_global'), q,
                              api.vectors.vectors[pos].copy(), None))
        measured, selected = [], Counter()
        for name, q, vector, expected in cases:
            plans = [p for p in api.plans(q) if p['eligible']]
            selected[min(plans, key=lambda p: (p['estimated_cost_units'], p['id']))['id']] += 1
            samples, work, vector_work = {p['id']: [] for p in plans}, {}, {}
            signature = None
            for repeat in range(repetitions + 1):
                for plan in sorted(plans, key=lambda p: digest([name, repeat, p['id']])):
                    result = api.execute(q, plan['id'], vector)
                    current = digest(result['signature'])
                    if signature is not None and current != signature:
                        raise ValueError(f'{name}: equivalent physical outputs disagree')
                    signature = current
                    if expected is not None:
                        if name == 'max':
                            actual = result['measurements'][0]['id']
                        else:
                            group = result['analytical']['groups'][0]
                            actual = str(Fraction(int(group['numerator']), int(group['denominator'])))
                        if actual != expected:
                            raise ValueError(f'{name}: independent generator oracle disagrees')
                    if repeat:
                        samples[plan['id']].append(result['observed_ms'])
                        work[plan['id']], vector_work[plan['id']] = result['work'], result['vector_work']
            measured.append({'case': name, 'kind': 'numerical' if isinstance(q, Step) else q.kind,
                             'oracle': 'independent_generated_truth_in_sqlite' if expected else 'equivalent_exact_routes',
                             'expected': expected, 'outputs_agree': True,
                             'routes': [{'id': p['id'], 'p50_ms': float(np.median(samples[p['id']])),
                                         'p95_ms': float(np.percentile(samples[p['id']], 95)),
                                         'samples_ms': samples[p['id']], 'work': work[p['id']],
                                         'vector_work': vector_work[p['id']]} for p in plans]})
        return {'descriptor': descriptor, 'generation_id': api.descriptor['generation_id'],
                'truth_sha256': sha(truth_path), 'records': api.store.stats['records'],
                'measurements': api.store.stats['kinds']['measurement'], 'vectors': len(api.vectors.ids),
                'selected_routes': dict(selected), 'cases': measured}
    finally:
        api.close()
        db.close()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    p.add_argument('--repetitions', type=int, default=5)
    args = p.parse_args()
    if args.repetitions < 3:
        p.error('Use at least three measured repetitions')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    faiss.omp_set_num_threads(4)
    for size in (1000, 10000, 25000, 50000):
        target = args.output_dir / f'{size}.json'
        if target.exists():
            raise ValueError('Preserve existing measurements; choose another output directory')
        descriptor = f'data/revamp/mock-attributes-5101/{size}/searchable.json'
        result = benchmark(descriptor, args.repetitions)
        result.update(repetitions=args.repetitions, script_sha256=sha(__file__), qualification=(
            'One excluded warmup then randomized resident-index repetitions; diagnostic p50/p95 from few samples. '
            'No API time or inference. Stored document vectors are physical probes, not a retrieval accuracy benchmark. '
            'Mock scales count measurement candidates, with more linked records. No real-corpus model is rebound to mocks.'))
        atomic_json(target, result)
        print(json.dumps({'scale': size, 'cases': len(result['cases']), 'passed': True}), flush=True)


if __name__ == '__main__':
    main()
