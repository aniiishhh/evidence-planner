"""Repeat only physical cases whose timing overlapped the assessment correction."""

from pathlib import Path

import evaluate_visual_evidence as bench
import numpy as np

from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import read, sha

OUT = Path('artifacts/revamp/visual-evidence-v2')


def main():
    start = (OUT / 'question-scoped-assessment.json').stat().st_mtime
    end = max(p.stat().st_mtime for p in (OUT / 'judgments-question-scoped').glob('*/*.json'))
    previous, affected = 0, []
    for q in read('data/revamp/corpus-v1/qa/visual-chart-v2.json')['questions']:
        path = OUT / 'route-audit' / (q['id'] + '.json')
        finish = path.stat().st_mtime
        if finish >= start and previous <= end:
            affected.append(q['id'])
        previous = finish
    api = EvidenceAPI(Path.cwd(), descriptor_path=bench.DESCRIPTOR)
    try:
        for qid in affected:
            path = OUT / 'route-audit' / (qid + '.json')
            backup = OUT / 'route-audit-overlap' / path.name
            if backup.exists():
                raise ValueError('Isolated replay already performed; no repeated timing selection')
            bench.save(backup, read(path))
            operations = read(OUT / 'engine' / path.name)['operations']
            with np.load(OUT / 'engine' / (qid + '-vectors.npz'), allow_pickle=False) as vectors:
                bench.save(path, [bench.audit_operation(api, op, vectors) for op in operations])
            print(qid, flush=True)
    finally:
        api.close()
    bench.save(OUT / 'isolated-timing-replay.json', {'script_sha256': sha(__file__),
        'cases': affected, 'overlap_start': start, 'overlap_end': end,
        'reason': 'Assessment correction overlapped these initial physical timings. Replay only those cases after all inference finished. Original samples retained; no answers rerun and no estimator fitting.'})


if __name__ == '__main__':
    main()
