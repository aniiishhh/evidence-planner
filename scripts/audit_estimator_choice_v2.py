"""One frozen forward timing check after model selection; no fitting or retries."""

import json
import time
from collections import defaultdict
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import httpx
import numpy as np
from improve_estimator_v2 import DESCRIPTOR, OUT, assess, consistent_context, summary
from refresh_estimator import semantic_signature, typed

from evidence_planner.revamp import native_costs
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json


def main():
    rows=read(OUT/'samples.json')['rows']
    chosen=[]
    for family in ('numerical','semantic','hybrid'):
        eligible=[r for r in rows if r['split']=='test' and r['state']=='warm' and not r['error']
                  and ('numerical' if r['type']=='Step' else r['query']['kind'])==family]
        seen=set()
        for row in sorted(eligible,key=lambda r:digest(['forward-v2',r['id']])):
            if row['question_id'] in seen:
                continue
            chosen.append(row)
            seen.add(row['question_id'])
            if len(seen)==10:
                break
    protocol={'cases':[r['id'] for r in chosen],'model_sha256':sha(OUT/'model.json'),
        'script_sha256':sha(__file__),
        'policy':'Ten stable-hash distinct questions per physical family from the source-held-out partition; '
                 'warm two repetitions and post-one-second-pause one repetition per eligible route in randomized order. '
                 'A single prospective check after the model was chosen, no refit or timing retries. '
                 'Same corpus/programs, fresh timings; not new unseen-paper QA.'}
    target=OUT/'forward-workload.json'
    if target.exists() and read(target)!=protocol:
        raise ValueError('Frozen forward audit changed')
    atomic_json(target,protocol)
    api=EvidenceAPI(Path.cwd(),descriptor_path=DESCRIPTOR,verify=False)
    model=read(OUT/'model.json')
    if native_costs.identity(api)!=model['identity']:
        raise ValueError('Forward runtime changed')
    api.cost_model=model
    collected=[]
    try:
        with patch.object(httpx.Client,'send',side_effect=RuntimeError('Offline forward audit')):
            for i,row in enumerate(chosen):
                path=OUT/'forward'/(digest(row['id'])[:24]+'.json')
                if path.exists():
                    collected.extend(read(path))
                    continue
                q=typed(row)
                vector=None
                if row['vector_key']:
                    with np.load(row['vector_path'],allow_pickle=False) as data:
                        vector=data[row['vector_key']]
                states=[]
                for state,reps in [('warm',2),('idle',1)]:
                    routes=[p['id'] for p in api.plans(q) if p['eligible']]
                    samples,features=defaultdict(list),defaultdict(list)
                    overhead=[]
                    for rep in range(reps):
                        order=np.random.default_rng(int(digest([row['id'],state,rep,'forward'])[:8],16)).permutation(routes)
                        for route in order:
                            if state=='idle':
                                time.sleep(1)
                            started=perf_counter()
                            plans=api.plans(q)
                            overhead.append((perf_counter()-started)*1000)
                            p=next(p for p in plans if p['id']==route)
                            result=api.execute(q,route,vector)
                            if semantic_signature(result['signature'])!=row['signature']:
                                raise ValueError('Forward route result changed')
                            samples[route].append(result['observed_ms'])
                            features[route].append([p['estimated_work'][f] for f in native_costs.FEATURES])
                    states.append(row|{'state':state,'feature_planning_ms':median(overhead),
                        'plans':[{'id':r,'features':np.median(features[r],axis=0).tolist(),
                                  'median_ms':median(samples[r]),'samples_ms':samples[r]} for r in routes]})
                path.parent.mkdir(parents=True,exist_ok=True)
                atomic_json(path,states)
                collected.extend(states)
                print(json.dumps({'forward_done':i+1,'total':len(chosen)}),flush=True)
    finally:
        api.close()
    collected=consistent_context(collected)
    baseline=read(OUT/'baseline-model.json')
    before,after=assess(collected,baseline,True),assess(collected,model)
    report={'protocol':protocol,'equivalent_outputs':len(collected),'results':{},
            'median_planning_ms':median(r['feature_planning_ms'] for r in collected)}
    for state in ('all','warm','idle'):
        report['results'][state]={'before':summary([c for c in before if state=='all' or c['state']==state]),
                                  'after':summary([c for c in after if state=='all' or c['state']==state])}
    atomic_json(OUT/'forward-checks.json',{'before':before,'after':after})
    atomic_json(OUT/'forward-report.json',report)
    atomic_json('docs/results/estimator-choice-v2-forward.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__=='__main__':
    main()
