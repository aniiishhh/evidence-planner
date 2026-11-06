"""Rebind a measured cost model only across verified presentation-only changes.

This is NOT retraining or new timing evidence. Execution, feature extraction,
index/generation, vector search and runtime settings must remain unchanged.
"""

import argparse
import inspect
import json
import platform
from http.server import ThreadingHTTPServer
from pathlib import Path

import faiss
import numpy as np

from evidence_planner.revamp import native_costs
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.http import make_handler
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.resources import EvidenceResources
from evidence_planner.revamp.source_adapter import digest, read, sha
from evidence_planner.text_indexing import atomic_json

ROOT=Path('artifacts/revamp/final-demo-v1')


def validate_contract(before):
    functions={'execute':EvidenceAPI.execute,'source':EvidenceResources.source,
               'measurement':EvidenceResources.measurement,'work':native_costs.work,'estimate':native_costs.estimate}
    after={'functions':{k:digest(inspect.getsource(v)) for k,v in functions.items()},
        'files':{f:sha(Path('src/evidence_planner/revamp')/f) for f in before['files']},
        'features':list(native_costs.FEATURES),'vectors':sha('src/evidence_planner/vectors.py'),
        'environment':{'python':platform.python_version(),'machine':platform.machine(),'numpy':np.__version__,
                       'faiss':faiss.__version__,'faiss_threads':faiss.omp_get_max_threads()},
        'retrieval_query_schema':digest(RetrievalQuery.model_json_schema())}
    for key,value in after.items():
        if before[key]!=value:
            raise ValueError(f'Physical cost contract changed ({key}); fresh calibration is required')
    return after


def verify_prior_model(contract,baseline_path):
    activation_path=Path(contract['prior_activation_path'])
    authoritative_path=Path(contract['prior_model_path'])
    activation_sha256=sha(activation_path)
    model_sha256=sha(authoritative_path)
    if activation_sha256!=contract['prior_activation_sha256']:
        raise ValueError('Authoritative estimator activation record changed')
    activation=read(activation_path)
    if activation.get('identity')!=contract['prior_identity']:
        raise ValueError('Activated estimator identity differs from the frozen physical contract')
    if Path(activation.get('model_path','')).resolve()!=authoritative_path.resolve():
        raise ValueError('Activation record points to a different authoritative estimator model')
    if model_sha256!=contract['prior_model_sha256'] or sha(baseline_path)!=model_sha256:
        raise ValueError('Baseline estimator bytes differ from the verified activated model')
    prior,authoritative=read(baseline_path),read(authoritative_path)
    if prior!=authoritative or prior.get('identity')!=contract['prior_identity']:
        raise ValueError('Baseline estimator content/identity differs from the activated model')
    return prior


def bind(api):
    contract=read(ROOT/'physical-contract.json')
    validate_contract(contract)
    if api.descriptor['generation_id']!=contract['generation_id'] or api.native_index.identity!=contract['index_identity']:
        raise ValueError('Evidence/index generation changed; old timings cannot be rebound')
    prior=verify_prior_model(contract,ROOT/'baseline-cost-model.json')
    model=prior|{'identity':native_costs.identity(api),'status':'compatible_final_demo_v1',
        'compatibility_provenance':{'prior_identity':prior['identity'],
            'physical_contract_sha256':sha(ROOT/'physical-contract.json'),
            'script_sha256':sha(__file__),
            'qualification':'Prior measured model rebound after presentation/compilation changes only. '
                            'Physical execution/features/index/vectors/settings verified unchanged. '
                            'No refit, ranking improvement or new timing accuracy claim.'}}
    target=native_costs.path(api)
    if target.exists():
        existing=read(target)
        if existing!=model:
            raise ValueError('Refuse to overwrite an existing differently bound model')
    else:
        atomic_json(target,model)
    api.cost_model=native_costs.load(api)
    if api.cost_model!=model:
        raise ValueError('Compatible model failed to load')
    atomic_json(ROOT/'cost-binding.json',{'model_path':str(target),'identity':model['identity'],
        'prior_identity':prior['identity'],'qualification':model['compatibility_provenance']['qualification']})
    print(json.dumps({'model_path':str(target),'identity':model['identity'],'physical_contract_unchanged':True}),flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--serve',action='store_true')
    parser.add_argument('--port',type=int,default=8765)
    args=parser.parse_args()
    api=EvidenceAPI(Path.cwd(),descriptor_path='data/revamp/corpus-v1/searchable.json',verify=False)
    try:
        bind(api)
        if args.serve:
            server=ThreadingHTTPServer(('127.0.0.1',args.port),make_handler(api))
            print(f'Evidence Query Lab: http://127.0.0.1:{args.port}/',flush=True)
            try:
                server.serve_forever()
            finally:
                server.server_close()
    finally:
        api.close()
