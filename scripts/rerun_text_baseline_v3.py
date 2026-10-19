"""One full citation-constrained text baseline; preserve the first paired baseline."""

import base64
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
from assess_natural_visual import POLICY
from evaluate_corpus_text_rag import TEXT_SYSTEM, prepare_context
from evaluate_improvements_v2 import SCHEMA, save

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha

ROOT = Path('artifacts/revamp/text-rag-citations-v3')
PAIRED = Path('artifacts/revamp/accuracy-routing-v2/paired')


def main():
    read(PAIRED/'complete.json')
    manifest = read(PAIRED/'manifest.json')
    qs = manifest['questions']
    protocol = {'questions': qs, 'paired_manifest_sha256': sha(PAIRED/'manifest.json'),
        'model': MODEL, 'provider': PROVIDER, 'script_sha256': sha(__file__),
        'policy': 'One new answer and judgment for ALL 295 questions. First paired text run preserved. '
        'Only format change: citations constrained to offered T-source keys. Same passage-only retrieval, '
        'model, reference and rubric. No images or structured cells in answering. Images allowed for grading both variants. '
        'No score retries. Cached vectors from first paired run; contexts recomputed offline. '
        'Baseline is a separate four-worker batch; latency is not a controlled paired benchmark.'}
    mp = ROOT/'manifest.json'
    if mp.exists() and read(mp) != protocol:
        raise ValueError('Frozen baseline changed')
    save(mp, protocol)
    api = EvidenceAPI(Path.cwd(), descriptor_path='data/revamp/corpus-v1/searchable.json', verify=False)
    try:
        for i,q in enumerate(qs):
            name = digest(q['id'])[:20]+'.json'
            p = ROOT/'contexts'/name
            if p.exists():
                continue
            original = read(PAIRED/'text'/name)
            op = next(op for op in original['operations'] if op['type']=='RetrievalQuery')
            with np.load(PAIRED/'vectors/text'/name.replace('.json','.npz'),allow_pickle=False) as arrays:
                vector=arrays[op['vector_key']].copy()
            api.embedder = lambda *args, vector=vector, **kwargs: (vector, {'replayed':True,'note':'Frozen paired query vector'})
            context=prepare_context(api,q['question'])
            save(p,context)
            if i%50==0:
                print(json.dumps({'phase':'context','done':i+1,'total':len(qs)}),flush=True)
    finally:
        api.close()
    original, local = FastProvider.request, threading.local()
    def tracked(provider,endpoint,payload,**kwargs):
        started=perf_counter()
        try:
            raw=original(provider,endpoint,payload,**(kwargs|{'replay':False}))
            event={'elapsed_ms':raw['elapsed_ms'],'usage':raw['response'].get('usage',{}),
                   'provider':raw['response'].get('provider'),'model':raw['response'].get('model')}
            return raw
        except Exception as exc:
            event={'elapsed_ms':(perf_counter()-started)*1000,'error_type':type(exc).__name__}
            raise
        finally:
            local.calls.append(event)
    def case(q):
        name=digest(q['id'])[:20]+'.json'
        context=read(ROOT/'contexts'/name)
        path=ROOT/'responses'/name
        local.calls=[]
        if not path.exists():
            provider=FastProvider(timeout=60)
            started=perf_counter()
            try:
                schema=deepcopy(SCHEMA)
                if context['sources']:
                    schema['properties']['citations']['items']['enum']=list(context['sources'])
                else:
                    schema['properties']['citations']['maxItems']=0
                raw=provider.chat([{'role':'system','content':TEXT_SYSTEM+' The citations array must use only the offered source-map keys (T1, T2, ...), not paragraph IDs, titles, or combined citations.'},
                    {'role':'user','content':json.dumps({'question':q['question'],'sources':context['sources']})}],
                    schema=schema,max_tokens=2200)
                answer=json.loads(raw['response']['choices'][0]['message']['content'])
                if set(answer['citations'])-context['sources'].keys():
                    raise ValueError('Unknown baseline citation')
                response={'status':'ok','answer':answer,'sources':context['sources']}
            except Exception as exc:
                response={'status':'run_error','error_type':type(exc).__name__,'message':str(exc)[:300]}
            finally:
                provider.close()
            save(path,{'id':q['id'],'kind':q['kind'],'question':q['question'],'response':response,
                'wall_ms':(perf_counter()-started)*1000+context['retrieval_ms'],'model_calls':list(local.calls),'operations':[]})
        jp=ROOT/'judgments'/name
        if not jp.exists():
            local.calls=[]
            saved=read(path)
            content=json.dumps({'question':q,'prediction':saved['response']})
            if q['kind']=='visual_chart':
                src=q['source']
                if sha(src['crop_path'])!=src['crop_sha256']:
                    raise ValueError('Chart reference changed')
                image=base64.b64encode(Path(src['crop_path']).read_bytes()).decode()
                content=[{'type':'text','text':content},{'type':'image_url','image_url':{'url':'data:image/png;base64,'+image}}]
            provider=FastProvider(timeout=60)
            try:
                raw=provider.chat([{'role':'system','content':JUDGE+'\n'+POLICY},{'role':'user','content':content}],
                    schema=Judgment.model_json_schema(),max_tokens=1900)
                grade=Judgment.model_validate_json(raw['response']['choices'][0]['message']['content']).model_dump()
            except Exception as exc:
                grade={'grade':'unassessed','failure_stage':'unclear','error_type':type(exc).__name__}
            finally:
                provider.close()
            save(jp,{'id':q['id'],'prediction_sha256':sha(path),'assessment':grade,'model_calls':list(local.calls)})
        return {'id':q['id'],'grade':read(jp)['assessment']['grade']}
    with patch.object(FastProvider,'request',tracked), ThreadPoolExecutor(max_workers=4) as pool:
        for i,result in enumerate(pool.map(case,qs)):
            if i%20==0 or i+1==len(qs):
                print(json.dumps({'done':i+1,'total':len(qs),**result}),flush=True)
    save(ROOT/'complete.json',{'questions':len(qs),'manifest_sha256':sha(mp)})


if __name__=='__main__':
    main()
