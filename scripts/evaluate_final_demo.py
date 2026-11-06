"""One versioned 80-question engine / passage-only RAG comparison.

Only question text enters the engine. Frozen references and route intents never
enter compilation. Failed outcomes remain in the denominator; no score retries.
"""

import argparse
import base64
import json
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import faiss
import numpy as np
from assess_natural_visual import POLICY
from evaluate_answer_alignment import visible
from evaluate_corpus_text_rag import TEXT_SYSTEM, prepare_context
from evaluate_improvements_v2 import SCHEMA, save

from evidence_planner.revamp.corpus_evaluation import JUDGE, Judgment
from evidence_planner.revamp.fast_provider import MODEL, PROVIDER, FastProvider
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.source_adapter import digest, read, sha

WORKLOAD=Path('data/revamp/corpus-v1/qa/final-demo-v1.json')
ROOT=Path('artifacts/revamp/final-demo-v1/evaluation-v1')
DESCRIPTOR=Path('data/revamp/corpus-v1/searchable.json')
V1_EVALUATOR_SHA256='6deb945020ff21986b790ff0863ab7e6de607e90362d7f80f9173b29e8ba1d20'
V1_POLICY_SOURCE_SHA256='2062fdc39bbc257ff620c63831989fe80d9f6efe32bce3930f6610b957faebd1'


def evaluation_root(version='v1', output_dir=None):
    if output_dir is not None:
        return Path(output_dir)
    return ROOT if version == 'v1' else ROOT.parent / f'evaluation-{version}'


def rubric_binding():
    return digest({'judge':JUDGE,'policy':POLICY,
                   'judge_source_sha256':sha('src/evidence_planner/revamp/corpus_evaluation.py'),
                   'policy_source_sha256':sha('scripts/assess_natural_visual.py')})


def validate_workload(payload):
    questions=payload['questions']
    if payload.get('status')!='frozen':
        raise ValueError('Freeze the candidate question collection before final inference')
    if Counter(q['category'] for q in questions)!=Counter(numerical=30,chart=25,semantic=25):
        raise ValueError('Expected exactly 30 numerical, 25 chart and 25 semantic questions')
    if len({q['id'] for q in questions})!=80:
        raise ValueError('Question IDs must be unique')
    for q in questions:
        if not q.get('reference') or not q.get('question'):
            raise ValueError('Every question needs a source-grounded scoring reference')
    return questions


def freeze(workers, root=ROOT, version='v1', reuse_text_manifest_sha256=None):
    payload=read(WORKLOAD)
    qs=validate_workload(payload)
    policy=('Curated source-supported demonstration, frozen before this run. One fresh answer per variant/question '
           'and one source-grounded automatic judgment. No cross-paper numerical comparisons; broad discovery '
           'may cite separate papers. Only NL question text enters the engine; reference/mode/route intent never '
           'enters compilation. Text RAG sees literal passages only and constrained citation IDs. '
           'Engine actual chart evidence mode is observed, not supplied. All failures retained. '
           'No score-driven retries. Inference latency under concurrent workers is descriptive. '
           'Physical alternative timing is a separate replay, not extra hidden answer work.')
    manifest={'questions':qs,'workload_sha256':sha(WORKLOAD),'descriptor_sha256':sha(DESCRIPTOR),
        'model':MODEL,'provider':PROVIDER,'workers':workers,'script_sha256':sha(__file__),
        'code':{str(p):sha(p) for p in sorted(Path('src/evidence_planner/revamp').glob('*.py'))},
        'faiss_threads':faiss.omp_get_max_threads(),
        'policy':policy}
    if version != 'v1' or reuse_text_manifest_sha256:
        if reuse_text_manifest_sha256:
            manifest['source_comparison_policy']=policy
            manifest['policy']=policy.replace(
                'One fresh answer per variant/question and one source-grounded automatic judgment.',
                'One fresh engine answer and judgment per question; validated text answers and judgments are reused.')
        manifest.update({'version':version,'rubric_sha256':rubric_binding(),
                         'evaluation_mode':'fresh_engine_reused_text' if reuse_text_manifest_sha256 else 'paired_fresh',
                         'reused_text_manifest_sha256':reuse_text_manifest_sha256,
                         'timing_provenance':{
                             'engine':'fresh for this evaluation',
                             'text':f'reused from manifest {reuse_text_manifest_sha256}' if reuse_text_manifest_sha256 else 'fresh for this evaluation'}})
    path=root/'manifest.json'
    if path.exists() and read(path)!=manifest:
        raise ValueError('Frozen evaluation bindings changed; use a new versioned output directory')
    save(path,manifest)
    return manifest


def judgment_binding(manifest_sha256,q,variant,prediction_sha256):
    return digest({'manifest_sha256':manifest_sha256,'question':q,'variant':variant,
                   'prediction_sha256':prediction_sha256})


def validate_prediction_binding(saved,q,variant,manifest_sha256):
    if (saved.get('manifest_sha256')!=manifest_sha256 or saved.get('variant')!=variant
            or saved.get('id')!=q['id'] or saved.get('category')!=q['category']
            or saved.get('question')!=q['question']):
        raise ValueError('Saved prediction belongs to different frozen inputs')


def grade(api_response,q,variant):
    if api_response.get('status') in {'run_error','clarification'}:
        failed_steps=[step for step in api_response.get('steps',[]) if step.get('execution_status')=='failed']
        if failed_steps:
            failure_stage='execution'
        elif (api_response.get('message','').startswith('Source interpretation failed:')
              or 'catalog_retrieval' in api_response or 'audits' in api_response):
            failure_stage='compilation'
        else:
            failure_stage='unclear'
        return {'grade':'unanswered','failure_stage':failure_stage,
                'explanation':'No accepted final answer was produced.'}
    kind='visual_chart' if q['category']=='chart' else q.get('kind',q['category'])
    reference={key:q[key] for key in ('id','question','reference','source') if key in q}
    reference['kind']=kind
    prediction=(visible(api_response) if variant=='engine'
                else visible(api_response,sources=api_response.get('sources')))
    content=json.dumps({'question':reference,'prediction':prediction})
    source=q.get('source',{})
    if q['category']=='chart' and source.get('crop_path'):
        if sha(source['crop_path'])!=source['crop_sha256']:
            raise ValueError('Reference source image changed')
        raw=base64.b64encode(Path(source['crop_path']).read_bytes()).decode()
        content=[{'type':'text','text':content},{'type':'image_url',
                  'image_url':{'url':'data:image/png;base64,'+raw}}]
    provider=FastProvider(timeout=60)
    try:
        raw=provider.chat([{'role':'system','content':JUDGE+'\n'+POLICY},
                           {'role':'user','content':content}],schema=Judgment.model_json_schema(),max_tokens=1800)
        return Judgment.model_validate_json(raw['response']['choices'][0]['message']['content']).model_dump()
    finally:
        provider.close()


def reuse_text_baseline(source_root, target_root, manifest, target_manifest_sha256):
    source_root=Path(source_root)
    baseline_path=source_root/'manifest.json'
    complete_path=source_root/'complete.json'
    if not baseline_path.is_file() or not complete_path.is_file():
        raise ValueError('Text baseline needs a completed source manifest and completion marker')
    baseline=read(baseline_path)
    baseline_sha256=sha(baseline_path)
    complete=read(complete_path)
    if complete.get('manifest_sha256')!=baseline_sha256 or complete.get('questions')!=80:
        raise ValueError('Text baseline completion marker is not bound to its 80-question manifest')
    if (baseline.get('script_sha256')!=V1_EVALUATOR_SHA256
            or sha('scripts/assess_natural_visual.py')!=V1_POLICY_SOURCE_SHA256
            or baseline.get('code',{}).get('src/evidence_planner/revamp/corpus_evaluation.py')
               !=sha('src/evidence_planner/revamp/corpus_evaluation.py')):
        raise ValueError('Text baseline evaluator or grader rubric does not match the validated v1 source')
    for key in ('workload_sha256','descriptor_sha256','model','provider','faiss_threads'):
        if baseline.get(key)!=manifest.get(key):
            raise ValueError(f'Text baseline {key} differs from the fresh evaluation')
    if baseline.get('policy')!=manifest.get('source_comparison_policy',manifest.get('policy')):
        raise ValueError('Text baseline evaluation policy differs from the fresh comparison')
    if baseline.get('questions')!=manifest.get('questions'):
        raise ValueError('Text baseline questions or source references differ from the frozen workload')

    for q in manifest['questions']:
        name=digest(q['id'])[:20]+'.json'
        saved_path=source_root/'text'/name
        judgment_path=source_root/'judgments'/'text'/name
        saved=read(saved_path)
        validate_prediction_binding(saved,q,'text',baseline_sha256)
        prediction_sha256=sha(saved_path)
        assessment=read(judgment_path)
        if (assessment.get('prediction_sha256')!=prediction_sha256
                or assessment.get('input_binding')!=judgment_binding(baseline_sha256,q,'text',prediction_sha256)
                or assessment.get('id')!=q['id']):
            raise ValueError(f'Text baseline judgment is not bound to its saved prediction: {q["id"]}')

        saved['manifest_sha256']=target_manifest_sha256
        saved['timing_provenance']={'kind':'reused','evaluation_version':'v1',
                                    'source_manifest_sha256':baseline_sha256}
        target=target_root/'text'/name
        save(target,saved)
        rebound_sha256=sha(target)
        assessment['prediction_sha256']=rebound_sha256
        assessment['input_binding']=judgment_binding(target_manifest_sha256,q,'text',rebound_sha256)
        save(target_root/'judgments'/'text'/name,assessment)


def run(workers, root=ROOT, version='v1', engine_only=False, reuse_text_from=None):
    root=Path(root)
    if engine_only and not reuse_text_from:
        raise ValueError('--engine-only requires --reuse-text-from so the comparison remains paired')
    source_manifest_sha256=None
    if reuse_text_from:
        source_manifest=Path(reuse_text_from)/'manifest.json'
        if not source_manifest.is_file():
            raise ValueError(f'Missing source text baseline manifest: {source_manifest}')
        source_manifest_sha256=sha(source_manifest)
    manifest=freeze(workers,root,version,source_manifest_sha256)
    manifest_sha256=sha(root/'manifest.json')
    if reuse_text_from:
        reuse_text_baseline(reuse_text_from,root,manifest,manifest_sha256)
    # One tiny fail-fast check prevents an invalid credential from producing 80
    # repeated failures. No alternate provider/model is silently substituted.
    provider=FastProvider(cache=f'data/cache/final-demo-{version}/health',timeout=15)
    try:
        provider.request('chat/completions',{'messages':[{'role':'user','content':'Reply ready.'}],'max_tokens':10},replay=False)
    finally:
        provider.close()
    threads=manifest['faiss_threads']
    local=threading.local()
    original_request,original_submit=FastProvider.request,ThreadPoolExecutor.submit

    def tracked(provider,endpoint,payload,**kwargs):
        start=perf_counter()
        try:
            raw=original_request(provider,endpoint,payload,**(kwargs|{'replay':False}))
            event={'elapsed_ms':raw['elapsed_ms'],'usage':raw['response'].get('usage',{}),
                   'model':raw['response'].get('model'),'provider':raw['response'].get('provider')}
            return raw
        except Exception as error:
            event={'elapsed_ms':(perf_counter()-start)*1000,'error_type':type(error).__name__}
            raise
        finally:
            local.calls.append(event)

    def inherited_submit(executor,function,/,*args,**kwargs):
        calls=getattr(local,'calls',None)
        def wrapped():
            local.calls=calls if calls is not None else []
            return function(*args,**kwargs)
        return original_submit(executor,wrapped)

    def worker(chunk):
        faiss.omp_set_num_threads(threads)
        api=EvidenceAPI(Path.cwd(),descriptor_path=DESCRIPTOR,verify=False)
        if not api.cost_model:
            api.close()
            raise ValueError('No compatible measured cost model: bind/validate before inference')
        original_plans,original_execute=api.plans,api.execute
        plans_by_object,operations,vectors={},[],{}
        def plans(q):
            result=original_plans(q)
            plans_by_object[id(q)]=result
            return result
        def execute(q,route,vector=None):
            key=digest(vector.tolist()) if vector is not None else None
            if key:
                vectors[key]=np.asarray(vector,dtype='float32')
            candidate=next((p for p in plans_by_object.get(id(q),[]) if p['id']==route),{})
            record={'type':type(q).__name__,'query':q.model_dump(),'selected':route,'vector_key':key,
                    'predicted_ms':candidate.get('estimated_ms'),'features':candidate.get('estimated_work')}
            operations.append(record)
            result=original_execute(q,route,vector)
            record['observed_ms']=result['observed_ms']
            record['signature_sha256']=digest(result['signature'])
            return result
        api.plans,api.execute=plans,execute
        try:
            for q in chunk:
                variants=('engine',) if engine_only else (
                    ('engine','text') if int(digest(q['id'])[:2],16)%2 else ('text','engine'))
                for variant in variants:
                    name=digest(q['id'])[:20]+'.json'
                    target=root/variant/name
                    local.calls=[]
                    operations.clear()
                    vectors.clear()
                    if not target.exists():
                        started=perf_counter()
                        try:
                            if variant=='engine':
                                response=api.run({'question':q['question'],'synthesize':True})
                            else:
                                context=prepare_context(api,q['question'])
                                schema=deepcopy(SCHEMA)
                                if context['sources']:
                                    schema['properties']['citations']['items']['enum']=list(context['sources'])
                                else:
                                    schema['properties']['citations']['maxItems']=0
                                provider=FastProvider(timeout=60)
                                try:
                                    raw=provider.chat([{'role':'system','content':TEXT_SYSTEM+
                                        ' Cite only offered source-map keys.'},
                                        {'role':'user','content':json.dumps({'question':q['question'],'sources':context['sources']})}],
                                        schema=schema,max_tokens=2400)
                                    answer=json.loads(raw['response']['choices'][0]['message']['content'])
                                finally:
                                    provider.close()
                                if set(answer['citations'])-context['sources'].keys():
                                    raise ValueError('Unknown baseline citation')
                                response={'status':'ok','answer':answer,'sources':context['sources']}
                        except Exception as error:
                            response={'status':'run_error','error_type':type(error).__name__,'message':str(error)[:300]}
                        save(target,{'id':q['id'],'category':q['category'],'question':q['question'],
                            'variant':variant,'manifest_sha256':manifest_sha256,'response':response,
                            'wall_ms':(perf_counter()-started)*1000,'model_calls':list(local.calls),
                            'operations':list(operations),
                            'timing_provenance':{'kind':'fresh','evaluation_version':version}})
                        vp=root/'vectors'/variant/name.replace('.json','.npz')
                        vp.parent.mkdir(parents=True,exist_ok=True)
                        np.savez_compressed(vp,**vectors)
                    saved=read(target)
                    validate_prediction_binding(saved,q,variant,manifest_sha256)
                    judged=root/'judgments'/variant/name
                    prediction_sha256=sha(target)
                    input_binding=judgment_binding(manifest_sha256,q,variant,prediction_sha256)
                    if judged.exists():
                        assessment=read(judged)
                        if (assessment.get('input_binding')!=input_binding
                                or assessment.get('prediction_sha256')!=prediction_sha256
                                or assessment.get('id')!=q['id']):
                            raise ValueError('Saved judgment belongs to different frozen inputs')
                    else:
                        local.calls=[]
                        try:
                            assessment=grade(saved['response'],q,variant)
                        except Exception as error:
                            assessment={'grade':'unassessed','failure_stage':'unclear','error_type':type(error).__name__}
                        save(judged,{'id':q['id'],'prediction_sha256':prediction_sha256,
                                     'input_binding':input_binding,'assessment':assessment,
                                     'model_calls':list(local.calls)})
                print(json.dumps({'completed':q['id'],'category':q['category'],
                    'grades':{v:read(root/'judgments'/v/(digest(q['id'])[:20]+'.json'))['assessment']['grade']
                              for v in ('engine','text')
                              if (root/'judgments'/v/(digest(q['id'])[:20]+'.json')).exists()}}),flush=True)
        finally:
            api.close()
    with (patch.object(FastProvider,'request',tracked),patch.object(ThreadPoolExecutor,'submit',inherited_submit),
          ThreadPoolExecutor(max_workers=workers) as pool):
        list(pool.map(worker,[manifest['questions'][i::workers] for i in range(workers)]))
    save(root/'complete.json',{'questions':len(manifest['questions']),'manifest_sha256':manifest_sha256})


def report(root=ROOT, version='v1', result_path=None):
    root=Path(root)
    manifest=read(root/'manifest.json')
    manifest_sha256=sha(root/'manifest.json')
    complete=read(root/'complete.json')
    if (complete.get('manifest_sha256')!=manifest_sha256
            or complete.get('questions')!=len(manifest['questions'])):
        raise ValueError('Completion marker belongs to a different or incomplete manifest')
    rows=[]
    for q in manifest['questions']:
        row={key:q[key] for key in ('id','category','question','subcategory','evidence_mode') if key in q}
        for variant in ('engine','text'):
            name=digest(q['id'])[:20]+'.json'
            target=root/variant/name
            saved=read(target)
            validate_prediction_binding(saved,q,variant,manifest_sha256)
            judgment=read(root/'judgments'/variant/name)
            prediction_sha256=sha(target)
            if (judgment.get('prediction_sha256')!=prediction_sha256
                    or judgment.get('input_binding')!=judgment_binding(
                        manifest_sha256,q,variant,prediction_sha256)
                    or judgment.get('id')!=q['id']):
                raise ValueError('Judgment is bound to different frozen inputs')
            response=saved['response']
            steps=response.get('steps',[])
            known_cost=[c.get('usage',{}).get('cost') for c in saved['model_calls'] if c.get('usage',{}).get('cost') is not None]
            timing=saved.get('timing_provenance',{
                'kind':'fresh','evaluation_version':manifest.get('version','v1')})
            timing_origin=(f"reused from evaluation-{timing.get('evaluation_version','prior')}"
                           if timing.get('kind')=='reused' else 'fresh')
            row[variant]={'grade':judgment['assessment']['grade'],'wall_ms':saved['wall_ms'],
                'known_answer_cost_usd':sum(known_cost),'answer_routes':dict(Counter(s['selected'] for s in steps)),
                'all_routes':dict(Counter(o['selected'] for o in saved['operations'])),
                'chart_mode':response.get('resolution',{}).get('chart_reading',{}).get('status','not_required'),
                'timing_origin':timing_origin}
        rows.append(row)
    def aggregate(subset,variant):
        grades=Counter(r[variant]['grade'] for r in subset)
        timing_origins=sorted({r[variant]['timing_origin'] for r in subset})
        return {'questions':len(subset),'grades':dict(grades),'successes':grades['complete']+grades['correct_refusal'],
            'median_seconds':median(r[variant]['wall_ms'] for r in subset)/1000,
            'known_answer_cost_usd':sum(r[variant]['known_answer_cost_usd'] for r in subset),
            'timing_origin':' / '.join(timing_origins),
            'answer_routes':dict(sum((Counter(r[variant]['answer_routes']) for r in subset),Counter())),
            'all_routes':dict(sum((Counter(r[variant]['all_routes']) for r in subset),Counter()))}
    result={'version':manifest.get('version','v1'),'policy':manifest['policy'],'manifest_sha256':manifest_sha256,
            'timing_provenance':manifest.get('timing_provenance',{
                'engine':'fresh for evaluation-v1','text':'fresh for evaluation-v1'}),
            'overall':{v:aggregate(rows,v) for v in ('engine','text')},
            'categories':{c:{v:aggregate([r for r in rows if r['category']==c],v) for v in ('engine','text')}
                          for c in ('numerical','chart','semantic')},
            'numerical_subcategories':{
                name:{variant:aggregate(subset,variant) for variant in ('engine','text')}
                for name,subset in {
                    'direct_calculation':[r for r in rows if r['category']=='numerical'
                                          and r.get('subcategory')!='semantic_linked_measurement'],
                    'semantic_linked_measurement':[r for r in rows if r['category']=='numerical'
                                                   and r.get('subcategory')=='semantic_linked_measurement'],
                }.items()},
            'rows':rows}
    result_path=Path(result_path or f'docs/results/final-demo-{version}.json')
    save(result_path,result)
    print(json.dumps(result['overall'],indent=2))


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('phase',choices=['freeze','run','report'])
    parser.add_argument('--workers',type=int,choices=[1,2,3],default=2)
    parser.add_argument('--version',choices=['v1','v2'],default='v1')
    parser.add_argument('--output-dir',type=Path,help='Evaluation artifact directory; defaults to evaluation-<version>')
    parser.add_argument('--engine-only',action='store_true',help='Run only fresh engine answers; requires a validated text baseline')
    parser.add_argument('--reuse-text-from',type=Path,help='Completed evaluation directory whose validated text baseline is reused')
    args=parser.parse_args()
    root=evaluation_root(args.version,args.output_dir)
    {'freeze':lambda:freeze(args.workers,root,args.version),
     'run':lambda:run(args.workers,root,args.version,args.engine_only,args.reuse_text_from),
     'report':lambda:report(root,args.version)}[args.phase]()
