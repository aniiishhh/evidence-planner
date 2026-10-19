"""Route ranking must remain independent of held-out timings and QA answers."""

import importlib.util
from copy import deepcopy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from evidence_planner.revamp import cost_regression, native_costs


def test_context_correction_preserves_route_order_and_scales_predictions():
    names=list(native_costs.FEATURES)
    weights=np.zeros(len(names))
    weights[names.index('N_POST')]=3
    weights[names.index('N_ORDER')]=6
    prior={'model_family':'nonnegative_linear','features':names,'weights':weights.tolist()}
    model={'model_family':'context_calibrated_prior_log','features':names,'prior':prior,
           'context_indices':[names.index('selected_rows')], 'shrinkage':1,
           'context_model':{'model_family':'extra_trees_log','trees':[{
               'left':[-1],'right':[-1],'feature':[-2],'threshold':[-2],'value':[np.log(2)]}]}}
    results=[]
    for route in ('N_POST','N_ORDER'):
        x=np.zeros(len(names))
        x[names.index(route)]=1
        x[names.index('selected_rows')]=10
        results.append(cost_regression.predict(model,x))
    assert np.allclose(results,[6,12])
    assert results[0]<results[1]


def test_idle_state_is_bounded_and_does_not_include_future_execution(monkeypatch):
    api = SimpleNamespace(_last_operator_finished=10)
    monkeypatch.setattr(native_costs,'perf_counter',lambda:10.02)
    assert np.isclose(native_costs.runtime_state(api)['operator_idle_seconds'],.02)
    monkeypatch.setattr(native_costs,'perf_counter',lambda:100)
    assert native_costs.runtime_state(api)['operator_idle_seconds']==1
    assert native_costs.runtime_state(SimpleNamespace())['operator_idle_seconds']==0


def load_study(monkeypatch):
    monkeypatch.syspath_prepend(str(Path('scripts').resolve()))
    spec = importlib.util.spec_from_file_location('improve_estimator_v2',Path('scripts/improve_estimator_v2.py'))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def make_rows():
    rows=[]
    for split,counts in [('train',[1,5,20,80]),('tune',[3,30]),('test',[4,40])]:
        for n in counts:
            plans=[]
            for route,ms in [('N_POST',.2+n*.02),('N_ORDER',.3+n*.005)]:
                work=dict.fromkeys(native_costs.FEATURES,0)
                work[route]=1
                work['selected_rows']=n
                work['selection_count']=1
                work['posted' if route=='N_POST' else 'covered']=n
                work['op_aggregate']=1
                plans.append({'id':route,'features':[work[f] for f in native_costs.FEATURES],'median_ms':ms})
            rows.append({'id':f'{split}:{n}','question_id':f'{split}:{n}','category':'numerical',
                         'track':'qa','split':split,'state':'warm','group':f'{split}:{n}',
                         'plans':plans,'error':None,'feature_planning_ms':.1})
    return rows


def test_heldout_timings_cannot_change_fit_or_model_selection(monkeypatch):
    module=load_study(monkeypatch)
    rows=make_rows()
    weights=np.zeros(len(native_costs.FEATURES))
    for field,value in [('N_POST',.2),('N_ORDER',.3),('posted',.02),('covered',.005)]:
        weights[native_costs.FEATURES.index(field)]=value
    prior={'model_family':'nonnegative_linear','features':list(native_costs.FEATURES),
           'weights':weights.tolist()}
    monkeypatch.setattr(module,'read',lambda path:prior)
    first,scores=module.choose_model(rows)
    altered=deepcopy(rows)
    for row in altered:
        if row['split']=='test':
            for plan in row['plans']:
                plan['median_ms']=10000 if plan['id']=='N_ORDER' else .00001
    second,new_scores=module.choose_model(altered)
    assert first==second and scores==new_scores


def test_route_choice_uses_predicted_cost_and_reports_actual_regret(monkeypatch):
    module=load_study(monkeypatch)
    rows=make_rows()[-1:]
    weights=np.zeros(len(native_costs.FEATURES))
    weights[native_costs.FEATURES.index('N_POST')]=1
    weights[native_costs.FEATURES.index('N_ORDER')]=2
    checks=module.assess(rows,{'model_family':'nonnegative_linear','weights':weights.tolist()})
    assert checks[0]['selected']=='N_POST'
    assert checks[0]['fastest']=='N_ORDER'
    assert checks[0]['regret']>1

def test_all_routes_share_activity_snapshot_even_when_planning_takes_time(monkeypatch):
    from evidence_planner.revamp import cost_features
    from evidence_planner.revamp.grounded_runtime import EvidenceAPI
    from evidence_planner.revamp.logical import RetrievalQuery

    clock=[10.2]
    monkeypatch.setattr(native_costs,'perf_counter',lambda:clock[0])
    weights=np.zeros(len(native_costs.FEATURES))
    weights[native_costs.FEATURES.index('P05')]=1
    weights[native_costs.FEATURES.index('P06')]=1.3
    prior={'model_family':'nonnegative_linear','features':list(native_costs.FEATURES),
           'weights':weights.tolist(),'idle_calibration':{'route_factors':{'P05':5,'P06':2},
                'active_seconds':.05,'idle_seconds':1}}
    model={'model_family':'context_calibrated_prior_log','features':list(native_costs.FEATURES),
           'prior':prior,'context_indices':[native_costs.FEATURES.index('selected_rows')],
           'shrinkage':1,'context_model':{'model_family':'extra_trees_log','trees':[{
               'left':[-1],'right':[-1],'feature':[-2],'threshold':[-2],'value':[0]}]}}
    api=SimpleNamespace(cost_model=model,_last_operator_finished=10,eligible_vectors=lambda q:[])
    monkeypatch.setattr(cost_features,'retrieval_profile',lambda *args:{'eligible':0})
    def work(api,q,route,**kwargs):
        clock[0]+=.3
        values=dict.fromkeys(native_costs.FEATURES,0)
        values[route]=1
        return values
    monkeypatch.setattr(native_costs,'work',work)
    plans=EvidenceAPI.plans(api,RetrievalQuery(question='probe',kind='semantic'))
    gaps=[p['estimated_work']['operator_idle_seconds'] for p in plans]
    assert np.allclose(gaps,[.2,.2])
    fraction=(.2-.05)/.95
    assert np.isclose(plans[0]['estimated_ms'],1*(1+4*fraction))
    assert np.isclose(plans[1]['estimated_ms'],1.3*(1+fraction))
    assert all(isinstance(p['estimated_ms'],float) for p in plans)
