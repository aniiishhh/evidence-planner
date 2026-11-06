"""Focused presentation contracts: real programs, source modes, and fair comparisons."""

import json
from types import SimpleNamespace

import pytest

from evidence_planner.revamp.chart_metadata import stored_chart_context, structural_request
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.presentation import compare_routes, public_workload


def test_public_examples_never_expose_scoring_or_route_hints(tmp_path):
    path=tmp_path/'data/revamp/corpus-v1/qa/final-demo-v1.json'
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps({'status':'candidate','questions':[
        {'id':'one','category':'chart','question':'What are the axis variables?',
         'reference':{'answer':'secret reference'},'route_hint':'P05','evidence_mode':'metadata'}]}))
    result=public_workload(tmp_path)
    assert result['count']==1
    assert set(result['examples'][0])=={'id','category','question','evidence_mode'}
    assert result['status']=='candidate'


def test_structural_metadata_does_not_authorize_visual_comparisons():
    assert structural_request('Which variables are plotted on the horizontal and vertical axes?')
    assert structural_request('Which series labels appear in the legend?')
    assert not structural_request('Which series has the highest success rate?')
    assert not structural_request('How does success change across the shown categories?')


def test_metadata_path_supplies_citable_fields_and_refuses_missing_scale():
    region={'id':'region:r','kind':'region','paper_id':'p',
            'data':{'original_caption':'Training study'}}
    record={'id':'figure:r','data':{'axes':[{'label':'Training examples','side':'bottom'},
        {'label':'Success (%)','side':'left'}],'series':[{'label':'Agent A'}]}}
    api=SimpleNamespace(store=SimpleNamespace(get=lambda key:record),
        native=SimpleNamespace(regions={'region:r':region}),
        source=lambda r,rd:{'paper_id':'p','region_id':'region:r'})
    result={'evidence':[]}
    info=stored_chart_context(api,'Which variables are plotted on the axes?',result,['region:r'])
    assert info['status']=='metadata_only' and info['images']==[]
    assert result['evidence'][0]['source']['region_id']=='region:r'
    assert 'Training examples' in result['evidence'][0]['text']
    assert stored_chart_context(api,'Which scale is used on the horizontal axis?',{'evidence':[]},['region:r']) is None


def test_comparison_includes_selected_and_excludes_reference_unless_requested():
    query=RetrievalQuery(question='Find evidence',kind='semantic')
    calls=[]
    def execute(q,route,vector):
        calls.append(route)
        return {'signature':{'evidence':['same']},'observed_ms':{'P05':2,'P06':1,'P05_SCAN':99}[route],
                'work':{},'vector_work':{}}
    plans=[{'id':r,'eligible':True} for r in ('P05','P06','P05_SCAN')]
    api=SimpleNamespace(execute=execute)
    result=compare_routes(api,query,plans,'P05',{'evidence':['same']})
    assert set(calls)=={'P05','P06'}
    assert result['fastest']=='P06' and result['regret']==2
    assert not result['within_20_percent'] and result['equivalent_outputs']
    assert result['selected_benchmark_ms']==2


def test_disagreeing_alternatives_are_not_presented_as_a_valid_comparison():
    api=SimpleNamespace(execute=lambda *args:{'signature':{'evidence':['different']},
                        'observed_ms':1,'work':{},'vector_work':{}})
    with pytest.raises(RuntimeError,match='disagree'):
        compare_routes(api,RetrievalQuery(question='q',kind='semantic'),
                       [{'id':'P05','eligible':True}],'P05',{'evidence':['expected']})
