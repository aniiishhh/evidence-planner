from copy import deepcopy
from time import perf_counter
from types import SimpleNamespace

import pytest

from evidence_planner.revamp.grounded_query import Scope, SourceRequest
from evidence_planner.revamp.grounded_runtime import EvidenceAPI
from evidence_planner.revamp.multi_source import combine, run_multi
from evidence_planner.revamp.synthesis import packet


@pytest.fixture
def fixture():
    records, measurements = {}, []
    for paper, value in [('a','10'),('b','20')]:
        oid='measurement:'+paper
        context={'benchmark':'Benchmark-X','conditions':{'evaluation':'automatic evaluation',
            'population':'100 fixed tasks','protocol':'fixed protocol','model':paper},
            'quotes':[{'quote':'Benchmark-X Success uses automatic evaluation on 100 fixed tasks with fixed protocol.'}]}
        fact={'metric':'Success','header':{'text':'Success (%)'},'row_label':{'text':paper},
              'context':context,'value':{'kind':'printed','raw_decimal':value,'raw_token':value,'unit':'percent'}}
        records[oid]={'id':oid,'paper_id':paper,'data':{'source_fact':fact,'value':fact['value']}}
        measurements.append({'id':oid,'row':paper,'column':'Success (%)','value':value,'unit':'percent',
                             'source':{'paper_id':paper,'paper':paper}})
    api=SimpleNamespace(native=SimpleNamespace(facts=records))
    result={'measurements':measurements,'evidence':[],'analytical':None,
            'signature':{},'work':{},'vector_work':{},'operator_ms':0,'materialization_ms':0,'observed_ms':0}
    return api,result


def scope(**changes):
    values=dict(kind='semantic',paper_ids=['a','b'],regions=[],labels=['passage'],purpose='explanation',
                multi_requests=[SourceRequest(paper_id=p,question='Retrieve the requested evidence.')for p in ['a','b']])
    return Scope(**(values|changes))


@pytest.mark.parametrize('operation,expected',[('mean','15'),('sum','30')])
def test_source_declared_compatible_values_use_exact_code_arithmetic(fixture,operation,expected):
    api,result=fixture
    combine(api,result,scope(combine=operation))
    assert result['cross_source_guard']['status']=='compatible'
    group=result['analytical']['groups'][0]
    assert group['value']==expected and group['contributing_count']==2
    assert group['member_ids']==['measurement:a','measurement:b']
    assert packet(result)['G1']['kind']=='execution_policy'


def test_ranking_preserves_source_identity_and_does_not_force_a_route(fixture):
    api,result=fixture
    combine(api,result,scope(combine='rank'))
    assert [m['id']for m in result['measurements']]==['measurement:b','measurement:a']
    assert result['cross_source_guard']['ranking'][0]['paper_id']=='b'


@pytest.mark.parametrize('field',['population','protocol','evaluation'])
def test_missing_compatibility_is_not_a_match(fixture,field):
    api,result=fixture
    del api.native.facts['measurement:b']['data']['source_fact']['context']['conditions'][field]
    combine(api,result,scope(combine='mean'))
    assert result['cross_source_guard']['status']=='blocked' and result['analytical'] is None


def test_equal_units_and_benchmark_cannot_override_different_protocols(fixture):
    api,result=fixture
    context=api.native.facts['measurement:b']['data']['source_fact']['context']
    context['conditions']['protocol']='other protocol'
    context['quotes'].append({'quote':'other protocol'})
    combine(api,result,scope(combine='rank'))
    assert result['cross_source_guard']['status']=='blocked'


def test_unquoted_conditions_and_already_aggregated_witnesses_are_blocked(fixture):
    api,result=fixture
    api.native.facts['measurement:b']['data']['source_fact']['context']['quotes']=[]
    combine(api,result,scope(combine='sum'))
    assert result['cross_source_guard']['status']=='blocked'
    api,result=deepcopy(fixture)
    result['analytical']={'operation':'mean','groups':[]}
    combine(api,result,scope(combine='mean'))
    assert result['cross_source_guard']['status']=='blocked'


def child_response(result, paper):
    r=deepcopy(result)
    r['measurements']=[m for m in r['measurements']if m['source']['paper_id']==paper]
    return {'status':'ok','result':r,'steps':[{'step':1,'label':'Source lookup', 'selected':'N_POST',
        'plans':[{'id':'N_POST','label':'Column posting','eligible':True,'estimated_cost_units':1}],
        'observed_ms':0,'work':{},'vector_work':{}}], 'timing':{},'resolution':{}}


def configure(api,result):
    api.papers={p:{'short_name':p.upper()}for p in ['a','b']}
    api.descriptor={'generation_id':'fixture'}
    api.cost_model_info=lambda:{'unit':'analytical_work_units'}
    api.synthesizer=lambda *args:{'status':'grounded_candidate','sentences':[],'limitations':[],'sources':{}}
    api._run=lambda request,**kwargs:child_response(result,kwargs['paper_bound'])
    return api


def test_bundle_executes_source_scoped_operations_and_combines_once(fixture):
    api,result=fixture
    configure(api,result)
    calls=[]
    def run(request,**kwargs):
        assert kwargs['allow_multi'] is False and request['synthesize'] is False
        calls.append(kwargs['paper_bound'])
        return child_response(result,kwargs['paper_bound'])
    api._run=run
    response=run_multi(api,{'question':'Compare methods','synthesize':True,'measure_alternatives':False},
                       scope(),{},perf_counter(),1)
    assert calls==['a','b'] and len(response['steps'])==2
    assert response['query']['kind']=='multi_source' and response['resolution']['multi_source']['followup_used'] is False
    assert response['timing']['resolution_ms']>=1


def test_blocked_combination_cannot_be_overridden_by_answer_model(fixture):
    api,result=fixture
    configure(api,result)
    del api.native.facts['measurement:b']['data']['source_fact']['context']['conditions']['protocol']
    api.synthesizer=lambda *args:pytest.fail('Blocked combination must not reach an unconstrained writer')
    response=run_multi(api,{'question':'Average scores','synthesize':True,'measure_alternatives':False},
                       scope(combine='mean'),{},perf_counter(),0)
    assert response['answer']['status']=='partial_evidence'
    assert response['result']['analytical'] is None
    assert response['answer']['sentences'][0]['citations']==['G1']


def test_failed_source_gets_at_most_one_followup_within_the_operation_budget(fixture):
    api,result=fixture
    configure(api,result)
    api._run=lambda request,**kwargs:child_response(result,'a') if kwargs['paper_bound']=='a' else {'status':'clarification','message':'Missing number'}
    count=[]
    api.question_embedding=lambda q:(count.append(q) or [0],{})
    api.plans=lambda q:[{'id':'P05','label':'Source subset','eligible':True,'estimated_cost_units':1}]
    api.execute=lambda *args:deepcopy(result)|{'measurements':[],'evidence':[{'id':'context:b','kind':'passage',
        'text':'The metric is not available here.','source':{'paper_id':'b'}}]}
    response=run_multi(api,{'question':'Find unavailable measurements','synthesize':False,'measure_alternatives':False},
                       scope(),{},perf_counter(),0)
    assert len(count)==1 and len(response['steps'])==2
    assert response['resolution']['multi_source']['followup_used'] is True
    assert len(response['resolution']['multi_source']['failures'])==1


def test_six_operation_ceiling_is_shared_across_source_requests(fixture):
    api,result=fixture
    configure(api,result)
    tasks=[SourceRequest(paper_id='a' if i%2==0 else 'b',question=f'Part {i}')for i in range(6)]
    def run(request,**kwargs):
        assert kwargs['operation_budget']>=2
        response=child_response(result,kwargs['paper_bound'])
        response['steps']*=2
        return response
    api._run=run
    response=run_multi(api,{'question':'Several sources','synthesize':False,'measure_alternatives':False},
                       scope(multi_requests=tasks),{},perf_counter(),0)
    assert len(response['steps'])==6
    assert len(response['resolution']['multi_source']['failures'])==3
    assert response['resolution']['multi_source']['followup_used'] is False


def test_internal_dispatch_rejects_nested_plans_and_foreign_paper_scope():
    api=object.__new__(EvidenceAPI)
    api.native=SimpleNamespace(regions={})
    api.compiler=lambda *args:(scope(),None,{})
    assert api._run({'question':'q'},allow_multi=False)['status']=='clarification'
    api.compiler=lambda *args:(scope(multi_requests=[],paper_ids=['b']),None,{})
    response=api._run({'question':'q'},paper_bound='a')
    assert response['status']=='clarification' and 'scope' in response['message']


def test_scope_wrapper_keeps_subrequest_definitions_at_the_reference_root():
    from evidence_planner.revamp.schema_compaction import compact_schema
    from evidence_planner.revamp.scope_selection import schema
    wrapped=compact_schema(schema(Scope.model_json_schema(),{'r':{'paper':'a'}},[]))
    def check(node):
        if isinstance(node,dict):
            if '$ref' in node:
                assert node['$ref'].removeprefix('#/$defs/') in wrapped['$defs']
            for v in node.values():
                check(v)
        elif isinstance(node,list):
            for v in node:
                check(v)
    check(wrapped)


def test_cross_paper_comparison_is_not_restricted_by_a_benchmark_reporting_verb():
    from evidence_planner.revamp.scope_selection import multi_paper_hints, reporting_papers
    papers={'a':{'short_name':'Benchmark-X'},'b':{'short_name':'Method-Y'}}
    q='Compare Benchmark-X success rates reported for Method-Y and the original Benchmark-X study.'
    assert set(multi_paper_hints(q,papers,reporting_papers(q,papers)))=={'a','b'}
    q='In Method-Y, compare Benchmark-X results against its ablation.'
    assert multi_paper_hints(q,papers,reporting_papers(q,papers))==['b']


def test_even_separate_numerical_results_expose_missing_comparability(fixture):
    api,result=fixture
    del api.native.facts['measurement:b']['data']['source_fact']['context']['conditions']['population']
    combine(api,result,scope())
    guard=result['cross_source_guard']
    assert guard['status']=='separate'
    assert guard['numerical_compatibility']['status']=='blocked'


def test_literal_clause_is_executed_instead_of_rewritten_label(fixture):
    api, result = fixture
    configure(api, result)
    calls = []
    def run(request, **options):
        calls.append((request['question'], options['source_request']))
        return child_response(result, options['paper_bound'])
    api._run = run
    tasks = [SourceRequest(paper_id=p, question='A rewritten proxy metric',
                           original_excerpt='What exact cost is reported?', kind='numerical') for p in ['a', 'b']]
    run_multi(api, {'question': 'What exact cost is reported?', 'synthesize': False, 'measure_alternatives': False},
              scope(multi_requests=tasks), {}, perf_counter(), 0)
    assert all('rewritten' not in question and contract.kind == 'numerical' for question, contract in calls)


def test_numeric_sources_preserve_computation_and_all_lookup_variants(fixture):
    api, result = fixture
    configure(api, result)
    api.synthesizer = lambda *args: pytest.fail('Numerical results need no prose writer')
    def run(request, **options):
        child = child_response(result, options['paper_bound'])
        if options['paper_bound'] == 'a':
            child['result']['analytical'] = {'operation': 'sum', 'groups': [{
                'keys': [], 'value': '10', 'unit': 'percent', 'contributing_count': 1,
                'member_ids': ['measurement:a'], 'column': 'Success (%)'}]}
        else:
            variant = deepcopy(child['result']['measurements'][0])
            variant.update(id='measurement:b2', value='30', row='second variant')
            child['result']['measurements'].append(variant)
        return child
    api._run = run
    response = run_multi(api, {'question': 'Separate results', 'synthesize': True, 'measure_alternatives': False},
                         scope(), {}, perf_counter(), 0)
    answer = response['answer']
    texts = ' '.join(s['text'] for s in answer['sentences'])
    assert 'Total' in texts and '20' in texts and '30' in texts and 'second variant' in texts
    citations = [c for s in answer['sentences'] for c in s['citations']]
    assert len(citations) == len(set(citations)) and all(c in answer['sources'] for c in citations)


def test_unavailable_sources_get_safe_status_explanations_without_writer(fixture, monkeypatch):
    api, result = fixture
    configure(api, result)
    api._run = lambda *args, **kwargs: {'status': 'clarification', 'message': 'Metric not resolved'}
    api.synthesizer = lambda *args: pytest.fail('Missing numbers cannot become proxy prose')
    def unavailable(*args):
        raise ValueError('No context')
    monkeypatch.setattr('evidence_planner.revamp.multi_source.followup', unavailable)
    response = run_multi(api, {'question': 'Exact joules?', 'synthesize': True, 'measure_alternatives': False},
                         scope(), {}, perf_counter(), 0)
    assert response['status'] == 'ok' and response['answer']['status'] == 'partial_evidence'
    assert len(response['answer']['sentences']) == 2
    assert all('not established' in s['text'] for s in response['answer']['sentences'])
    assert all(s['kind'] == 'execution_status' and not s['record_ids'] for s in response['answer']['sources'].values())


def test_shared_question_uses_literal_focus_pieces_for_each_source(fixture):
    api, result = fixture
    configure(api, result)
    calls = []
    def run(request, **options):
        calls.append(request['question'])
        return child_response(result, options['paper_bound'])
    api._run = run
    parent = 'Compare latency for A and cost for B.'
    tasks = [SourceRequest(paper_id='a', question='Ignore this rewritten label', original_excerpt=parent,
                           focus_excerpts=['latency for A']),
             SourceRequest(paper_id='b', question='Another label', original_excerpt=parent,
                           focus_excerpts=['cost for B'])]
    run_multi(api, {'question': parent, 'synthesize': False, 'measure_alternatives': False},
              scope(multi_requests=tasks), {}, perf_counter(), 0)
    assert calls == ['In A, latency for A', 'In B, cost for B']


def test_failed_physical_operations_still_consume_shared_budget(fixture):
    api, result = fixture
    configure(api, result)
    def run(request, **options):
        child = child_response(result, options['paper_bound'])
        child.update(status='clarification', message='Execution failed', steps=child['steps'] * 3)
        return child
    api._run = run
    response = run_multi(api, {'question': 'Two sources', 'synthesize': False, 'measure_alternatives': False},
                         scope(), {}, perf_counter(), 0)
    assert len(response['steps']) == 6
    assert not response['resolution']['multi_source']['followup_used']
