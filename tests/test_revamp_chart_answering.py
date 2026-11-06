import hashlib
import json
import threading
from types import SimpleNamespace

import pytest

from evidence_planner.revamp.chart_answering import VISION_MODEL, candidates, read_chart_context
from evidence_planner.revamp.logical import RetrievalQuery
from evidence_planner.revamp.resources import EvidenceResources
from evidence_planner.revamp.semantic_review import review_answer
from evidence_planner.revamp.source_context import SourceContext
from evidence_planner.revamp.synthesis import packet


@pytest.fixture
def fixture():
    regions = {f'region:{i}': {'id': f'region:{i}', 'kind': 'region', 'paper_id': 'p',
               'data': {'visual_kind': 'chart', 'original_caption': 'A chart'}} for i in range(3)}
    figures = {'figure:'+str(i): {'id': 'figure:'+str(i), 'data': {
        'panels': [{'id': 'p0', 'label': 'Comparison', 'chart_type': 'line', 'bbox': [0,0,1,1]}],
        'axes': [], 'series': [{'label': 'Model-X', 'panel_id': 'p0'}]}} for i in range(3)}
    api = SimpleNamespace(native=SimpleNamespace(regions=regions, source_context=SourceContext([])),
        store=SimpleNamespace(get=figures.__getitem__), source_crop=lambda rid: b'source-png-'+rid.encode(),
        source=lambda record, rd: {'paper_id': record['paper_id'], 'region_id': record['id'], 'crop_url': '/api/crop'})
    query = RetrievalQuery(question='How does performance change?', kind='semantic', labels=('figure',),
                           paper_ids=('p',), region_ids=('region:0',))
    result = {'evidence': [], 'measurements': [], 'analytical': None}
    return api, query, result


def provider(response, calls):
    class FakeProvider:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, messages, **kwargs):
            calls.append((messages, kwargs))
            return {'response': {'choices': [{'message': {'content': json.dumps(response)}}]}, 'replayed': False}
    return FakeProvider


def observation(**changes):
    return dict(region_id='region:0', panel_ids=['p0'], kind='trend', text='Performance rises as sample size increases.') | changes


@pytest.mark.parametrize("kind", ["semantic", "hybrid"])
def test_source_images_are_attached_and_only_qualitative_evidence_is_added(fixture, kind):
    api, query, result = fixture
    query = query.model_copy(update={"kind": kind})
    calls=[]
    info, images = read_chart_context(api, query.question, query, result,
        provider_factory=provider({'observations': [observation()], 'unreadable_regions': []}, calls))
    assert info['status']=='ok' and len(calls)==1
    assert calls[0][1]['model']==VISION_MODEL
    content=calls[0][0][1]['content']
    assert any(c['type']=='image_url' and c['image_url']['url'].startswith('data:image/png;base64,') for c in content)
    assert 'raw' not in info['images'][0]
    assert images[0]['sha256']==hashlib.sha256(images[0]['raw']).hexdigest()
    evidence=result['evidence'][0]
    assert evidence['kind']=='visual_observation' and 'not a verbatim paper quote' in evidence['text']
    assert result['measurements']==[] and result['analytical'] is None
    assert packet(result)['S1']['image_sha256']==images[0]['sha256']


def test_numeric_entity_and_setting_labels_are_resolved_without_allowing_measured_values(fixture):
    from evidence_planner.revamp.chart_answering import label_aliases, render_observation

    figure = {'panels': [], 'series': [{'label': 'Qwen-7B', 'panel_id': 'p0'}], 'axes': [
        {'side': 'x', 'label': 'Training size', 'ticks': [{'text': '64', 'word_ids': ['source-word']}]},
        {'side': 'left', 'label': 'Score', 'ticks': [{'text': '87.6', 'word_ids': ['score-tick']}]}]}
    aliases = label_aliases(figure)
    assert [v['text'] for v in aliases.values()] == ['Qwen-7B', '64']
    chart = dict(figure, label_aliases=aliases)
    assert render_observation('[[L0]] has its largest advantage at setting [[L1]].', chart) == 'Qwen-7B has its largest advantage at setting 64.'
    with pytest.raises(ValueError, match='numerical values'):
        render_observation('Qwen-7B scores 7.', chart)
    with pytest.raises(ValueError, match='unknown label'):
        render_observation('[[L99]] is higher.', chart)


def test_node_category_labels_are_available_as_checked_aliases():
    from evidence_planner.revamp.chart_answering import label_aliases, render_observation

    figure = {'panels': [], 'series': [], 'nodes': [
        {'id': 'n0', 'label': '3'}, {'id': 'n1', 'label': '4'}]}
    aliases = label_aliases(figure)
    assert aliases == {
        'L0': {'text': '3', 'role': 'category_label', 'node_id': 'n0'},
        'L1': {'text': '4', 'role': 'category_label', 'node_id': 'n1'},
    }
    assert render_observation('[[L0]] is larger than [[L1]].', {
        **figure, 'label_aliases': aliases}) == '3 is larger than 4.'


def test_panel_check_trace_can_supply_checked_visual_evidence_if_observations_are_omitted(fixture):
    api, query, result = fixture
    figure = api.store.get('figure:0')['data']
    figure['axes'] = [{'side': 'x', 'label': 'k', 'ticks': [
        {'text': '1', 'word_ids': ['tick-1']}, {'text': '50', 'word_ids': ['tick-50']}]}]
    trace = 'Recall rises from [[L2]] toward [[L3]], with steeper gains early and a flatter rise later.'
    reading = {'observations': [], 'panel_checks': [{
        'region_id': 'region:0', 'panel_id': 'p0', 'horizontal_variable': 'k',
        'vertical_variable': 'Recall', 'legend_mapping': 'single line',
        'comparison_trace': trace}], 'visible_labels': [{
            'region_id': 'region:0', 'panel_id': 'p0', 'role': 'horizontal_setting', 'text': '50'}],
        'unreadable_regions': [],
        'category_checks': {}}
    info, images = read_chart_context(api, query.question, query, result,
                                      provider_factory=provider(reading, []))
    assert info['status'] == 'ok' and images
    assert len(info['panel_trace_fallbacks']) == 1
    evidence = result['evidence'][-1]
    assert evidence['kind'] == 'visual_observation'
    assert evidence['image_sha256'] == images[0]['sha256']
    assert evidence['source']['region_id'] == 'region:0'
    assert evidence['panel_ids'] == ['p0']
    assert 'from 1 toward 50' in evidence['text']
    reading['unreadable_regions'] = ['region:0']
    fresh = {'evidence': [], 'measurements': [], 'analytical': None}
    unreadable, _ = read_chart_context(api, query.question, query, fresh,
                                      provider_factory=provider(reading, []))
    assert not unreadable['panel_trace_fallbacks']
    assert not any(item.get('kind') == 'visual_observation' for item in fresh['evidence'])


def test_panel_check_trace_cannot_introduce_unaliased_measurements(fixture):
    api, query, result = fixture
    trace = 'Recall rises to 0.46 at k=50 and then declines.'
    reading = {'observations': [], 'panel_checks': [{
        'region_id': 'region:0', 'panel_id': 'p0', 'horizontal_variable': 'k',
        'vertical_variable': 'Recall', 'legend_mapping': 'single line',
        'comparison_trace': trace}], 'visible_labels': [{
            'region_id': 'region:0', 'panel_id': 'p0', 'role': 'horizontal_setting', 'text': '50'}],
        'unreadable_regions': [],
        'category_checks': {}}
    info, images = read_chart_context(api, query.question, query, result,
                                      provider_factory=provider(reading, []))
    assert info['status'] == 'unavailable' and not images
    assert not result['evidence']
    assert info['rejected_observations'][0]['reason'].startswith('Panel check trace:')


def test_metadata_context_keeps_each_of_three_candidate_charts_separate(fixture):
    from evidence_planner.revamp.chart_metadata import stored_chart_context

    api, _, _ = fixture
    regions, figures = {}, {}
    for i in range(3):
        rid = f'region:{i}'
        regions[rid] = {'id': rid, 'kind': 'region', 'paper_id': 'p',
                        'data': {'original_caption': f'Figure {i}: study chart'}}
        figures[f'figure:{i}'] = {'id': f'figure:{i}', 'data': {
            'panels': [], 'series': [], 'axes': [
                {'side': 'x', 'label': f'Horizontal {i}'},
                {'side': 'left', 'label': f'Vertical {i}'}]}}
    api.native.regions = regions
    api.store = SimpleNamespace(get=figures.__getitem__)
    api.source = lambda record, rd: {'paper_id': record['paper_id'], 'region_id': record['id']}
    result = {'evidence': []}
    info = stored_chart_context(api, 'What are the horizontal and vertical axis labels?', result,
                                list(regions))
    assert info['status'] == 'metadata_only'
    assert [record['source']['region_id'] for record in result['evidence']] == list(regions)
    assert all(record['source']['region_id'] in record['text'] for record in result['evidence'])
    assert all(f'Horizontal {i}' in result['evidence'][i]['text'] for i in range(3))


def test_image_read_setting_can_correct_a_stale_tick_without_authorizing_arbitrary_values(fixture):
    api, query, result = fixture
    response = {'observations': [observation(text='The curve is highest at setting 50.')],
        'unreadable_regions': [], 'visible_labels': [
            {'region_id': 'region:0', 'panel_id': 'p0', 'role': 'horizontal_setting', 'text': '50'}]}
    info, images = read_chart_context(api, query.question, query, result,
                                     provider_factory=provider(response, []))
    assert info['status'] == 'ok' and images[0]['visible_labels'][0]['text'] == '50'
    assert 'setting 50' in result['evidence'][0]['text']
    response['observations'][0]['text'] = 'The reward is 87.6.'
    info, _ = read_chart_context(api, query.question, query, {'evidence': []},
                                provider_factory=provider(response, []))
    assert info['status'] == 'unavailable'


def test_same_paper_axis_reranking_rescues_a_misleading_caption_and_excludes_foreign_papers():
    from evidence_planner.revamp.chart_answering import rank_chart_candidates

    regions = {rid: {'paper_id': paper, 'data': {'visual_kind': 'chart', 'original_caption': caption}}
        for rid, paper, caption in [('region:wrong', 'p', 'Target versus baseline'),
            ('region:right', 'p', 'Other neighboring caption'), ('region:foreign', 'elsewhere', 'Target versus baseline')]}
    figures = {'figure:'+name: {'data': {'axes': [{'label': label}], 'panels': [], 'series': []}}
               for name, label in [('wrong', 'Unrelated experiment'), ('right', 'Target versus baseline'),
                                   ('foreign', 'Target versus baseline')]}
    api = SimpleNamespace(native=SimpleNamespace(regions=regions))
    query = SimpleNamespace(paper_ids=('p',))
    ranked, info = rank_chart_candidates(api, 'Compare Target versus baseline', query, ['region:wrong'],
                                         SimpleNamespace(get=figures.__getitem__))
    assert ranked == ['region:right', 'region:wrong']
    assert info['expanded_regions'] == ['region:right']
    assert 'region:foreign' not in ranked


def test_chart_rescue_does_not_replace_an_explicit_parameter_with_another_experiment():
    from evidence_planner.revamp.chart_answering import rank_chart_candidates

    regions = {f'region:{name}': {'paper_id': 'p', 'data': {'visual_kind': 'chart'}}
               for name in ['seed', 'wrong', 'right']}
    figures = {f'figure:{name}': {'data': {'panels': [{'label': label}]}}
               for name, label in [('seed', 'k=0 unrelated'), ('wrong', 'k=1 target baseline'),
                                   ('right', 'k=0 target baseline')]}
    api = SimpleNamespace(native=SimpleNamespace(regions=regions))
    ranked, _ = rank_chart_candidates(api, 'target baseline at k=0', SimpleNamespace(paper_ids=('p',)),
                                      ['region:seed'], SimpleNamespace(get=figures.__getitem__))
    assert ranked[0] == 'region:right'
    assert 'region:wrong' not in ranked


def test_bad_scalar_does_not_discard_other_valid_chart_observations(fixture):
    api, query, result = fixture
    response = {'observations': [observation(), observation(text='The score is 87.6.')], 'unreadable_regions': []}
    info, images = read_chart_context(api, query.question, query, result, provider_factory=provider(response, []))
    assert info['status'] == 'ok' and images and len(result['evidence']) == 1
    assert len(info['rejected_observations']) == 1
    assert '87.6' not in result['evidence'][0]['text']


@pytest.mark.parametrize('repair_ok', [True, False])
@pytest.mark.parametrize('is_visual', [True, False])
def test_writer_gets_only_one_checked_wording_repair(repair_ok, is_visual):
    from evidence_planner.revamp.synthesis import synthesize

    calls = []
    evidence = {'id': 'v', 'kind': 'visual_observation' if is_visual else 'passage', 'text': 'Multi-turn Action rises faster than One-turn Action.',
                'source': {}, 'image_sha256': 'hash', 'panel_ids': ['p'], 'observation_kind': 'comparison'}

    class Writer:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, messages, **kwargs):
            calls.append(messages)
            payload = json.loads(messages[1]['content'])
            span = next(iter(payload['support_spans']['S1']))
            good = repair_ok and len(calls) == 2
            text = evidence['text'] if good else 'Multi-turn Action scores 99.'
            return {'response': {'choices': [{'message': {'content': json.dumps({'sentences': [
                {'text': text, 'supports': [{'source': 'S1', 'span': span}]}], 'limitations': []})}}]},
                'replayed': False}

    answer = synthesize('How do the methods compare?', {'evidence': [evidence], 'measurements': []},
                        'generation', provider_factory=Writer)
    assert len(calls) == 2
    assert answer['status'] == ('grounded_candidate' if repair_ok else 'rejected_unsupported_output')
    assert '99' not in ' '.join(s['text'] for s in answer['sentences'])


def test_native_chart_labels_are_literal_and_limited_to_the_source_crop():
    from evidence_planner.revamp.chart_answering import native_chart_labels

    records = {'a': {'data': {'page': 2, 'bbox_pdf_top_left': [10, 10, 30, 30]}},
               'source_page:p:2': {'data': {'words': [
                   {'id': 'inside', 'text': '51.96', 'bbox_pdf_top_left': [12, 12, 18, 18]},
                   {'id': 'outside', 'text': '99', 'bbox_pdf_top_left': [40, 40, 50, 50]}]}}}
    rd = SimpleNamespace(get=records.__getitem__)
    result = native_chart_labels(None, {'paper_id': 'p', 'anchor_ids': ['a']}, rd)
    assert result == [{'id': 'inside', 'text': '51.96', 'position': [0.25, 0.25]}]


def test_chart_writer_gets_original_pixels_with_image_provenance(fixture):
    from evidence_planner.revamp.chart_answering import synthesize_chart_answer

    _, query, result = fixture
    raw = b'verified chart'
    images = [{'region_id': 'region:0', 'raw': raw, 'sha256': hashlib.sha256(raw).hexdigest(),
               'source': {'region_id': 'region:0', 'caption': 'Performance comparison'},
               'native_printed_labels': [{'text': 'Model-X'}]}]
    writer_calls, review_calls = [], []

    class Writer:
        def __init__(self, **kwargs): pass
        def close(self): pass
        def chat(self, messages, **kwargs):
            writer_calls.append(messages)
            content = messages[1]['content']
            assert any(part['type'] == 'image_url' for part in content)
            payload = json.loads(content[0]['text'])
            source = payload['evidence']['S1']
            assert source['kind'] == 'source_image'
            assert source['image_sha256'] == images[0]['sha256']
            span = next(iter(payload['support_spans']['S1']))
            return {'response': {'choices': [{'message': {'content': json.dumps({'sentences': [
                {'text': 'Performance rises.', 'supports': [{'source': 'S1', 'span': span}]}],
                'limitations': []})}}]}, 'replayed': False}

    answer = synthesize_chart_answer(query.question, result, 'generation', images,
        text_provider_factory=Writer, vision_provider_factory=provider(
            {'supported': True, 'answers_question': True, 'issues': []}, review_calls))
    assert len(writer_calls) == len(review_calls) == 1
    assert answer['status'] == 'grounded_candidate'


def test_chart_writer_rejects_changed_pixels_before_any_model_call(fixture):
    from evidence_planner.revamp.chart_answering import synthesize_chart_answer

    _, query, result = fixture
    calls = []
    with pytest.raises(ValueError, match='Source image changed'):
        synthesize_chart_answer(query.question, result, 'generation',
            [{'raw': b'changed', 'sha256': hashlib.sha256(b'original').hexdigest()}],
            text_provider_factory=provider({}, calls))
    assert calls == []


def test_changed_pdf_cannot_replace_a_verified_stored_chart_crop(tmp_path):
    from evidence_planner.revamp.chart_answering import sharper_source_crop

    path = tmp_path / "data/papers/source.pdf"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"changed PDF bytes")
    records = {
        "region:r": {"paper_id": "p", "anchor_ids": ["a"]},
        "a": {"data": {"transform": {"pixel_size": [950, 240], "dpi": 144}}},
        "paper:p": {"data": {"pdf_path": "data/papers/source.pdf", "pdf_sha256": "not-the-file-hash"}},
    }
    api = SimpleNamespace(root=tmp_path, store=SimpleNamespace(get=records.__getitem__))
    raw, info = sharper_source_crop(api, "region:r", b"verified original")
    assert raw == b"verified original"
    assert info == {"method": "verified_stored_crop", "rerender_error": "ValueError"}


def test_legible_stored_crop_does_not_open_or_read_source_pdf():
    from evidence_planner.revamp.chart_answering import sharper_source_crop

    records = {"r": {"anchor_ids": ["a"]},
               "a": {"data": {"transform": {"pixel_size": [1900, 800], "dpi": 288}}}}
    api = SimpleNamespace(store=SimpleNamespace(get=records.__getitem__))
    assert sharper_source_crop(api, "r", b"verified") == (b"verified", {"method": "verified_stored_crop"})


@pytest.mark.parametrize('changes', [dict(region_id='foreign'),dict(panel_ids=['foreign']),dict(text='The exact reward is 87.6.')])
def test_wrong_image_panel_or_invented_scalar_is_rejected(fixture, changes):
    api, query, result=fixture
    info, images=read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[observation(**changes)],'unreadable_regions':[]},[]))
    assert info['status']=='unavailable' and not images
    assert not result['evidence'] and not result['measurements']


def test_numerical_passage_only_and_foreign_paper_queries_do_not_trigger_vision(fixture):
    api, query, result=fixture
    assert candidates(api,query.model_copy(update={'kind':'numerical'}),result)==[]
    assert candidates(api,query.model_copy(update={'labels':('passage',)}),result)==[]
    assert candidates(api,query.model_copy(update={'paper_ids':('foreign',)}),result)==[]
    api.native.regions['region:0']['data']['visual_kind']='diagram'
    assert candidates(api,query,result)==[]


def test_image_budget_and_unreadability_are_explicit(fixture):
    api, query, result=fixture
    query=query.model_copy(update={'region_ids':tuple(api.native.regions)})
    calls=[]
    info,images=read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[],'unreadable_regions':['region:0','region:1']},calls))
    assert len(images)==2 and info['omitted_regions']==['region:2']
    assert info['unreadable_regions']==['region:0','region:1']
    assert len([c for c in calls[0][0][1]['content'] if c['type']=='image_url'])==2


def test_image_review_sees_pixels_and_can_reject_a_well_cited_visual_claim(fixture):
    api, query, result=fixture
    _,images=read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[observation()],'unreadable_regions':[]},[]))
    calls=[]
    answer={'status':'grounded_candidate','sentences':[{'text':'Performance falls.', 'citations':['S1'],
              'quotes':[result['evidence'][0]['text']]}], 'sources':packet(result),'limitations':[]}
    reviewed=review_answer(query.question,answer,images=images,model=VISION_MODEL,
        provider_factory=provider({'supported':False,'answers_question':True,'issues':['The curve rises.']},calls))
    assert reviewed['status']=='rejected_semantic_mismatch' and not reviewed['sentences']
    assert any(c['type']=='image_url' for c in calls[0][0][1]['content'])
    assert calls[0][1]['model']==VISION_MODEL


def test_changed_crop_hash_is_rejected_and_crop_does_not_reacquire_request_lock(tmp_path):
    path=tmp_path/'data/extracted/chart.png'
    path.parent.mkdir(parents=True)
    path.write_bytes(b'png')
    records={'r':{'kind':'region','anchor_ids':['a']},
        'a':{'data':{'crop_path':str(path.relative_to(tmp_path)), 'crop_sha256':hashlib.sha256(b'png').hexdigest()}}}
    api=SimpleNamespace(root=tmp_path,store=SimpleNamespace(get=records.__getitem__),lock=threading.Lock())
    # Runtime already owns this non-reentrant lock when preparing image evidence.
    with api.lock:
        assert EvidenceResources.source_crop(api,'r')==b'png'
    path.write_bytes(b'changed')
    with pytest.raises(ValueError,match='crop changed'):
        EvidenceResources.source_crop(api,'r')
    records['a']['data']['crop_path']='../../outside.png'
    with pytest.raises(ValueError,match='Invalid source crop path'):
        EvidenceResources.source_crop(api,'r')


def test_image_review_retains_supported_partial_results_but_labels_them_incomplete(fixture):
    api, query, result=fixture
    _,images=read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[observation()],'unreadable_regions':[]},[]))
    answer={'status':'grounded_candidate','sentences':[{'text':'Performance rises.', 'citations':['S1'],
              'quotes':[result['evidence'][0]['text']]}], 'sources':packet(result),'limitations':[]}
    reviewed=review_answer(query.question,answer,images=images,model=VISION_MODEL,
        provider_factory=provider({'supported':True,'answers_question':False,'issues':['The axis scale was not addressed.']},[]))
    assert reviewed['status']=='partial_evidence' and reviewed['sentences']==answer['sentences']
    assert reviewed['limitations']==['The axis scale was not addressed.']


def test_truncated_vision_review_cannot_be_treated_as_approval():
    class Truncated:
        def __init__(self, **kwargs):pass
        def close(self):pass
        def chat(self, *args, **kwargs):
            return {'response':{'choices':[{'message':{'content':'{"supported": true,'}}]}}
    answer={'status':'grounded_candidate','sentences':[],'sources':{},'limitations':[]}
    reviewed=review_answer('Question',answer,images=[{'region_id':'r','raw':b'png'}],
                           model=VISION_MODEL,provider_factory=Truncated)
    assert reviewed['status']=='review_unavailable' and not reviewed['sentences']
    assert reviewed['review_error_type']=='ValidationError'


def test_category_matrix_requires_every_source_category_and_reports_near_ties(fixture):
    api, query, result=fixture
    figure=api.store.get('figure:0')['data']
    figure['panels'][0]['chart_type']='bar'
    figure['series']=[{'label':label,'panel_id':'p0'} for label in ['Baseline','Treatment']]
    figure['axes']=[{'side':'x','panel_id':'p0','ticks':[{'text':v} for v in ['Alpha','Beta','Gamma']]}]
    query=query.model_copy(update={'question':'Which categories improve?'})
    checks={'region:0/p0':{'Alpha':'first_higher','Beta':'second_higher','Gamma':'indistinguishable'}}
    info,images=read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[],'unreadable_regions':[],'category_checks':checks},[]))
    assert info['status']=='ok' and info['observations']==3 and images
    assert info['unresolved_categories']==['Comparison: Gamma']
    assert any('for Beta, Treatment is higher than Baseline' in e['text'] for e in result['evidence'])
    del checks['region:0/p0']['Gamma']
    fresh={'evidence':[],'measurements':[],'analytical':None}
    info,images=read_chart_context(api,query.question,query,fresh,
        provider_factory=provider({'observations':[],'unreadable_regions':[],'category_checks':checks},[]))
    assert info['status']=='unavailable' and not images and not fresh['evidence']


def test_review_diagnostics_do_not_introduce_a_numeric_estimate_into_answer_limitations():
    answer={'status':'grounded_candidate','sentences':[],'sources':{},'limitations':[]}
    reviewed=review_answer('Exact final coordinate?',answer,images=[{'region_id':'r','raw':b'png'}],model=VISION_MODEL,
        provider_factory=provider({'supported':False,'answers_question':False,'issues':['The point is approximately 0.8.']},[]))
    assert '0.8' not in ' '.join(reviewed['limitations'])
    assert reviewed['status']=='rejected_semantic_mismatch'


@pytest.mark.parametrize('info', [
    {'status':'unavailable'}, {'status':'ok','omitted_regions':['r']},
    {'status':'ok','unreadable_regions':['r']}, {'status':'ok','unresolved_categories':['Panel: Small bars']},
])
def test_application_coverage_gaps_always_qualify_an_approved_answer(info):
    from evidence_planner.revamp.chart_answering import qualify_chart_answer
    answer={'status':'grounded_candidate','sentences':[],'limitations':[]}
    result=qualify_chart_answer(answer,info)
    assert result['status']=='partial_evidence' and result['limitations']


def test_visual_citations_survive_a_crowded_text_packet(fixture):
    from evidence_planner.revamp.synthesis import synthesize
    api, query, result=fixture
    read_chart_context(api,query.question,query,result,
        provider_factory=provider({'observations':[observation()],'unreadable_regions':[]},[]))
    visual=result['evidence'].pop()
    result['evidence']=[{'id':f'old-{i}','text':'Background text. '*60,'source':{}} for i in range(99)]+[visual]
    class Writer:
        def __init__(self,**kwargs):pass
        def close(self):pass
        def chat(self,messages,**kwargs):
            payload=json.loads(messages[1]['content'])
            assert 'S100' in payload['evidence']
            assert sum(len(v['text']) for v in payload['evidence'].values())<=28000
            span=next(iter(payload['support_spans']['S100']))
            return {'response':{'choices':[{'message':{'content':json.dumps({'sentences':[
                {'text':'Performance rises as sample size increases.','supports':[{'source':'S100','span':span}]}],
                'limitations':[]})}}]}, 'replayed':False}
    answer=synthesize(query.question,result,'generation',provider_factory=Writer)
    assert answer['status']=='grounded_candidate' and answer['sources']['S100']['kind']=='visual_observation'
