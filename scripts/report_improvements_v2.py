"""Write the paired improvement report from frozen answers and the offline route audit."""

from collections import Counter
from pathlib import Path

from evidence_planner.revamp.source_adapter import read

LABELS = {'numerical':'Numerical','method':'Methods / explanations','figure_context':'Figure captions / context',
          'visual_chart':'Charts / visual evidence','multi_source':'Cross-paper','pilot_control':'Mixed pilot',
          'planner_extension':'Discovery / linked extension'}
ROUTES = ['N_SCAN','N_POST','N_ORDER','P05','P06','P05_POST','P05_SCAN','P06_POST','P06_SCAN']


def pct(n,d):
    return f'{n}/{d} ({100*n/d:.1f}%)' if d else '—'


def table(headers,rows):
    def clean(value):
        return str(value).replace('|','\\|').replace('\n',' ')
    return ['| '+' | '.join(map(clean,headers))+' |','| '+' | '.join(['---']*len(headers))+' |',
            *['| '+' | '.join(map(clean,row))+' |' for row in rows],'']


def main():
    report = read('docs/results/accuracy-routing-v2.json')
    audit = read('docs/results/accuracy-routing-audit-v2.json')
    previous = read('docs/results/overall-results-v1.json')
    previous_by_id = {r['id']:r for r in previous['rows']}
    categories, groups, rows = report['categories'],report['groups'],report['rows']
    def grade_row(label,s):
        g=s['grades']
        return [label,s['questions'],g.get('complete',0),g.get('correct_refusal',0),g.get('partial',0),
                g.get('wrong',0),g.get('unanswered',0),g.get('reference_problem',0)+g.get('unassessed',0),pct(s['successes'],s['questions'])]
    lines=['# Accuracy and route-diversity improvement, v2','','## Scope and protocol','',
        'Work performed on `revamp/evidence-ingestion-pilot`; `main` was not changed. The original 283 questions remain intact. '
        'Twelve discovery/linked-evidence prompts were added and frozen before answering. A 50-question intent-stratified showcase '
        'was chosen by stable ID hash, not success/fastest-route outcomes. All outcomes remain saved.','',
        'Both engine and passage-only RAG generated fresh answers using the same DeepSeek/inference.net model, corpus, '
        'questions and automatic question-scoped rubric. For chart grading, the judge sees the original source image for BOTH variants; '
        'the RAG answering model never sees images. This run uses automatic chart judgments, whereas the prior 26-chart report '
        'used Codex image review; those chart scores are not a controlled before/after interpretation-quality measurement.','',
        'Four independent read-only workers ran the engine and initial baseline in alternating ID-hash order. '
        'The initial baseline had 38 invalid-citation failures. A full fresh citation-constrained baseline pass over ALL 295 questions '
        'was then run as a separate batch, preserving every initial answer and judgment. This changes citation formatting only, '
        'without adding structured/image evidence or selecting retries by answer accuracy. Existing query embeddings may replay; '
        'answer calls are forced fresh. No score retries, reference replacements, route overrides, ingestion rebuilds or cost-model fitting. '
        'Timing is concurrent/separate-batch evidence, not a controlled single-user speed benchmark.','',
        '## Why numerical accuracy regressed','',
        'The earlier 53/60 score and later 47/60 score came from different prompt/guard/provider conditions. Comparing saved cases '
        'identified previously correct questions rejected for contradictory population fields, within-paper reductions mislabeled as '
        'cross-paper combinations, and a row lookup substituted for a requested count. Short/common method names and benchmark '
        'names also incorrectly narrowed the reporting source. Database arithmetic itself did not change.','',
        'The fixes constrain generation: a source-family union cannot carry explicit row subsets, an ordinary single-source request '
        'cannot declare a cross-paper combine, and both translators receive consistent population/count guidance. Source hints now '
        'distinguish reporting references from benchmark mentions and ordinary words such as step. An unrelated broad-hybrid guard '
        'was corrected: non-exhaustive linked-evidence discovery does not require complete numerical catalog coverage. '
        'Unit, source, population and independent-interpretation checks remain active.','',
        '98 focused tests passed. A development preflight recovered all ten targeted numerical cases; a broad-hybrid failure '
        'exposed the guard issue and was retained before its generic fix. Final results below use a new frozen fresh pass.','',
        '## Original 283-question accuracy','']
    lines+=table(['Category','Questions','Complete','Correct refusal','Partial','Wrong','Unanswered','Disputed/unassessed','Strict success'],
        [grade_row(LABELS[k],categories[k]['engine']) for k in LABELS if k!='planner_extension']+
        [grade_row('**Core overall**',groups['core']['engine'])])
    lines+=['Partial is useful correct content with missing requested content or localized error; it is not strict success. '
            'Unanswered includes rejected answers, compiler blocks and runtime failures. Disputed references and unassessed outputs '
            'remain in the denominator. These are development assessments, not independent human gold.','',
            '## Fresh matched passage-only RAG comparison','']
    lines+=table(['Category','Engine strict success','Text RAG strict success','Text partial','Text wrong','Text unanswered','Text disputed/unassessed'],[
        [LABELS[k],pct(v['engine']['successes'],v['engine']['questions']),pct(v['text']['successes'],v['text']['questions']),
         v['text']['grades'].get('partial',0),v['text']['grades'].get('wrong',0),v['text']['grades'].get('unanswered',0),
         v['text']['grades'].get('reference_problem',0)+v['text']['grades'].get('unassessed',0)] for k,v in categories.items()])
    lines+=table(['Collection','Engine strict success','Text RAG strict success'],[
        [label,pct(groups[k]['engine']['successes'],groups[k]['engine']['questions']),
         pct(groups[k]['text']['successes'],groups[k]['text']['questions'])]
        for k,label in [('core','Original 283'),('extension','12 new discovery/linked'),('showcase','Curated 50'),('all','All 295')]])
    lines+=['Text RAG uses global lexical/exact-vector passage fusion (20 spans, 28,000 characters), one answer call, '
        'and no structured cells, visual descriptions, typed compiler or database arithmetic. It can compute from explicitly retrieved '
        'text numbers. Source IDs are checked; invalid-citation responses are failures, not silently credited drafts.','']
    errors={}
    for variant in ['engine','text']:
        saved=[read(r[variant]['response_path']) for r in rows]
        errors[variant]=dict(Counter(x['response'].get('message',x['response'].get('error_type','unknown'))
            for x in saved if x['response'].get('status')=='run_error'))
    lines+=['Run errors retained without retries:','',f'- Engine: {errors["engine"]}',f'- Text RAG: {errors["text"]}','',
        'The historical passage-only result (173/257) is preserved separately. Use this new matched run for current comparisons; '
        'do not compare a current engine percentage with an older provider/rubric baseline.','',
        '## Actual route distribution','',
        'Counts are physical operations, not questions. Auxiliary work includes catalog/compiler lookups; a single question can '
        'use several routes. Discovery and linked-evidence additions run through the ordinary natural-language engine, not a precompiled '
        'route assignment. The showcase intentionally contains more numerical, global-search and hybrid intents than the full collection.','']
    lines+=table(['Route','Original core answer steps','All 295 answer steps','All DB dispatches','Curated 50 answer steps','Curated 50 all dispatches'],[
        [r,groups['core']['engine']['answer_routes'].get(r,0),groups['all']['engine']['answer_routes'].get(r,0),
         groups['all']['engine']['all_routes'].get(r,0),groups['showcase']['engine']['answer_routes'].get(r,0),
         groups['showcase']['engine']['all_routes'].get(r,0)] for r in ROUTES])
    lines+=table(['Category',*ROUTES],[
        [LABELS[k],*[v['engine']['answer_routes'].get(r,0) for r in ROUTES]] for k,v in categories.items()])
    for route in ROUTES:
        examples=[r['id']+': '+r['question'] for r in rows if r['engine']['answer_routes'].get(route)][:3]
        if examples:
            lines += [f'**{route}:** '+'; '.join(examples),'']
    lines+=['No quotas or random rotation choose routes. The physical operators/features/fitted model are unchanged; improved '
        'source/intent resolution changes the operations reaching them. Scan candidates are retained for correctness/reference '
        'comparisons; indexing makes them uncompetitive on this workload. Removing them would not repair source interpretation '
        'or make different query intents appear in the workload.','',
        '## Estimator checks','',
        'The existing compatible Extra Trees model remains active. It estimates local operator/materialization/result assembly time, '
        'not LLM or end-to-end answer time. This run captures predictions for auxiliary operations as well as returned answer steps; '
        'its aggregate is therefore not directly comparable to the prior answer-step-only table. Concurrent CPU/cache effects remain.','']
    lines+=table(['Category','Timed DB operations','Median prediction factor','Within 2x'],[
        [LABELS[k],v['engine']['timed_operations'],f"{v['engine']['median_prediction_factor']:.2f}x",
         pct(v['engine']['predictions_within_2x'],v['engine']['timed_operations'])] for k,v in categories.items()])
    lines += [f"Offline showcase audit: **{pct(audit['exact_fastest'],audit['operations'])} exactly fastest**, "
        f"**{pct(audit['within_20_percent'],audit['operations'])} within 20%**; median prediction factor "
        f"{audit['median_prediction_factor']:.2f}x. Errors: {audit['errors']}.", '',
        audit['policy'], '',
        'The latter part of this audit overlapped the citation-constrained baseline context/startup process. '
        'These timings are diagnostic under mixed background load, not a clean isolated benchmark; all original observations are retained. '
        'It exposes weaker choices on the new workload and does not establish improved fastest-route accuracy. '
        'Equivalent outputs agreed on all ten audited operations. This is a small development audit, not held-out generalization. The larger preserved post-idle '
        'held-out study remains 34/37 fastest, median factor 1.17x; no new model was trained on this QA run.','',
        '## Latency and cost','']
    lines+=table(['Category','Engine median seconds','RAG median seconds','Engine answer cost USD','RAG answer cost USD'],[
        [LABELS[k],f"{v['engine']['median_seconds']:.2f}",f"{v['text']['median_seconds']:.2f}",
         f"{v['engine']['cost_usd']:.4f}",f"{v['text']['cost_usd']:.4f}"] for k,v in categories.items()])
    lines+=[f"All 295: engine answer cost ${groups['all']['engine']['cost_usd']:.4f}; RAG answer cost "
        f"${groups['all']['text']['cost_usd']:.4f}. Excludes grading, embedding requests, development preflight, "
        'ingestion and coding-agent work. Concurrent timings do not establish a controlled speedup.','',
        '## Numerical before/after ledger','']
    lines+=table(['ID','Earlier historical grade','Prior report grade','New engine grade','New RAG grade'],[
        [r['id'],next(c['full_grade'] for c in read('docs/results/corpus-text-rag-v2.json')['cases'] if c['id']==r['id']),
         previous_by_id[r['id']]['assessment']['grade'],r['engine']['grade'],r['text']['grade']]
        for r in rows if r['kind']=='numerical'])
    lines+=['## Remaining non-complete engine answers','']
    lines+=table(['ID','Category','Outcome','Assessment'],[
        [r['id'],LABELS[r['kind']],r['engine']['grade'],r['engine']['assessment'].get('explanation',r['engine']['assessment'].get('error_type',''))]
        for r in rows if r['engine']['grade'] not in ['complete','correct_refusal']])
    lines+=['## Full question ledger','']
    lines+=table(['ID','Category','Question','Engine grade','RAG grade','Engine answer routes','Showcase'],[
        [r['id'],LABELS[r['kind']],r['question'],r['engine']['grade'],r['text']['grade'],
         ', '.join(f'{k} x{v}' for k,v in r['engine']['answer_routes'].items()) or 'No returned answer step',r['showcase']]
        for r in rows])
    lines+=['## Reproduction','',
        '`scripts/evaluate_improvements_v2.py` freezes the workload, runs the paired pass and aggregates it. '
        '`scripts/audit_improvements_v2.py` performs the offline physical audit after inference stops. '
        '`scripts/report_improvements_v2.py` writes this report. Public natural-language showcase: '
        '`data/revamp/corpus-v1/qa/planner-showcase-v2.json`. Raw predictions, references, judgments, '
        'captured vectors/operations and frozen manifests: `artifacts/revamp/accuracy-routing-v2/`. '
        'Machine-readable results: `docs/results/accuracy-routing-v2.json`; audit: '
        '`docs/results/accuracy-routing-audit-v2.json`. Previous reports and attempts remain intact.','']
    Path('docs/results/accuracy-routing-v2.md').write_text('\n'.join(lines))
    print('Wrote docs/results/accuracy-routing-v2.md')


if __name__ == '__main__':
    main()
