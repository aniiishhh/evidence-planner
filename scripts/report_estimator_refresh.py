"""Plain-text delivery report over the immutable study and baseline outputs."""

from pathlib import Path
from statistics import median

import numpy as np

from evidence_planner.revamp.source_adapter import read

ROOT = Path('artifacts/revamp/estimator-refresh-v1')


def rate(n, d):
    return f'{n}/{d} ({100*n/d:.1f}%)' if d else 'unavailable'


def main():
    report = read(ROOT/'report.json')
    activation = read(ROOT/'activation.json')
    state = read('docs/results/estimator-state-v1.json')
    lines = ['ESTIMATOR IMPROVEMENT RESULTS', '',
             f"Selected model: {report['model_family']} plus route-specific execution-after-pause calibration",
             f"Partitions (physical operations): {report['splits']}",
             'Splits group explicitly paper-scoped operations together. Global-scope calibration still searches the same corpus; this is not unseen-corpus generalization.',
             'Models fit training timings only; tuning selects the model family.',
             'Prediction target: local database execution + evidence materialization + result assembly.',
             'LLM/network, query compilation, embedding and planning time are excluded from that prediction.', '',
             'QA COVERAGE',
             f"Saved questions: {len(report['coverage'])}; executable: {sum(c['replayed_steps']>0 for c in report['coverage'])}; no program: {sum(c['replayed_steps']==0 for c in report['coverage'])}.",
             f"Original QA steps: {sum(c['replayed_steps'] for c in report['coverage'])}.",
             f"Excluded measured operations: {len(report['excluded_operations'])}.",
             'Eligible alternatives were measured twice in randomized order. All successful routes must match source IDs, values and populations.',
             'Saved non-multisource QA signatures were also compared, excluding presentation-only labels/citations.', '']
    idle_checks = read(ROOT/'state-v1/test.json')
    lines.extend(['PRODUCTION-RELEVANT POST-IDLE VALIDATION',
        'The first hot-loop model failed a separate 26-case idle diagnostic: median prediction error 6.94x. That failure is retained.',
        'State correction fits 27 TRAIN-only observations (three per eligible route). The remaining 37 held-out QA operations exclude the initial diagnostic.',
        'One second idle before each measured alternative represents inference/network gaps. This pause is outside all cost timers.',
        f"Before state correction: median factor {state['before']['median_q_error']:.2f}x; p95 {state['before']['p95_q_error']:.2f}x; within 2x {rate(state['before']['within_factor_2'],37)}; exact fastest {rate(state['before']['exact_fastest'],37)}.",
        f"After state correction: median factor {state['after']['median_q_error']:.2f}x; p95 {state['after']['p95_q_error']:.2f}x; within 2x {rate(state['after']['within_factor_2'],37)}; exact fastest {rate(state['after']['exact_fastest'],37)}; within 20% of fastest {rate(state['after']['within_20_percent'],37)}.",
        f"Post-idle selected routes: {state['after']['route_counts']}",
        f"Median post-idle full planning time: {median(p['planning_ms'] for c in idle_checks for p in c['routes']):.3f} ms.",
        'This held-out post-idle set covers scoped numerical/semantic operations. It is not an independent post-idle accuracy claim for every hybrid route.',
        'The saved original QA timing factor was 4.59x, whereas the old estimator scored 1.26x on the fresh warm replay. Timing state matters; these are not interchangeable before/after measurements.', ''])
    lines.append('POST-IDLE PREDICTION ERRORS INCLUDING UNCHOSEN ALTERNATIVES')
    for route in sorted({p['id'] for c in idle_checks for p in c['routes']}):
        alternatives = [p for c in idle_checks for p in c['routes'] if p['id']==route]
        factors = [max(p['predicted_ms']/p['observed_ms'], p['observed_ms']/p['predicted_ms']) for p in alternatives]
        lines.append(f"{route}: {len(alternatives)} eligible alternatives; median factor {median(factors):.2f}x; p95 {np.percentile(factors,95):.2f}x; within 2x {rate(sum(x<=2 for x in factors),len(factors))}.")
    lines.append('')
    for key, title in [('qa_heldout', 'HELD-OUT QA OPERATIONS (independent of training/tuning)'),
                       ('qa_all', 'ALL QA OPERATIONS (includes training/tuning; descriptive)'),
                       ('all_heldout', 'ALL HELD-OUT OPERATIONS (QA plus curated scope probes)')]:
        lines.append(title)
        for variant in ('before', 'after'):
            s = report['results'][key][variant]
            n = s['operations']
            lines.extend([f"{variant}: {n} operations; median prediction factor {s['median_q_error']:.2f}x; p95 {s['p95_q_error']:.2f}x; median absolute error {s['median_absolute_error_ms']:.3f} ms.",
                f"  Within 2x: {rate(s['within_factor_2'], n)}; exact fastest: {rate(s['exact_fastest'], n)}; within 20% of fastest: {rate(s['within_20_percent'], n)}.",
                f"  Execution total {s['selected_ms']:.2f} ms; fastest-possible total {s['oracle_ms']:.2f} ms; median regret {s['median_regret']:.2f}x; p95 regret {s['p95_regret']:.2f}x.",
                f"  Selected routes: {s['route_counts']}"])
        lines.append('')
    lines.append('HELD-OUT PREDICTION ERRORS FOR EVERY ELIGIBLE ROUTE, INCLUDING UNCHOSEN ALTERNATIVES')
    for route, result in report['results']['all_heldout']['after']['candidate_by_route'].items():
        before = report['results']['all_heldout']['before']['candidate_by_route'][route]
        lines.append(f"{route}: {result['count']} eligible cases; median factor {before['median_q_error']:.2f}x -> {result['median_q_error']:.2f}x; after p95 {result['p95_q_error']:.2f}x; within 2x {rate(result['within_factor_2'],result['count'])}.")
    lines.append('')
    lines.append('QUESTION-LEVEL SUMS OVER THE FULL EXECUTABLE QA SET')
    for variant, s in report['question_aggregates'].items():
        lines.append(f"{variant}: {s['questions']} questions; median prediction factor {s['median_q_error']:.2f}x; p95 {s['p95_q_error']:.2f}x; within 2x {rate(s['within_factor_2'],s['questions'])}; within 20% of oracle execution {rate(s['within_20_percent'],s['questions'])}.")
    lines.extend(['', 'CURATED ROUTE DEMONSTRATION (selected after timing; not held-out evidence)',
        f"Route distribution: {report['demonstration'].get('route_counts', {})}",
        'Up to five competitive examples per selected route. The estimator chooses normally; no route overrides or artificial delays.',
        'Curated retrieval probes use existing document vectors to isolate physical operators; this is not an end-to-end natural-language accuracy test.',
        'The original QA workload remains naturally dominated by scoped retrieval; the demonstration is deliberately different.', '',
        'DEPLOYMENT AND OVERHEAD',
        f"Hot-model runtime loaded and {activation['heldout_runtime_choices_checked']} held-out choices checked before state calibration.",
        f"Median hot-state full planning time {activation['median_planning_ms']:.3f} ms; p95 {activation['p95_planning_ms']:.3f} ms.",
        f"Latest active state-aware model: artifacts/revamp/native-cost-models/{state['protocol']['identity']}.json",
        'Planning can exceed execution time for very small operations; accurate route costs do not guarantee end-to-end speedup.', '',
        'ACCURACY PRESERVATION',
        'Only cost features/prediction changed. Parsing, source data, embeddings, compiler and answer synthesizer were not changed.',
        'Equivalent physical results were checked; the existing answer-quality scores are preserved, not claimed as a fresh full-engine QA rerun.', '',
        'LIMITS',
        'Warm local reused handles, two randomized samples per eligible route; not a cold-storage or distributed benchmark.',
        'Full-workload numbers include training and tuning. Paper-held-out numbers above are the generalization estimate.',
        'Scan routes remain eligible baselines; they need not win on this indexed workload.', ''])
    rag_path = Path('docs/results/corpus-text-rag-v2.json')
    if rag_path.exists():
        rag = read(rag_path)
        lines.append('TEXT-ONLY RAG COMPARISON')
        for group in ('new', 'pilot', 'all'):
            for variant in ('full', 'text'):
                s = rag['groups'][group][variant]
                lines.append(f"{group} / {variant}: strict success {rate(s['strict_successes'],s['questions'])}; outcomes {s['grades']}; median {s['median_seconds']:.2f} s; p95 {s['p95_seconds']:.2f} s; reported answering cost ${s['reported_answering_cost_usd']:.4f}.")
        for kind, data in rag['categories'].items():
            lines.append(f"{kind}: " + '; '.join(f"{v} {rate(s['successes'],s['questions'])}" for v,s in data.items()))
        lines.extend(['Same questions/corpus/DeepSeek provider. Text baseline gets global prose-only lexical/vector retrieval, 20 spans/28000 characters and one answering call.',
            'Fresh baseline answers are compared with preserved full-engine answers; this is not a simultaneous controlled latency experiment.',
            'Automatic development judgments, not human gold; partial answers are not counted as complete. Verified reference erratum applied separately to both scoring inputs.',
            'Costs exclude embeddings, ingestion, offline annotation and judging. Text-only RAG is not a full-PDF multimodal baseline.'])
        lines.append('Reported costs cover the completed run only; interrupted harness attempts are not included. An output-directory setup error was fixed before any baseline predictions were saved.')
        lines.append('Two baseline run failures are retained as unsuccessful: malformed JSON and a rejected model/provider identity. One call cost is unavailable; no replacement answers were generated.')
    demonstration = read(ROOT/'demonstration-runtime.json')
    lines.extend(['', 'FRESH CURATED DEMONSTRATION EXECUTIONS', f"Routes: {demonstration['routes']}",
                  demonstration['qualification']])
    for c in demonstration['cases']:
        lines.append(f"{c['selected']}: predicted {c['predicted_ms']:.3f} ms; observed {c['observed_ms']:.3f} ms; {c['question']}")
    text = '\n'.join(lines)+'\n'
    Path('docs/results/estimator-refresh-v1.txt').write_text(text)
    print(text)


if __name__ == '__main__':
    main()
