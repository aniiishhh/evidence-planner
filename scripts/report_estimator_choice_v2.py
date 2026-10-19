"""Render the completed offline estimator experiment; never calls a model."""

from pathlib import Path

from evidence_planner.revamp.source_adapter import read


def percent(n,total):
    return f'{n}/{total} ({100*n/total:.1f}%)' if total else '—'


def main():
    root=Path('artifacts/revamp/estimator-choice-v2')
    report=read(root/'report.json')
    rows=read(root/'samples.json')['rows']
    model=read(root/'model.json')
    lines=['# Estimator route-choice results', '',
        'This is an offline replay of the captured database operations from the 295-question collection. '
        'It measures physical route choice and execution time, not a new LLM answer-accuracy run.', '',
        f"Selected model: **{report['family']}** (correction strength {model['shrinkage']}). Prediction target: local DB execution, evidence materialization, "
        'and result assembly. LLM/network and planning time are excluded.', '',
        'The deployed candidate keeps the established route ordering. It learns one shared correction from query/source '
        'context and recent activity, so all eligible routes are scaled equally. **Timing prediction improves; '
        'fastest-route accuracy is preserved, not increased.**', '',
        '## Protocol', '', report['policy'], '', report['development_note'], '',
        'Activity features are aligned to one snapshot per operation when comparing routes, matching production planning. '
        'Full-replay numbers describe a local physical replay, not the four-worker LLM evaluation. '
        'The old 2.07× concurrent-run prediction factor is not a controlled baseline for this experiment.', '',
        'Held-out means excluded from fitting the new calibrator. The retained prior may have seen these papers '
        'or physical coverage probes during earlier training; this is not a blind test of the entire model.', '',
        'Training and tuning measurements contribute to the full-replay totals. Held-out results are reported separately. '
        'The corpus and indexes are already resident; these are not cold-start, concurrent-batch, or unseen-corpus results.', '',
        '| Split | Operation/state cases | Source/question groups | Eligible-route observations |',
        '| --- | ---: | ---: | ---: |']
    for name,s in report['splits'].items():
        lines.append(f"| {name} | {s['operations']} | {s['groups']} | {s['route_observations']} |")
    lines += ['', '## Route choice and timing prediction', '',
        '| Collection | Model | Fastest route | Within 20% of fastest | Median prediction factor | Within 2× of actual | p95 slowdown vs fastest |',
        '| --- | --- | ---: | ---: | ---: | ---: | ---: |']
    names={'qa_all_warm':'Full QA replay, warm (includes train/tune)',
           'qa_heldout_warm':'Held-out QA, warm','heldout_all_states':'Held-out QA + coverage, both states',
           'heldout_idle':'Held-out after pause','coverage_warm':'Separate physical coverage, warm'}
    for key,values in report['results'].items():
        for label,s in values.items():
            n=s['operations']
            lines.append(f"| {names[key]} | {label} | {percent(s['exact_fastest'],n)} | "
                f"{percent(s['within_20_percent'],n)} | {s['median_prediction_factor']:.2f}× | "
                f"{percent(s['within_factor_2'],n)} | {s['p95_regret']:.2f}× |")
    lines += ['', 'Prediction factor is max(predicted/actual, actual/predicted); 1× is perfect. '
        'Fastest means the lowest measured median among equivalent eligible alternatives. '
        'Near ties can change the exact-fastest count without a meaningful speed difference.', '',
        'Route-choice accuracy is unchanged by the deployed calibration. Rare expensive misses remain: '
        f"on the calibration-held-out mixture, selected routes total {report['results']['heldout_all_states']['after']['selected_ms']:.1f} ms "
        f"versus {report['results']['heldout_all_states']['after']['oracle_ms']:.1f} ms for the measured fastest alternatives. "
        'High near-fastest counts do not imply a small aggregate latency penalty. Pause-state and hybrid coverage '
        'remain weaker; median calibration quality does not establish improved selection.', '',
        '## Full QA replay by category (warm)', '',
        'Includes auxiliary catalog/compiler operations and training/tuning examples. Counts are operations, not questions.', '',
        '| Category | Operations | Fastest before → after | Within 20% before → after | Prediction factor before → after |',
        '| --- | ---: | ---: | ---: | ---: |']
    for kind,values in report['by_category'].items():
        b,a=values['before'],values['after']
        n=a['operations']
        lines.append(f"| {kind} | {n} | {percent(b['exact_fastest'],n)} → {percent(a['exact_fastest'],n)} | "
            f"{percent(b['within_20_percent'],n)} → {percent(a['within_20_percent'],n)} | "
            f"{b['median_prediction_factor']:.2f}× → {a['median_prediction_factor']:.2f}× |")
    lines += ['', '## Route distribution', '',
        '| Route | Full QA before | Full QA after | Measured fastest | Held-out both states after |',
        '| --- | ---: | ---: | ---: | ---: |']
    full=report['results']['qa_all_warm']
    held=report['results']['heldout_all_states']['after']
    for route in ('N_SCAN','N_POST','N_ORDER','P05','P06','P05_POST','P05_SCAN','P06_POST','P06_SCAN'):
        lines.append(f"| {route} | {full['before']['route_counts'].get(route,0)} | "
            f"{full['after']['route_counts'].get(route,0)} | {full['after']['fastest_route_counts'].get(route,0)} | "
            f"{held['route_counts'].get(route,0)} |")
    if (root/'forward-report.json').exists():
        forward=read(root/'forward-report.json')
        lines += ['', '## Fresh forward timing check', '', forward['protocol']['policy'], '',
            '| State | Model | Fastest route | Within 20% | Median prediction factor | Within 2× |',
            '| --- | --- | ---: | ---: | ---: | ---: |']
        for state,values in forward['results'].items():
            for label,score in values.items():
                count=score['operations']
                lines.append(f"| {state} | {label} | {percent(score['exact_fastest'],count)} | "
                    f"{percent(score['within_20_percent'],count)} | {score['median_prediction_factor']:.2f}× | "
                    f"{percent(score['within_factor_2'],count)} |")
        lines += ['', f"All {forward['equivalent_outputs']} operation/state outputs agreed with saved evidence. "
            'Fresh observations were not used to fit or select the candidate. Paused route selection remains weak.', '']
    lines += ['', 'Distribution follows cost estimates, with no route quotas or rotation. '
        'A route can remain uncommon when its competitors are faster on this question mix.', '',
        '## Output correctness and deployment', '',
        f"Equivalent outputs agreed for **{report['equivalent_operations']}** successful operation/state cases. "
        f"Refused cases: **{len(report['errors'])}**. No source values, query compiler, embeddings, or answer model changed.", '']
    if (root/'activation.json').exists():
        a=read(root/'activation.json')
        lines.append(f"Activated the compatible model after {a['heldout_checks']} runtime checks. "
            f"Median complete planning time: **{a['median_planning_ms']:.2f} ms**; "
            f"p95: **{a['p95_planning_ms']:.2f} ms**. Planning can exceed execution on tiny operations.")
    else:
        lines.append('The model is not activated; see the saved report and activation gate.')
    lines += ['', '## Limitations and reproduction', '',
        'Two randomized warm observations per eligible route; pause probes use one observation per route. '
        'Paused samples are noisier and do not establish cold-cache behavior. Broad probes reuse saved document vectors '
        'and are physical coverage tests, not new natural-language QA. The 295-question answer scores remain the saved '
        'answer evaluation; equivalent outputs support preservation but are not a fresh synthesis evaluation.', '',
        'Candidate selection uses tuning groups only; test timings do not fit or choose the model. '
        'The activation gate checks held-out near-fastest choices, summed execution time, and prediction error. '
        'There are no latency-dependent retries or test-driven hyperparameter changes.', '',
        'Run `scripts/improve_estimator_v2.py measure`, `train`, then `activate` with the saved generation. '
        'The script requires the captured QA operations/vectors and preserved baseline model under '
        '`artifacts/revamp/estimator-choice-v2/`. Raw samples and per-operation checks stay there. '
        'This report can be regenerated with `scripts/report_estimator_choice_v2.py` without inference.', '',
        f"Successful QA dispatches replayed: {sum(r['track']=='qa' and r['state']=='warm' and not r['error'] for r in rows)}. "
        'Questions with no captured database dispatch cannot receive a physical estimator score.', '']
    Path('docs/results/estimator-choice-v2.md').write_text('\n'.join(lines))


if __name__=='__main__':
    main()
