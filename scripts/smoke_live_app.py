"""Save a varied live application smoke run and its inspectable execution traces.

Uses the running application, including its configured providers/caches. This
is a diagnostic workload, not an automatic scientific answer-accuracy grade.
"""

import argparse
import json
from collections import Counter
from pathlib import Path
from time import perf_counter

import httpx

from evidence_planner.text_indexing import atomic_json

QUESTIONS = [
    ('sum', 'For AutoWebWorld, add the costs of the four construction stages in its stage-cost breakdown. Return the total and units.'),
    ('grouped_mean', "For the Classifieds ablation in WALT, report the unweighted mean success rate for each backbone and the number of configurations contributing to each mean."),
    ('explanation', 'Explain how WALT discovers and builds reusable tools, with source citations.'),
    ('chart', 'In SkillWeaver, do the synthesized skills outperform the baseline on every website shown in the comparison chart? Identify exceptions.'),
    ('linked_walt', 'Find WALT passages about tools and evaluation and show the linked measured results with their metrics and source citations.'),
    ('linked_cost', 'Find AutoWebWorld passages about construction costs and show their linked numerical measurements with units and source citations.'),
    ('mixed_explanation', 'Explain the construction stages used by AutoWebWorld and include the reported cost of each stage, with units and source citations.'),
    ('unsupported_population', 'What is the mean success rate across all configurations in every paper in this research collection?'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--port', type=int, default=8765)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        parser.error('Preserve existing traces; use a new output directory')
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries, routes = [], Counter()
    with httpx.Client(base_url=f'http://127.0.0.1:{args.port}', timeout=240) as client:
        catalog = client.get('/api/catalog')
        catalog.raise_for_status()
        atomic_json(args.output_dir / 'catalog.json', catalog.json())
        for name, question in QUESTIONS:
            started = perf_counter()
            response = client.post('/api/run', json={'question': question, 'synthesize': True,
                                                     'measure_alternatives': True})
            response.raise_for_status()
            data = response.json()
            atomic_json(args.output_dir / f'{name}.json', {'question': question, 'response': data})
            answer = data.get('answer') or {}
            selected = Counter(s['selected'] for s in data.get('steps', []))
            routes.update(selected)
            summary = {'case': name, 'status': data.get('status'), 'answer_status': answer.get('status'),
                       'seconds': perf_counter() - started, 'selected_routes': dict(selected),
                       'evidence_kinds': dict(Counter(e.get('kind') for e in data.get('result', {}).get('evidence', []))),
                       'measurements': len(data.get('result', {}).get('measurements', [])),
                       'chart_status': data.get('resolution', {}).get('chart_reading', {}).get('status'),
                       'answer_wording_replayed': answer.get('provider_replayed'),
                       'comparisons': [{k: c.get(k) for k in ('step', 'selected', 'fastest', 'regret', 'equivalent_outputs')}
                                       for c in data.get('comparisons', [])]}
            summaries.append(summary)
            atomic_json(args.output_dir / 'summary.json', {
                'questions': summaries, 'selected_routes': dict(routes),
                'qualification': 'Smoke diagnostics, not answer-accuracy grading. Requests may use saved provider '
                                 'responses. Single-pass route comparisons and shared-laptop request timings '
                                 'are not controlled fresh-inference or speedup benchmarks.'})
            print(json.dumps(summary), flush=True)


if __name__ == '__main__':
    main()
