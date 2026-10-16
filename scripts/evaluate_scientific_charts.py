"""Final paired chart transcription, frozen before evaluation predictions.

Reuse the exact development adapters; scoring files are never opened here.
Run in its own process to isolate PyTorch from FAISS's OpenMP runtime.
"""
import json
from pathlib import Path

from scientific_chart_experiment import atomic_json

from evidence_planner.charts import DePlot, answer_from_table, vision_table
from evidence_planner.source_references import file_sha


def main():
    base = Path('data/qa/source-qa-v1')
    questions = {q['id']:q for q in json.loads((base/'questions.json').read_text())['questions'] if q['split']=='evaluation'}
    audit = json.loads((base/'audit-regions.json').read_text())
    selected = [r for r in audit['requested_charts'] if r['split']=='evaluation']
    revision = json.loads(Path('data/benchmarks/deplot-model.json').read_text())['revision']
    identity = dict(
        protocol='scientific-chart-final-v1', methods=['qwen3-vl-32b','gemma4-31b-it','deplot'],
        adapter_sha256=file_sha('src/evidence_planner/charts.py'),
        provider_sha256=file_sha('src/evidence_planner/provider.py'),runner_sha256=file_sha(__file__),
        questions_sha256=file_sha(base/'questions.json'),regions_sha256=file_sha(base/'audit-regions.json'),
        deplot_revision=revision,
        settings='Unchanged development-v2: image-only full-table512-token transcription, shared qwen36-35b-a3b question-plus-table300-token reasoner. No post-test prompt adjustment.',
        inputs='Same explicitly requested original crop for all adapters. Figure source locators are permitted input condition only; reference values, categories, scoring labels and expected series never enter prompts.',
        grading='Codex source-reference review after predictions. Exact printed annotations exact; approximate readings use predeclared source tolerances. Axis/series identity required. Failed, truncated and unknown cases retained.',
        qualification='Eight curated evaluation figures, one is a boxplot. No general model-ranking, independent human gold or online chart-planner claim.',
    )
    protocol=Path('docs/evaluation/scientific-chart-final-v1.json')
    if protocol.exists() and json.loads(protocol.read_text()) != identity:
        raise ValueError('Final chart settings changed')
    atomic_json(protocol,identity)
    path=Path('artifacts/scientific-chart-final-v1.json')
    report=json.loads(path.read_text()) if path.exists() else dict(protocol=identity,results=[])
    if report['protocol']!=identity:
        raise ValueError('Cannot overwrite other settings')
    done={(r['question_id'],m) for r in report['results'] for m in r['methods']}
    deplot=None
    for region in selected:
        crop=region['regions'][0]
        if file_sha(crop['crop'])!=crop['image_sha256']:
            raise ValueError('Figure changed')
        question=questions[region['question_ids'][0]]
        row=next((r for r in report['results'] if r['question_id']==question['id']),None)
        if row is None:
            row=dict(question_id=question['id'],paper_id=region['paper_id'],figure_index=region['index'],image_sha256=crop['image_sha256'],methods={})
            report['results'].append(row)
        for method in identity['methods']:
            if (question['id'],method) in done:
                continue
            try:
                if method=='deplot':
                    if deplot is None:
                        deplot=DePlot(revision)
                        report['deplot_load_ms']=deplot.load_ms
                    r=deplot.table(crop['crop'])
                else:
                    r=vision_table(crop['crop'],model=method)
                if r.get('table'):
                    r['qa']=answer_from_table(r['table'],question['question'])
                row['methods'][method]=r
            except Exception as error:
                row['methods'][method]=dict(status='failed',error_type=type(error).__name__)
            atomic_json(path,report)
            print(json.dumps(dict(question=question['id'],method=method,status='saved')),flush=True)
    print(json.dumps(dict(figures=len(report['results']),output=str(path))),flush=True)


if __name__=='__main__':
    main()
