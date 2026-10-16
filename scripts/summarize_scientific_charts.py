"""Post-prediction source review of selected chart values and complete questions."""
import json
from pathlib import Path

from evidence_planner.source_references import file_sha

# Selected-value recovery is deliberately separate from the entire question.
SELECTED={'qwen3-vl-32b':{27,28,29}, 'gemma4-31b-it':{27,29,31,32}, 'deplot':{31,32}}
COMPLETE={'qwen3-vl-32b':{29}, 'gemma4-31b-it':{29,31,32}, 'deplot':{31,32}}
NOTES={
27:'All answer13–15, but no complete attacked/unattacked comparison. Vision tables duplicate or distort failed/successful components; DePlot loses OSWorld panel identity, so its bare bin is not source-attributed recovery.',
28:'Qwen recovers98.5−25.4=73.1 but misaligns first/second rows, failing the complete question. Gemma leaves best unknown and answers73.6; DePlot merges labels and answers80.7.',
29:'Vision adapters preserve the requested SJ50%→24% target despite truncated full tables. DePlot loses the x-category and answers unknown.',
30:'Orange target is ca-VIB62.7. Both vision answers substitute65.9. Gemma transcription contains correct median62.7: downstream color/role reasoning fails. DePlot gives62.7 without orange/median mapping and answers unknown.',
31:'Qwen truncates and returns4. Gemma and DePlot return the requested maximum5. Their full workflow names/categories are unreliable; selected maximum accuracy does not certify whole-chart transcription.',
32:'Qwen36→45 misses the endpoint tolerance (45.3±0.2). Gemma35.7→45.2 and DePlot35.8→45.3 meet source tolerances and identify performance versus inference steps without inventing a percent unit. Single unlabelled series; metric name is descriptive, not a legend/model identity.',
33:'No complete endpoint recovery: Qwen wrong length and Step; Gemma truncates early; DePlot lengths are close but invents rectangular continuation and gives without-diversity Step80 instead of90±2.',
34:'No answer corrects blue8B/orange4B premise. Gemma transcription has8B41 at100 but answers4B38 to the faulty wording. Other adapters return45. Neither numerical coincidence nor model-name substitution counts as premise-aware QA.',
}


def main():
    source=Path('artifacts/scientific-chart-final-v1.json')
    predictions=json.loads(source.read_text())
    rows=[]
    for row in predictions['results']:
        n=int(row['question_id'][-3:])
        for method,r in row['methods'].items():
            rows.append(dict(question_id=row['question_id'],method=method,selected_value_qa_correct=n in SELECTED[method],complete_question_correct=n in COMPLETE[method],answer=r.get('qa',{}).get('answer'),transcription=r.get('table'),finish_reason=r.get('finish_reason'),potentially_truncated=r.get('potentially_truncated',False),note=NOTES[n],extraction_original_ms=r.get('elapsed_ms'),extraction_replayed=r.get('replayed'),reasoning_original_ms=r.get('qa',{}).get('elapsed_ms'),reasoning_replayed=r.get('qa',{}).get('replayed')))
    if len(rows)!=24:
        raise ValueError('Paired final chart run incomplete')
    summary={m:dict(cases=8,selected_value_qa_correct=sum(r['selected_value_qa_correct'] for r in rows if r['method']==m),complete_question_correct=sum(r['complete_question_correct'] for r in rows if r['method']==m),truncated=sum(r['finish_reason']=='length' or r['potentially_truncated'] for r in rows if r['method']==m)) for m in SELECTED}
    report=dict(protocol='scientific-chart-final-v1',status='complete',input_sha256=file_sha(source),settings_sha256=file_sha('docs/evaluation/scientific-chart-final-v1.json'),references_sha256=file_sha('data/qa/source-qa-v1/scoring/chart-references.json'),provenance='Codex review against prepublished original-source annotations/tolerances, not independent human labels. Eight figures, one boxplot. No post-test model/prompt retuning.',metric='Selected-value QA requires the requested target identity and source tolerance. Complete-question scoring additionally requires requested comparisons, conditional labels and premise corrections. Neither metric is exhaustive table-cell transcription accuracy. Partial/truncated tables can contain a correct selected target; their incomplete status is retained.',summary=summary,results=rows)
    destination=Path('docs/results/scientific-chart-final-v1.json')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
