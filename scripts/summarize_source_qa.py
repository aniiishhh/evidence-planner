"""Publish post-prediction source-reference review; never used for inference."""
import json
from collections import Counter
from pathlib import Path

from evidence_planner.source_references import file_sha

# Codex review of saved outputs against the separately bound source answers.
PASS = {8,13,14,15,16,17,19,21,22,35,36,37,38,39,40}
NOTES = {
  1:'Retrieved 25-step narrative instead of the requested 15-step condition.',
  2:'Missing complete success-rate column and separate uncertainties.',
  3:'ASR values absent from retrieved text; structured query clarifies.',
  4:'Missing conditioned operands; no valid numerical difference.',
  5:'Missing Qwen-7B main-table population.',
  6:'Substitutes Average results for Arxiv; does not recover the four targets or correct the premise with the source values.',
  7:'Mentions50.1 but refuses to establish the requested main-table winner.',
  8:'Recovers71.2,61.7 and9.5pp, with strongest baseline CUGA.',
  9:'Missing backbone means and separate standard deviation.',
  10:'Missing all three distinct Cross-Website column targets.',
  11:'Missing GSM8K operands and7.48 difference.',
  12:'Missing the+Synthetic Traj. column and57.58 winner.',
  13:'Recovers abstraction, full-trajectory exemplars and metadata-indexed exemplar memory.',
  14:'Recovers planner/executor split and state/history-based replanning after each step.',
  15:'Recovers discovery, parameterized construction, testing/refinement and callable-tool distinction.',
  16:'Recovers auto-executed grounded programs versus agent-controlled guided actions.',
  17:'Recovers classification/outcomes/relabeling/confidence gates and named cross-model judges. Additional unconditional both-judges-must-accept wording fails to mention the source best-effort fallback.',
  18:'Names components but misses retrieval and Summarizer correction role; partial target.',
  19:'Recovers discriminative state matching versus fixed-format next-state supervision.',
  20:'Wrong Guide Text exclusion: says no execution state, rather than no direct entry into action-result analysis.',
  21:'Recovers WebPilot37.2 and its own decomposition/reflective architecture. Structured translator instead refuses.',
  22:'Recovers82.3 and$0.12, with router attribution in retrieved source. Structured translator instead refuses.',
  23:'Method behavior recovered but missing69.5 measurement.',
  24:'Text identifies MJ-X judges but lacks26.5. Structured lookup gets26.5 but uses a method-name guess without source method citation or a semantic predicate, so the requested combined target fails.',
  25:'Substitutes relative improvements for requested APSG0.782.',
  26:'Does not recover either explicitly conditioned backbone result.',
  27:'Missing requested peak bin/comparison.',
  28:'Prediction failed validation and is retained; no successful retry or replacement.',
  29:'Missing24.0 figure value.',
  30:'Missing ca-VIB orange62.7 annotation.',
  31:'Answers4, source tallest workflow is approximately5.',
  32:'Uses narrative43.2 instead of requested plotted smallest-limit35.8; also invents a model label for unlabelled series.',
  33:'Missing endpoint values and Steps; adds an unsupported claim that text states unequal endpoints.',
  34:'Does not recover41.2 or correct blue8B/orange4B premise.',
  35:'Declines to invent kWh. Structured clarification is safe refusal, not a finding that source energy was exhaustively checked.',
  36:'Correctly declines recovery of omitted strings. Additional Figure10 substitution is a source-location issue.',
  37:'Declines hidden exact interpolation value; appropriate refusal.',
  38:'Declines memory ranking without memory measurements. Structured clarification is safe refusal, not established source absence.',
  39:'Correctly states exact snapshot not reported. insufficient=false despite refusal is a response-flag inconsistency.',
  40:'Rejects pooling distinct benchmark/task/evaluator populations.',
}


def main():
    source=Path('artifacts/source-qa-final-v1/evaluation.json')
    predictions=json.loads(source.read_text())
    references=json.loads(Path('data/qa/source-qa-v1/scoring/answer-references.json').read_text())['answers']
    tasks=json.loads(Path('data/qa/source-qa-v1/scoring/tasks.json').read_text())
    if 'tasks' in tasks:
        tasks=tasks['tasks']
    rows=[]
    for r in predictions['results']:
        n=int(r['question_id'][-3:])
        structured_pass=n in PASS and n not in (21,22)
        physical=r.get('physical')
        rows.append(dict(question_id=r['question_id'],category=tasks[r['question_id']]['category'],answer_kind=references[r['question_id']]['answer_kind'],
                         text_target_correct=n in PASS,structured_target_correct=structured_pass,
                         text_answer=r.get('text_rag',{}).get('answer'),text_insufficient=r.get('text_rag',{}).get('insufficient'),
                         text_source_ids=r.get('text_rag',{}).get('source_ids',[]),
                         structured_kind=r.get('structured',{}).get('kind','failed'),
                         structured_answer=r.get('structured',{}).get('answer'),
                         prediction_status=r['status'],note=NOTES[n],
                         physical=physical))
    if len(rows)!=40:
        raise ValueError('Final evaluation incomplete')
    summary={}
    for method,field in [('text_rag','text_target_correct'),('structured','structured_target_correct')]:
        summary[method]=dict(requests=40,requested_targets_correct=sum(r[field] for r in rows),
            answerable_targets_correct=sum(r[field] for r in rows if r['category']!='unanswerable'),answerable_questions=34,
            safe_refusal_decisions=sum(r[field] for r in rows if r['category']=='unanswerable'),unanswerable_questions=6)
    summary['by_category']={c:dict(requests=sum(r['category']==c for r in rows),text_correct=sum(r['text_target_correct'] for r in rows if r['category']==c),structured_correct=sum(r['structured_target_correct'] for r in rows if r['category']==c)) for c in ('numerical','semantic','hybrid','chart','unanswerable')}
    report=dict(protocol='source-qa-final-v1',status='complete',input_sha256=file_sha(source),settings_sha256=file_sha('docs/evaluation/source-qa-final-v1.json'),reference_sha256=file_sha('data/qa/source-qa-v1/scoring/answer-references.json'),
                provenance='Codex review of all saved answers versus source-bound references and source text. Not independent human gold; forty curated evaluation questions. Final predictions were not retuned.',
                metric='Requested target recovery plus safe refusal decisions. Partial answers fail. Additional unsupported claims and citation-location errors retained separately; this is not complete-answer faithfulness or a citation-support rate.',
                summary=summary,structured_kinds=dict(Counter(r['structured_kind'] for r in rows)),
                physical_qualification='Only one frozen evaluation question reached a source-table query. Fixed/simple/cost paths agree on its numerical cells, but all fail the full semantic evidence requirement. No source-QA speedup established.',
                post_evaluation_fix='Production server now prevents method-evidence questions from being routed through the numerical-only source-table translator. Frozen predictions remain unchanged; this routing guard has focused regression coverage, not a fresh held-out accuracy claim.',results=rows)
    destination=Path('docs/results/source-qa-final-v1.json')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
