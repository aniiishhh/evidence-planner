"""Verify saved delivery inputs and activation without inference or reevaluation."""
import argparse
import json
from pathlib import Path

from evidence_planner.analytical_planner import AnalyticalPlanner
from evidence_planner.readonly_store import ReadOnlyStore
from evidence_planner.server import runtime_planner
from evidence_planner.source_answers import verify_answer_bundle
from evidence_planner.source_references import file_sha, verify_bundle
from evidence_planner.source_table_runtime import load_source_tables
from evidence_planner.vectors import VectorStore


def files(root):
    paths=set()
    def add(path):
        path=Path(path)
        if path.is_file():
            paths.add(path)
        else:
            raise ValueError(f'Required delivery input missing: {path}')
    for path in Path('artifacts').rglob('*.json'):
        # Delivery metadata is outside its own digest set; historical attempts
        # are preserved locally but not needed for current runtime activation.
        if 'delivery' not in path.parts and ('evaluation' in path.parts or path.parent==Path('artifacts') or path.parent.name in ('source-table-calibration-v1','source-qa-final-v1')):
            add(path)
    for folder in ('src', 'scripts', 'tests'):
        for path in Path(folder).rglob('*'):
            if path.is_file() and '__pycache__' not in path.parts and path.suffix in ('.py', '.js', '.css', '.html'):
                add(path)
    for name in ('README.md', 'PRODUCT.md', 'pyproject.toml', 'uv.lock'):
        add(name)
    for path in Path('docs').rglob('*'):
        if path.is_file():
            add(path)
    for path in Path('docs/evaluation').glob('*.json'):
        add(path)
    automatic=json.loads(Path('artifacts/automatic-corpus.json').read_text())
    add(automatic['dataset'])
    add('data/generated/mock-v2-911.json')
    add('data/pilot/fixture.json')
    manifest=json.loads(Path('data/corpus/manifest.json').read_text())
    add('data/corpus/manifest.json')
    for path in Path('data/revamp').rglob('*.json'):
        # Candidate generations are immutable derived artifacts, verified by
        # their own tracked descriptors rather than sweeping every old build.
        if 'generations' not in path.relative_to('data/revamp').parts:
            add(path)
    for p in manifest['papers']:
        add(p['pdf_path'])
        if file_sha(p['pdf_path'])!=p['sha256']:
            raise ValueError('Pinned source PDF changed')
    for m in json.loads(Path('artifacts/extraction-corpus.json').read_text()):
        add(Path(m['output'])/'document.json')
        add(Path(m['output'])/'manifest.json')
    data=json.loads(Path(automatic['dataset']).read_text())
    for source in data['entities']['evidence']:
        for key in ('source_document','crop'):
            if source.get(key):
                add(source[key])
    for path in Path('data/benchmarks').rglob('*'):
        if path.is_file():
            add(path)
    for path in Path('data/qa/source-qa-v1').rglob('*.json'):
        add(path)
    for path in Path('data/qa/source-qa-v2').rglob('*.json'):
        add(path)
    for path in Path('data/qa/source-qa-generic-v3').rglob('*.json'):
        add(path)
    add('data/qa/reference-corrections-v3.json')
    for path in Path('artifacts/mixed-planner').glob('*.json'):
        add(path)
    for name in ('final-bounded', 'targeted-final'):
        add(f'artifacts/source-qa-generic-v3-mixed-v3/predictions_{name}.json')
    for path in Path('docs/results').glob('*.json'):
        add(path)
    descriptor=json.loads(Path('artifacts/semantic-corpus.json').read_text())
    for name in ('manifest.json','records.json','vectors.npy','flat.faiss','hnsw.faiss','ivf.faiss'):
        add(Path(descriptor['index'])/name)
    units_report = Path('artifacts/evidence-units-corpus.json')
    if units_report.exists():
        units_desc = json.loads(units_report.read_text())
        for name in ('manifest.json','records.json','vectors.npy','flat.faiss','hnsw.faiss','ivf.faiss'):
            add(Path(units_desc['index'])/name)
    return sorted(paths)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--write-manifest',action='store_true')
    args=parser.parse_args()
    root=Path.cwd()
    path=Path('delivery-manifest.json')
    if args.write_manifest:
        paths=files(root)
        report=dict(protocol='local-delivery-v1',files={str(p):file_sha(p) for p in paths},qualification='Credential-free saved-input manifest, not a binary archive. RocksDB generation compatibility is verified separately; live writable database files are not byte-hashed. Inference caches and historical alternatives are optional backup inputs.')
        path.write_text(json.dumps(report,indent=2)+'\n')
    report=json.loads(path.read_text())
    for name,expected in report['files'].items():
        if file_sha(name)!=expected:
            raise ValueError(f'Delivery hash mismatch: {name}')
    references=verify_bundle(root)
    answers=verify_answer_bundle(root)
    descriptor=json.loads(Path('artifacts/semantic-corpus.json').read_text())
    vectors=VectorStore(descriptor['index'])
    stores={}
    try:
        planner=runtime_planner(root,vectors.manifest)
        automatic=json.loads(Path('artifacts/automatic-corpus.json').read_text())
        for name,index in [('automatic',automatic['index']),('mock','data/indexes/mock-v2-911'),('fixture','data/indexes/pilot-v2')]:
            stores[name]=ReadOnlyStore(index)
        analytical=AnalyticalPlanner.from_artifacts(root,stores)
        assert analytical is not None
        assert load_source_tables(root,stores['automatic'],planner.numerical) is not None
    finally:
        for store in stores.values():
            store.close()
        vectors.close()
    print(json.dumps(dict(status='verified',hashed_files=len(report['files']),source_reference_files=references['verified_source_files'],source_answer_validation=answers.get('status','verified'),runtime_models='numerical/hybrid, vector, reuse, analytical, source composition',network_calls=0)))


if __name__=='__main__':
    main()
