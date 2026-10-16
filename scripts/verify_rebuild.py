"""Isolated offline rebuild: saved canonical data/embeddings, no network calls."""
import json
import tempfile
from pathlib import Path
from time import perf_counter

import numpy as np

from evidence_planner.datasets import load_dataset
from evidence_planner.executor import execute
from evidence_planner.models import Query
from evidence_planner.server import runtime_planner
from evidence_planner.source_references import file_sha
from evidence_planner.source_table_contracts import SourceTableQuery
from evidence_planner.source_table_runtime import load_source_tables
from evidence_planner.storage import Store
from evidence_planner.vectors import VectorStore


def main():
    root=Path.cwd()
    automatic=json.loads(Path('artifacts/automatic-corpus.json').read_text())
    semantic=json.loads(Path('artifacts/semantic-corpus.json').read_text())
    report=dict(protocol='isolated-rebuild-v1', network_calls=0, rebuilt=[], checks=[])
    started=perf_counter()
    with tempfile.TemporaryDirectory(prefix='evidence-rebuild-') as temp:
        for name,path in [('automatic',automatic['dataset']),('mock','data/generated/mock-v2-911.json')]:
            rows,entities=load_dataset(path)
            target=Path(temp)/name
            t=perf_counter()
            Store.build(target,rows,entities)
            with Store(target) as store:
                report['rebuilt'].append(dict(name=name,input_sha256=file_sha(path),observations=len(rows),build_ms=(perf_counter()-t)*1000,generation=json.loads(store.db[b'meta/manifest'])['sha256']))
                # Three real populations; every independently implemented native path.
                populations=sorted({(r.reporting_group,r.metric_id) for r in rows})[:3]
                for group,metric in populations:
                    q=Query(reporting_group=group,metric_id=metric,k=3,filters={'agent_kind':'machine'})
                    expected=[o.id for o in sorted([o for o in rows if o.reporting_group==group and o.metric_id==metric and o.agent_kind=='machine' and not o.conflict], key=lambda o:(-o.value,o.id))[:3]]
                    for plan in ('P01','P02','P03','P04'):
                        assert execute(store,q,plan).ids==expected
                        report['checks'].append(dict(dataset=name,plan=plan,group=group,passed=True))
                if name=='automatic':
                    planner=load_source_tables(root,store,runtime_planner(root).numerical)
                    cols=list(planner.catalog.columns.values())
                    col=next(c for c in cols if c['paper_id']=='2307.13854v4' and c['header']=='SR')
                    query=SourceTableQuery(paper_id=col['paper_id'],table_indices=[col['table_index']],columns=[col['id']],operation='rank',rank_column=col['id'],k=3)
                    result=planner.run(store,query,compare=True)
                    assert [r['cells'][col['id']]['claims'][0]['raw_value'] for r in result['execution']['rows']]==['14.41','11.70','8.75']
                    report['source_composition']=dict(strategy=result['execution']['strategy'],alternatives=list(result['alternatives']),source_values_checked=True)
        path=Path(semantic['index'])
        records=json.loads((path/'records.json').read_text())
        matrix=np.load(path/'vectors.npy',mmap_mode='r')
        t=perf_counter()
        target=Path(temp)/'vectors'
        # Saved vectors are already normalized: normalizing again can change float32 bits.
        # Test fresh index construction and canonical ordering, not byte identity.
        VectorStore.build(target,records,matrix,model=semantic['manifest']['model'],source_generation=semantic['manifest']['source_generation'])
        with_original=VectorStore(path)
        rebuilt=VectorStore(target)
        try:
            agreements=[]
            for pos in (0,len(records)//2,len(records)-1):
                a=with_original.search(matrix[pos],k=5,plan='P05',mode='exact')
                b=rebuilt.search(matrix[pos],k=5,plan='P05',mode='exact')
                agree=[h['id'] for h in a['hits']]==[h['id'] for h in b['hits']]
                agreements.append(agree)
                assert agree
            report['rebuilt'].append(dict(name='full_corpus_flat_and_rocksdb_metadata',count=len(records),dimension=matrix.shape[1],build_and_check_ms=(perf_counter()-t)*1000,neighbor_agreements=agreements))
        finally:
            with_original.close()
            rebuilt.close()
    report.update(status='complete',elapsed_ms=(perf_counter()-started)*1000,qualification='Fresh temporary RocksDB and full Flat index rebuild from saved canonical inputs and actual embeddings. Not a fresh PDF download, model re-extraction, ANN retraining, or complete frozen workload rerun.')
    destination=Path('docs/results/isolated-rebuild-v1.json')
    destination.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(dict(status=report['status'],checks=len(report['checks']),output=str(destination))))


if __name__=='__main__':
    main()
