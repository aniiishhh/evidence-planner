"""Publish validated source attribute records without changing measurements or vectors."""

import argparse
import json
from pathlib import Path

from evidence_planner.revamp.attribute_graph import overlay
from evidence_planner.revamp.overlay_publication import publish
from evidence_planner.revamp.source_adapter import read

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--activate', action='store_true')
    args = parser.parse_args()
    stage_path = 'data/revamp/attributes-v1/stage.json'
    staged = read(stage_path)
    base = read(staged['base_descriptor'])
    records = [json.loads(line) for line in (Path(base['path']) / 'canonical.jsonl').open()]
    outputs = [read(e['path']) for e in staged['outputs']]
    additions = overlay(records, outputs)
    result = publish(stage_path, additions, code_paths=[
        'src/evidence_planner/revamp/attribute_graph.py', 'scripts/publish_attributes.py'], activate=args.activate)
    print(json.dumps({'added': len(additions), **result}), flush=True)
