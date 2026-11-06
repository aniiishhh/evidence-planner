"""Bounded structural chart questions answered from stored fields, without pixels."""

import re
from time import perf_counter

from evidence_planner.revamp.access import Reads

MAX_STRUCTURAL_CHARTS = 4

STRUCTURE = re.compile(r'\b(axes|axis|legend|series|labels?|categories|variables|quantities|metrics?|scale)\b', re.I)
VISUAL = re.compile(r'\b(highest|lowest|best|worst|greater|smaller|largest|smallest|higher|lower|'
                    r'outperform\w*|increas\w*|decreas\w*|ris(?:e|es|ing)|falls?|trend\w*|'
                    r'plateau\w*|gap\w*|improv\w*|declin\w*|chang\w*|compar\w*|rank\w*|'
                    r'difference\w*|ratios?|maximum|minimum|growth|reversal\w*|faster|slower|'
                    r'better|worse|wins?|beats?)\b|how\s+(?:many|much)', re.I)


def structural_request(question):
    if VISUAL.search(question) or not STRUCTURE.search(question):
        return False
    return bool(re.search(r'\b(what|which|name|list|identify|describe)\b', question, re.I))


def stored_chart_context(api, question, result, regions):
    """Only explicit structural requests qualify; comparisons still read images."""
    started = perf_counter()
    if not structural_request(question):
        return None
    rd = Reads(api.store)
    records = []
    for rid in regions[:MAX_STRUCTURAL_CHARTS]:
        try:
            region = api.native.regions[rid]
            record = rd.get('figure:' + rid.removeprefix('region:'))
            data = record['data']
        except (KeyError, ValueError):
            continue
        axes = [a for a in data.get('axes', []) if a.get('label')]
        series = [s for s in data.get('series', []) if s.get('label')]
        panels = [p for p in data.get('panels', []) if p.get('label')]
        needs_axes = bool(re.search(r'\b(axes|axis|variables|quantities|metrics?)\b', question, re.I))
        needs_series = bool(re.search(r'\b(legend|series)\b', question, re.I))
        needs_categories = bool(re.search(r'\b(categories|category)\b', question, re.I))
        needs_scale = bool(re.search(r'\bscale\b', question, re.I))
        categories = [t['text'] for a in axes if a.get('side') in {'x', 'bottom'}
                      for t in a.get('ticks', []) if t.get('text')]
        if ((needs_axes and len(axes) < 2) or (needs_series and not series)
                or (needs_categories and not categories)
                or (needs_scale and not any(a.get('scale') not in {None, '', 'unknown'} for a in axes))):
            continue
        if not axes and not series:
            continue
        lines = [f'Stored metadata for source chart {rid}. These are labels and experiment settings, not measured coordinates.',
                 'Caption: ' + region['data'].get('original_caption', '')]
        lines.extend(f"Panel: {p['label']}" for p in panels)
        for axis in axes:
            line = f"Axis ({axis.get('side', 'unspecified side')}): {axis['label']}"
            if axis.get('scale') not in {None, '', 'unknown'}:
                line += '; scale: ' + axis['scale']
            lines.append(line)
        lines.extend(f"Series: {series['label']}" for series in series)
        if categories:
            lines.append('Horizontal category/setting labels: ' + ', '.join(dict.fromkeys(categories)))
        records.append({'id': record['id'], 'kind': 'chart_metadata', 'text': '\n'.join(lines),
                        'source': api.source(region, rd),
                        'qualification': 'Stored structural interpretation; no image was read for this answer.'})
    if not records:
        return None
    existing = {e.get('id') for e in result['evidence']}
    result['evidence'].extend(r for r in records if r['id'] not in existing)
    return {'status': 'metadata_only', 'method': 'stored_structural_chart_metadata', 'model': None,
            'metadata_record_ids': [r['id'] for r in records], 'images': [], 'omitted_regions': [],
            'elapsed_ms': (perf_counter() - started) * 1000, 'work': dict(rd.work)}
