"""AxCell-inspired cell roles and source-local result linking with vision repair.

This is a model-reviewed layer, never independent ground truth. It may repair
Docling row/column alignment using the source crop, retaining both outputs.
"""

import base64
import hashlib
import json
import re
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .ingestion import numeric_candidate
from .provider import Voyager


class LinkedCell(BaseModel):
    model_config = ConfigDict(extra="forbid")
    row_label: str
    column_label: str
    raw_value: str
    raw_unit: Literal["percent", "ratio", "seconds", "count", "tokens", "unknown"]
    metric: Literal["success", "latency", "actions", "tokens", "unknown"]
    agent_kind: Literal["machine", "human", "unknown"]
    source_cell_index: int | None
    caveat: str | None


class LinkedTable(BaseModel):
    model_config = ConfigDict(extra="forbid")
    benchmark: str | None
    measurements: list[LinkedCell]
    issues: list[str]


def parse_result_markdown(text):
    rows, issues, seen = [], [], set()
    for line in text.splitlines():
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.strip().strip("|").split("|")]
        if len(parts) != 5 or parts[0].lower() == "configuration" or all(set(p) <= set("-: ") for p in parts):
            continue
        label, metric, unit, value, agent = parts
        candidate = numeric_candidate(value)
        if not candidate:
            issues.append(f"Unparsed value for {label}: {value}")
            continue
        identity = (label, metric)
        if identity in seen:
            issues.append(f"Repeated configuration/metric: {label}, {metric}")
            continue
        seen.add(identity)
        if candidate["explicit_unit"] == "percent":
            unit = "percent"
        rows.append(
            LinkedCell(
                row_label=label,
                column_label=metric,
                raw_value=candidate["raw_value"],
                raw_unit=unit.lower(),
                metric=metric.lower(),
                agent_kind=agent.lower(),
                source_cell_index=None,
                caveat="Model roles, not independently verified",
            )
        )
    if not rows:
        raise ValueError("No valid result rows in model table")
    return LinkedTable(benchmark=None, measurements=rows, issues=issues)


def parse_wide_table(text, captions):
    """Keep visible configuration columns; select an explicit overall result column.

    Transposed/misaligned tables and tables with only site breakdowns are refused
    by this bounded parser. Their raw output remains available for later linking.
    """
    lines = []
    for line in text.splitlines():
        if "|" in line:
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            if not all(set(c) <= set("-: ") for c in cells):
                lines.append(cells)
    if len(lines) < 2:
        raise ValueError("No full table in source repair")
    header, *body = lines
    keys = [re.sub(r"[^a-z]", "", c.lower()) for c in header]
    scores = [
        i
        for i, key in enumerate(keys)
        if key in ("sr", "srpercent", "successrate", "successrateoverall", "overall")
        or key.startswith("sr")
        and "ac" not in key
        and "ua" not in key
    ]
    if len(scores) != 1:
        raise ValueError("No unique overall result column; keep raw table for contextual linking")
    score = scores[0]
    labels = [
        i
        for i, key in enumerate(keys)
        if re.search(r"model|agent|method|publication|configuration|cot|uahint|backbone|input", key)
    ]
    if not labels:
        raise ValueError("No explicit method/configuration columns")
    unit_supported = "%" in header[score] or "%" in " ".join(captions)
    rows, issues, identities = [], [], set()
    for row in body:
        if len(row) != len(header):
            issues.append("Mismatched header/body column counts")
            continue
        value = numeric_candidate(row[score])
        if value is None:
            issues.append("Unparsed overall result value")
            continue
        label = "; ".join(f"{header[i]}={row[i]}" for i in labels)
        if label in identities:
            issues.append(f"Ambiguous repeated configuration: {label}")
            continue
        identities.add(label)
        unit = "percent" if unit_supported or value["explicit_unit"] == "percent" else "unknown"
        agent = "human" if re.search(r"\bhuman\b", label, re.I) else "machine"
        rows.append(
            LinkedCell(
                row_label=label,
                column_label=header[score],
                raw_value=value["raw_value"],
                raw_unit=unit,
                metric="success",
                agent_kind=agent,
                source_cell_index=None,
                caveat="Configuration roles read from source column labels; model transcription remains unverified",
            )
        )
    if not rows:
        raise ValueError("No valid numerical rows")
    return LinkedTable(benchmark=None, measurements=rows, issues=issues)


def link_table(document_path, table_index):
    path = Path(document_path)
    raw = json.loads(path.read_text())
    table = raw["tables"][table_index]
    region = next(
        r
        for r in json.loads((path.parent / "regions.json").read_text())
        if r["kind"] == "table" and r["index"] == table_index
    )
    image = Path(region["crop"])
    captions = [
        raw["texts"][int(c["$ref"].split("/")[-1])]["text"]
        for c in table.get("captions", [])
        if c["$ref"].startswith("#/texts/")
    ]
    source_cells = table.get("data", {}).get("table_cells", [])
    api = Voyager(timeout=120)
    try:
        r = api.chat(
            [
                {
                    "role": "system",
                    "content": "Transcribe the COMPLETE source table as a concise markdown table. Preserve every original "
                    "column including Model/Agent/Method, CoT/UA flags, units, subset labels and numerical values. "
                    "Flatten multi-level column headers into unique complete names such as Success Rate Overall. "
                    "Repeat visually merged metadata on each affected body row. Do not normalize, summarize, select columns, "
                    "or infer missing values. Use the printed checkmarks/crosses. Output only the table with one header row.",
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": json.dumps({"caption": captions})},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": "data:image/png;base64,"
                                + base64.b64encode(image.read_bytes()).decode()
                            },
                        },
                    ],
                },
            ],
            model="qwen3-vl-32b",
            max_tokens=1600,
        )
    finally:
        api.close()
    choice = r["response"]["choices"][0]
    if choice.get("finish_reason") == "length":
        raise ValueError("Table linking truncated: raw response retained in cache, no records published")
    linked = parse_wide_table(choice["message"]["content"], captions)
    checked = []
    cells = list(enumerate(source_cells))
    for claim in linked.measurements:
        item = claim.model_dump()
        try:
            value = Decimal(claim.raw_value)
            if not value.is_finite():
                raise InvalidOperation
        except InvalidOperation:
            checked.append(dict(item, validation="invalid_numeric_string"))
            continue
        matching = []
        for ci, cell in cells:
            candidate = numeric_candidate(cell.get("text", ""))
            if candidate and Decimal(candidate["raw_value"]) == value:
                matching.append(ci)
        pointer_valid = claim.source_cell_index in matching
        checked.append(
            dict(
                item,
                numeric_source_cells=matching,
                validation="numeric_token_present_model_roles_unverified"
                if matching
                else "value_not_in_docling_numeric_cells",
                source_pointer_valid=pointer_valid,
                precision_preserved=any(
                    numeric_candidate(cells[ci][1]["text"])["raw_value"] == claim.raw_value for ci in matching
                ),
            )
        )
    report = {
        "model": r["request"]["model"],
        "elapsed_ms": r["elapsed_ms"],
        "replayed": r["replayed"],
        "table_index": table_index,
        "source_document": str(path),
        "source_crop": str(image),
        "crop_sha256": hashlib.sha256(image.read_bytes()).hexdigest(),
        "page": region["page"],
        "caption": captions,
        "interpretation": linked.model_dump(),
        "checked_claims": checked,
        "raw_model_table": choice["message"]["content"],
        "repair_protocol": "crop_only_full_table_v2",
        "qualification": "Automatic vision repair and cell-role linking. Numeric token presence alone does not verify method/metric/unit association.",
    }
    target = path.parent / f"table-{table_index}-linked.json"
    target.write_text(json.dumps(report, indent=2) + "\n")
    return report
