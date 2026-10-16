"""Six pinned ChartQA validation images plus two scientific plots.

Underlying tables and answer files never enter the chart extraction adapters.
Same language model and prompt answer from each extracted table.
"""

import hashlib
import json
from pathlib import Path
from urllib.parse import quote

import httpx

from evidence_planner.charts import DePlot, answer_from_table, relaxed_match, vision_table


def dataset():
    root = Path("data/benchmarks/chartqa")
    manifest = root / "manifest.json"
    if manifest.exists():
        return json.loads(manifest.read_text())
    source = json.loads(Path("data/benchmarks/chartqa/selection-source.json").read_text())
    revision = source["revision"]
    selected = []
    seen = set()
    # Bounded numeric-answer development comparison, preselected before any model inference.
    for item in source["val_human"]:
        try:
            float(item["label"].rstrip("%").replace(",", ""))
        except ValueError:
            continue
        if item["imgname"] in seen or any(
            w in item["query"].lower() for w in ("color", "colour", "blue", "green", "red", "yellow")
        ):
            continue
        selected.append(item)
        seen.add(item["imgname"])
        if len(selected) == 6:
            break
    (root / "inputs").mkdir(parents=True, exist_ok=True)
    (root / "scoring").mkdir(exist_ok=True)
    entries = []
    for item in selected:
        stem = Path(item["imgname"]).stem
        url = f"https://raw.githubusercontent.com/vis-nlp/ChartQA/{revision}/ChartQA%20Dataset/val/png/{quote(item['imgname'])}"
        response = httpx.get(url, timeout=45)
        response.raise_for_status()
        image = root / "inputs" / item["imgname"]
        image.write_bytes(response.content)
        entries.append(
            {
                "id": stem,
                "image": str(image),
                "sha256": hashlib.sha256(response.content).hexdigest(),
                "question": item["query"],
                "split": "official_validation_development_only",
            }
        )
        (root / "scoring" / f"{stem}.json").write_text(
            json.dumps({"label": item["label"], "provenance": "ChartQA-human-official"})
        )
    result = {
        "revision": revision,
        "source": "https://github.com/vis-nlp/ChartQA",
        "selection": "First six distinct validation images with numeric answers, excluding color-referencing questions; development subset, not final evaluation.",
        "entries": entries,
    }
    manifest.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    frozen = dataset()
    revision = json.loads(Path("data/benchmarks/deplot-model.json").read_text())["revision"]
    deplot = DePlot(revision)
    results = []
    science = [
        {
            "id": "agentoccam-fig5",
            "image": "data/extracted/2410.13825v2/fe5ecc44d07d071e/picture-4-page8-0.png",
        },
        {"id": "step-fig7", "image": "data/extracted/2310.03720v4/11633c0d7d12619a/picture-6-page10-0.png"},
    ]
    for item in frozen["entries"] + science:
        print(f"Chart {item['id']}", flush=True)
        tables = {}
        for method in ("deplot", "qwen3-vl-32b", "gemma4-31b-it"):
            try:
                result = (
                    deplot.table(item["image"])
                    if method == "deplot"
                    else vision_table(item["image"], model=method)
                )
                if "question" in item:
                    # Only after extraction: separate downstream reasoning and scoring.
                    result["qa"] = answer_from_table(result["table"], item["question"])
                    gold = json.loads(Path(f"data/benchmarks/chartqa/scoring/{item['id']}.json").read_text())
                    result["relaxed_match"] = relaxed_match(result["qa"]["answer"], gold["label"])
                    result["label"] = gold["label"]
                tables[method] = result
            except (RuntimeError, ValueError, httpx.HTTPError) as e:
                tables[method] = {"status": "failed", "error_type": type(e).__name__}
        results.append({"item": item, "methods": tables})
        report = {
            "chartqa": frozen,
            "deplot_load_ms": deplot.load_ms,
            "results": results,
            "qualification": "Small curated development test; same downstream reasoner. Scientific chart accuracy not independently scored; source output remains approximate.",
        }
        Path("artifacts/chart-experiment.json").write_text(json.dumps(report, indent=2) + "\n")
        print(
            json.dumps(
                {
                    "id": item["id"],
                    "methods": {
                        m: {k: v for k, v in r.items() if k in ("elapsed_ms", "relaxed_match", "status")}
                        for m, r in tables.items()
                    },
                }
            ),
            flush=True,
        )


if __name__ == "__main__":
    main()
