"""Static M2a dependency snapshot; never imports app modules or changes indexes."""

import ast
import hashlib
import json
from collections import defaultdict
from pathlib import Path

DESTINATION = Path("data/revamp/contracts-v1/dependency-audit.json")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    paths = sorted(p for folder in ("src/evidence_planner", "scripts", "tests") for p in Path(folder).rglob("*.py") if "__pycache__" not in p.parts)
    modules = {}
    for path in paths:
        if path.parts[0] == "src":
            parts = list(path.with_suffix("").parts[1:])
            if parts[-1] == "__init__":
                parts.pop()
            modules[".".join(parts)] = str(path)
    reverse = defaultdict(list)
    records = []
    for path in paths:
        tree = ast.parse(path.read_text())
        module = next((m for m, p in modules.items() if p == str(path)), None)
        package = module if path.name == "__init__.py" else module.rpartition(".")[0] if module else ""
        edges, dynamic = [], []
        for node in ast.walk(tree):
            names = []
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                base = package.split(".") if package else []
                if node.level:
                    base = base[:len(base) - node.level + 1]
                    name = ".".join(base + ([node.module] if node.module else []))
                else:
                    name = node.module or ""
                names = [name] + [name + "." + a.name for a in node.names]
            elif isinstance(node, ast.Call) and ((isinstance(node.func, ast.Name) and node.func.id == "__import__") or (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")):
                dynamic.append(node.lineno)
            for name in names:
                if name in modules:
                    edge = {"target": modules[name], "line": node.lineno}
                    if edge not in edges:
                        edges.append(edge)
                        reverse[modules[name]].append({"path": str(path), "line": node.lineno})
        records.append({
            "path": str(path), "sha256": sha(path),
            "internal_imports": sorted(edges, key=lambda e: (e["target"], e["line"])),
            "dynamic_import_lines": dynamic,
            "definitions": [{"name": n.name, "line": n.lineno} for n in tree.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))],
        })
    for record in records:
        record["imported_by"] = sorted(reverse[record["path"]], key=lambda e: (e["path"], e["line"]))
    protected = defaultdict(list)
    model_files = [
        "artifacts/evaluation/v1/models.json", "artifacts/evaluation/vector-v1/models.json",
        "artifacts/evaluation/reuse-v1/model.json", "artifacts/evaluation/analytical-v1/model.json",
        "artifacts/source-table-calibration-v1/model.json",
    ]
    models = []
    for name in model_files:
        data = json.loads(Path(name).read_text())
        implementation = data.get("implementation", {})
        models.append({"path": name, "sha256": sha(name), "implementation_bindings": implementation})
        for source, expected in implementation.items():
            if source.startswith(("src/", "scripts/")):
                protected[source].append({"model": name, "expected_sha256": expected, "current_sha256": sha(source), "matches": sha(source) == expected})
    descriptors = []
    for name in ("artifacts/automatic-corpus.json", "artifacts/semantic-corpus.json", "artifacts/evidence-units-corpus.json"):
        data = json.loads(Path(name).read_text())
        descriptors.append({"path": name, "sha256": sha(name), "index": data.get("index"), "dataset": data.get("dataset")})
    web = Path("src/evidence_planner/web/app.js")
    endpoints = []
    for i, line in enumerate(web.read_text().splitlines(), 1):
        if 'api("/api/' in line:
            endpoints.append({"path": str(web), "line": i, "code": line.strip()})
    payload = {
        "protocol": "revamp-dependency-audit-v1",
        "qualification": "Static Python imports include function-local imports; dynamic loading, external invocations and JSON/UI references require the accompanying manual ledger. Zero imports is not proof of dead code. No runtime modules imported and no data removed.",
        "runtime_entry_points": ["evidence_planner.cli:main (pyproject.toml)", "server.serve", "ExperimentAPI.interpret/run/table_run/answer"],
        "python_file_count": len(records), "source_modules": len(modules),
        "files": records, "frozen_code_bindings": dict(sorted(protected.items())),
        "cost_models": models, "active_baseline_descriptors": descriptors,
        "web_endpoint_calls": endpoints,
    }
    DESTINATION.parent.mkdir(parents=True, exist_ok=True)
    DESTINATION.write_text(json.dumps(payload, indent=2) + "\n")
    print(json.dumps({"python_files": len(records), "source_modules": len(modules), "frozen_bound_files": len(protected), "descriptor_count": len(descriptors), "output": str(DESTINATION)}))


if __name__ == "__main__":
    main()
