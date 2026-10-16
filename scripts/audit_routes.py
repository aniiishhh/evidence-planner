"""Report route dominance against measured winners, never enforce routing quotas."""

import hashlib
import json
import math
from collections import Counter
from pathlib import Path

from evidence_planner.evaluation import latency_summary
from evidence_planner.text_indexing import atomic_json


def distribution(values):
    counts = Counter(values)
    total = sum(counts.values())
    return {
        "counts": dict(sorted(counts.items())),
        "largest_share": max(counts.values()) / total if total else 0,
        "entropy_bits": -sum(n / total * math.log2(n / total) for n in counts.values()),
    }


def summarize(cases):
    chosen = distribution(c["selected"] for c in cases)
    fastest = distribution(min(c["median_ms"], key=c["median_ms"].get) for c in cases)
    errors = []
    for c in cases:
        for candidate in c["explain"]["candidates"]:
            key = candidate["plan"]
            if c["family"] == "hybrid":
                key += ":" + candidate["join"]
            actual = c["median_ms"][key]
            errors.append(abs(candidate["estimated_ms"] - actual) / max(actual, 1e-9))
    regrets = [c["median_ms"][c["selected"]] / min(c["median_ms"].values()) for c in cases]
    return {
        "requests": len(cases),
        "chosen": chosen,
        "fastest": fastest,
        "within_10_percent_of_fastest": sum(r <= 1.1 for r in regrets),
        "execution_regret": latency_summary(regrets),
        "candidate_absolute_relative_cost_error": latency_summary(errors),
        "diagnostic": "investigate_estimator_dominance"
        if chosen["largest_share"] > 0.8 and fastest["largest_share"] < 0.7
        else "dominant_workload_winner"
        if fastest["largest_share"] > 0.8
        else "multiple_measured_winners",
    }


def main():
    sources, strata = {}, []
    for path in sorted(Path("artifacts/evaluation/v1/evaluation").glob("*.json")):
        report = json.loads(path.read_text())
        if report["status"] != "complete":
            raise ValueError("Incomplete evaluation")
        sources[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        for family in ("numerical", "hybrid"):
            cases = [c for c in report["results"] if c["family"] == family]
            strata.append(
                {
                    "track": report["track"],
                    "size": report["size"],
                    "family": family,
                    **summarize(cases),
                    "templates": {
                        t: summarize([c for c in cases if c["template"] == t])
                        for t in sorted({c["template"] for c in cases})
                    },
                }
            )
    if len(strata) != 16:
        raise ValueError("Missing strata")
    result = {
        "scope": "Read-only audit of frozen numerical/hybrid v1 evaluation; no refit or new timing.",
        "source_sha256": sources,
        "policy": "Deterministic minimum estimated valid cost. No randomness, forced alternation or quotas. Investigate chosen dominance against measured fastest and template composition.",
        "diagnostic_thresholds": {
            "investigate": "chosen largest share >80%, measured fastest largest share <70%",
            "dominant_workload_winner": "measured fastest largest share >80%",
            "qualification": "Descriptive flags, not acceptance targets or statistical tests. Tiny timing differences can change the fastest ID; retain the 10% practical-tie count.",
        },
        "strata": strata,
    }
    atomic_json("docs/results/routing-audit-v1.json", result)
    lines = [
        "# Routing diversity audit: frozen evaluation v1",
        "",
        "These are the original held-out timings, grouped by query family and template. No workloads, coefficients or winners were changed for this audit. Identical input and unchanged resource state should select the same plan; workload variation should create justified crossovers.",
        "",
        "| Track, 50K observations | Family | Chosen routes | Measured fastest | Within 10% |",
        "| --- | --- | --- | --- | --- |",
    ]
    for s in strata:
        if s["size"] != 50000:
            continue

        def counts(d):
            return ", ".join(f"{p}: {n}" for p, n in d["counts"].items())

        lines.append(
            f"| {s['track']} | {s['family']} | {counts(s['chosen'])} | {counts(s['fastest'])} | {s['within_10_percent_of_fastest']}/{s['requests']} |"
        )
    lines += [
        "",
        "P02 is metadata-posting-first; P04 is a covering numerical order. P09 starts with metadata and a semantic semijoin; P10 starts with numerical order and a semantic semijoin. Join implementations remain candidates even when they lose.",
        "",
        "The source-shaped hybrid total selects P09 for 50/72 requests (69%). All 36 configuration point lookups favor P09. Within the same modality+agent ranking template, P10 wins 22/36 and P09 wins 14/36. Controlled hybrid ranking also crosses over: P09 wins 16/30 and P10 wins 14/30. This is real query-dependent routing, not alternation for display.",
        "",
        "P01 scans, non-covering P03, and hash semijoins often lose here. Their losses remain evidence; we do not inflate their selection shares. A family/template with one measured winner is legitimate. The numerical planner has misses, including one P03 aggregate winner; cost errors and every scale/template distribution are in the JSON.",
        "",
        "The completed [vector study](vector-evaluation-v1.md) adds P05 subset-flat, P06 global-flat, P07 HNSW and P08 IVF. Across 40 nonempty real-paper exact k=5 cases, chosen routes are P05:24/P06:8/P08-all:8, while measured fastest routes are P05:6/P06:8/P08-all:26. The model underselects exhaustive IVF; this is an estimation gap rather than missing workload diversity. Approximate contracts exercise HNSW and partial IVF with their recall losses retained. Nearest-vector recall is distinct from semantic relevance.",
        "",
        "The [reuse study](reuse-evaluation-v1.md) varies entry state for identical numerical queries. At 50K with both reuse types ready, controlled choices are P04:10/P11:19/P12:6 and source-shaped choices are P04:17/P11:9/P12:16. A live query switches P02 to P12 on an identical repeat, while a cheap ordered query can bypass its cache. All 42 cold source-shaped requests select P04; that concentrated regime is retained because the alternative timings support it, and is not presented as a routing benefit. An always-warm fixed cache can also beat planner totals.",
        "",
        "Ongoing routing checks compare chosen and measured-fastest distributions within query family, template, scale, quality contract and cache/resource state. Investigate excessive concentration when other methods are measurably better, improve statistics/costs on calibration data, and require a freshly frozen confirmation workload before claiming the repair generalizes. Purposeful crossover scenarios are separate from representative workloads. No per-method quota, forced rotation or random selection is used; identical inputs and unchanged relevant state should remain deterministic.",
    ]
    Path("docs/results/routing-audit-v1.md").write_text("\n".join(lines) + "\n")
    print(json.dumps({"strata": len(strata), "large_scale": [s for s in strata if s["size"] == 50000]}))


if __name__ == "__main__":
    main()
