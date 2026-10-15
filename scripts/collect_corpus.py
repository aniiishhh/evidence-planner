"""Purposefully curate 100 accessible papers with overlapping browser benchmarks.

Selection is metadata/relevance/accessibility based, never numerical-outcome
based. All candidates, exclusions, source versions and PDF hashes are retained.
Respect arXiv's three-second request spacing. Re-running resumes downloads.
"""

import hashlib
import json
import re
import time
import xml.etree.ElementTree as ET
from datetime import UTC, datetime
from pathlib import Path

import httpx
import pymupdf

ATOM = {"a": "http://www.w3.org/2005/Atom"}
TOPICS = ("WebArena", "WebVoyager", "VisualWebArena", "MiniWoB")
ROOT = Path("data/corpus")


def discover(client):
    candidate_file = ROOT / "candidates.json"
    if candidate_file.exists():
        return json.loads(candidate_file.read_text())
    by_topic = []
    exclusions = []
    for topic in TOPICS:
        response = client.get(
            "https://export.arxiv.org/api/query",
            params={"search_query": f"all:{topic}", "start": 0, "max_results": 80, "sortBy": "relevance"},
        )
        response.raise_for_status()
        (ROOT / f"discovery-{topic.lower()}.xml").write_text(response.text)
        feed = ET.fromstring(response.text)
        entries = []
        for entry in feed.findall("a:entry", ATOM):
            pid = entry.findtext("a:id", namespaces=ATOM).rsplit("/", 1)[-1]
            title = " ".join(entry.findtext("a:title", namespaces=ATOM).split())
            abstract = " ".join(entry.findtext("a:summary", namespaces=ATOM).split())
            if topic.lower() not in (title + " " + abstract).lower():
                exclusions.append(
                    {"paper_id": pid, "topic": topic, "reason": "Benchmark name absent from title/abstract"}
                )
                continue
            entries.append(
                {
                    "paper_id": pid,
                    "base_id": re.sub(r"v\d+$", "", pid),
                    "title": title,
                    "abstract": abstract,
                    "topic": topic,
                    "published": entry.findtext("a:published", namespaces=ATOM),
                    "updated": entry.findtext("a:updated", namespaces=ATOM),
                    "authors": [
                        a.findtext("a:name", namespaces=ATOM) for a in entry.findall("a:author", ATOM)
                    ],
                    "pdf_url": f"https://arxiv.org/pdf/{pid}",
                    "abstract_url": f"https://arxiv.org/abs/{pid}",
                }
            )
        by_topic.append(entries)
        print(json.dumps({"topic": topic, "eligible": len(entries)}), flush=True)
        time.sleep(3.1)
    # Round-robin maintains topic diversity while preserving relevance order within each query.
    seen, candidates = set(), []
    for i in range(max(map(len, by_topic))):
        for entries in by_topic:
            if i >= len(entries) or entries[i]["base_id"] in seen:
                continue
            seen.add(entries[i]["base_id"])
            candidates.append(entries[i])
    result = {
        "discovered_at": datetime.now(UTC).isoformat(),
        "topics": TOPICS,
        "selection": "Round-robin arXiv relevance ranks; benchmark named in title/abstract; one pinned version per paper; five pilot papers retained.",
        "candidates": candidates,
        "metadata_exclusions": exclusions,
    }
    candidate_file.write_text(json.dumps(result, indent=2) + "\n")
    return result


def main():
    ROOT.mkdir(parents=True, exist_ok=True)
    (ROOT / "papers").mkdir(exist_ok=True)
    client = httpx.Client(
        timeout=60,
        follow_redirects=True,
        headers={"User-Agent": "CSE510-EvidencePlanner/0.1 (academic corpus research)"},
    )
    try:
        discovered = discover(client)
        manifest_file = ROOT / "manifest.json"
        if manifest_file.exists():
            report = json.loads(manifest_file.read_text())
        else:
            pilot = json.loads(Path("data/pilot/paper-manifest.json").read_text())
            report = {
                "schema": "paper-corpus-v1",
                "target": 100,
                "selection": discovered["selection"],
                "qualification": "Curated accessible browser-agent evidence corpus; not a random literature sample or proof of compatible experiments.",
                "papers": [
                    dict(p, base_id=re.sub(r"v\d+$", "", p["paper_id"]), split="development", topic="pilot")
                    for p in pilot["papers"]
                ],
                "download_failures": [],
            }
        # A fresh checkout already has the pinned manifest but not the ignored
        # PDFs. Restore those exact versions before considering new candidates.
        for paper in report["papers"]:
            target = Path(paper["pdf_path"])
            if target.exists() and hashlib.sha256(target.read_bytes()).hexdigest() == paper["sha256"]:
                continue
            start = time.perf_counter()
            url = paper.get("pdf_url", f"https://arxiv.org/pdf/{paper['paper_id']}")
            try:
                response = client.get(url)
                response.raise_for_status()
                if hashlib.sha256(response.content).hexdigest() != paper["sha256"]:
                    raise ValueError("Pinned PDF hash differs; manifest was not changed")
                target.parent.mkdir(parents=True, exist_ok=True)
                temp = target.with_suffix(".download")
                temp.write_bytes(response.content)
                temp.replace(target)
                print(json.dumps({"restored": paper["paper_id"]}), flush=True)
            except (httpx.HTTPError, ValueError) as e:
                report["download_failures"].append(
                    {
                        "paper_id": paper["paper_id"],
                        "error_type": type(e).__name__,
                        "phase": "restore_pinned_source",
                    }
                )
            remaining = 3.1 - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)
        present = {p["base_id"] for p in report["papers"]}
        for index, candidate in enumerate(discovered["candidates"]):
            if len(report["papers"]) >= report["target"]:
                break
            if candidate["base_id"] in present:
                continue
            start = time.perf_counter()
            pid = candidate["paper_id"]
            target = ROOT / "papers" / f"{pid}.pdf"
            try:
                if not target.exists():
                    response = client.get(candidate["pdf_url"])
                    response.raise_for_status()
                    if not response.content.startswith(b"%PDF-") or len(response.content) > 35_000_000:
                        raise ValueError("Not a PDF or above declared 35 MB per-paper limit")
                    temp = target.with_suffix(".download")
                    temp.write_bytes(response.content)
                    temp.replace(target)
                with pymupdf.open(target) as doc:
                    if doc.is_encrypted or doc.page_count == 0:
                        raise ValueError("Encrypted or empty PDF")
                    pages = doc.page_count
                # Future source-QA evaluation papers are assigned before extraction/model tuning.
                split = "evaluation" if index % 5 == 4 else "development"
                report["papers"].append(
                    dict(
                        candidate,
                        pdf_path=str(target),
                        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),
                        pages=pages,
                        split=split,
                        retrieved_at=datetime.now(UTC).isoformat(),
                    )
                )
                present.add(candidate["base_id"])
                print(
                    json.dumps({"downloaded": len(report["papers"]), "paper_id": pid, "pages": pages}),
                    flush=True,
                )
            except (httpx.HTTPError, ValueError, RuntimeError) as e:
                report["download_failures"].append({"paper_id": pid, "error_type": type(e).__name__})
                print(json.dumps({"failed": pid, "error_type": type(e).__name__}), flush=True)
            manifest_file.write_text(json.dumps(report, indent=2) + "\n")
            remaining = 3.1 - (time.perf_counter() - start)
            if remaining > 0:
                time.sleep(remaining)
        manifest_file.write_text(json.dumps(report, indent=2) + "\n")
        available = sum(
            Path(p["pdf_path"]).exists()
            and hashlib.sha256(Path(p["pdf_path"]).read_bytes()).hexdigest() == p["sha256"]
            for p in report["papers"]
        )
        print(json.dumps({"available": available, "target": report["target"]}), flush=True)
    finally:
        client.close()


if __name__ == "__main__":
    main()
