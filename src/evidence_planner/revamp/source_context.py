"""Bounded lexical retrieval of literal paper definitions for source-schema compilation."""

import math
import re
from collections import Counter, defaultdict

STOP = frozenset(
    "a an and are as at be been both by can do does for from has have how i in into is it its of on or our per than that the their these they this those to use using was we were what when where which who why with within would you".split()
)


def terms(text):
    result = []
    for token in re.findall(r"[\w]+(?:[+-][\w]+)*", text.casefold()):
        if len(token) <= 1 or token in STOP:
            continue
        # Normalize ordinary plural words for search only. Source identifiers,
        # literal row predicates and stored quotations are never rewritten.
        if token.isalpha() and len(token) > 4:
            if token.endswith("ies"):
                token = token[:-3] + "y"
            elif token.endswith("s") and not token.endswith(("ss", "us", "is")):
                token = token[:-1]
        result.append(token)
    return result


def checked_span(record, span):
    data = record["data"]
    text = (
        data["source"]["text"]
        if record.get("kind") == "cell"
        else data.get("text") or data.get("raw_item", {}).get("text", "")
    )
    start, end = span["char_span"]
    if (
        record["id"] != span["source_id"]
        or record["paper_id"] != span["paper_id"]
        or not 0 <= start < end <= len(text)
        or text[start:end] != span["quote"]
        or span["id"] != f"{record['id']}@{start}:{end}"
    ):
        raise ValueError("Condition support differs from its pinned source span")
    return span["quote"]


class SourceContext:
    """Candidate context is not a semantic assertion or a scientific join key."""

    def __init__(self, records):
        self.fragments, self.postings = {}, defaultdict(set)
        self.lengths = {}
        self.sources = {}
        self.code_sources = set()
        for record in records:
            data = record["data"]
            if data.get("raw_item", {}).get("label") == "code":
                self.code_sources.add(record["id"])
                continue
            if data.get("excluded_reason") or data.get("default_retrievable") is False:
                continue
            section = " / ".join(data.get("section_path", []))
            if re.search(r"\b(prompts?|bibliography|references)\b", section, re.I):
                continue
            text = data.get("text") or data.get("raw_item", {}).get("text", "")
            if data.get("raw_item", {}).get("label") in {"section_header", "page_header", "page_footer"}:
                continue
            self.sources[record["id"]] = record
            words = list(re.finditer(r"\S+", text))
            for offset in range(0, len(words), 200):
                window = words[offset : offset + 224]
                if not window:
                    continue
                start, end = window[0].start(), window[-1].end()
                quote = text[start:end]
                counts = Counter(terms(quote))
                if not counts:
                    continue
                sid = f"{record['id']}@{start}:{end}"
                self.fragments[sid] = {
                    "id": sid,
                    "source_id": record["id"],
                    "paper_id": record["paper_id"],
                    "char_span": [start, end],
                    "quote": quote,
                    "section": section,
                }
                self.lengths[sid] = sum(counts.values())
                for term, count in counts.items():
                    self.postings[term].add((sid, count))
        self.average = sum(self.lengths.values()) / len(self.lengths) if self.lengths else 1

    def search(self, question, paper_ids=(), *, limit=8, max_chars=12000):
        scores = defaultdict(float)
        allowed = set(paper_ids)
        n = sum(s["paper_id"] in allowed for s in self.fragments.values()) if allowed else len(self.fragments)
        for term in set(terms(question)):
            posting = [(sid, count) for sid, count in self.postings.get(term, ())
                       if not allowed or self.fragments[sid]["paper_id"] in allowed]
            idf = math.log(1 + (n - len(posting) + 0.5) / (len(posting) + 0.5))
            for sid, frequency in posting:
                if allowed and self.fragments[sid]["paper_id"] not in allowed:
                    continue
                length = self.lengths[sid] / self.average
                scores[sid] += idf * frequency * 2.2 / (frequency + 1.2 * (0.25 + 0.75 * length))
        selected, chars = [], 0
        for sid in sorted(scores, key=lambda key: (-scores[key], key)):
            item = self.fragments[sid]
            if len(selected) == limit:
                break
            if chars + len(item["quote"]) > max_chars:
                continue
            # Avoid spending the context budget on substantially overlapping windows.
            start, end = item["char_span"]
            if any(
                s["source_id"] == item["source_id"]
                and max(0, min(end, s["char_span"][1]) - max(start, s["char_span"][0])) > (end - start) / 2
                for s in selected
            ):
                continue
            selected.append(dict(item))
            chars += len(item["quote"])
        return selected

    def merge_passages(self, lexical, passages, *, limit=8, max_chars=12000):
        """Fuse exact FAISS passage matches with lexical context by source identity."""
        scores, items = defaultdict(float), {}
        for rank, passage in enumerate(passages):
            source_id = "source_text:" + passage["parent_paragraph_id"]
            record = self.sources.get(source_id)
            if record is None:
                continue
            bounds = passage.get("char_span")
            if bounds is None:
                source = record["data"].get("text") or record["data"].get("raw_item", {}).get("text", "")
                if source != passage["text"]:
                    continue
                bounds = [0, len(source)]
            start, end = bounds
            span = {
                "id": f"{source_id}@{start}:{end}",
                "source_id": source_id,
                "paper_id": record["paper_id"],
                "char_span": [start, end],
                "quote": passage["text"],
                "section": " / ".join(passage.get("section_path", [])),
            }
            checked_span(record, span)
            items[span["id"]] = span
            scores[span["id"]] += 1 / (60 + rank)
        for rank, span in enumerate(lexical):
            items[span["id"]] = span
            scores[span["id"]] += 1 / (60 + rank)
        selected, chars = [], 0
        for source_id in sorted(scores, key=lambda key: (-scores[key], key)):
            span = items[source_id]
            if len(selected) == limit:
                break
            start, end = span["char_span"]
            overlaps = any(s["source_id"] == span["source_id"] and
                           max(0, min(end, s["char_span"][1]) - max(start, s["char_span"][0]))
                           > min(end-start, s["char_span"][1]-s["char_span"][0]) / 2
                           for s in selected)
            if not overlaps and chars + len(span["quote"]) <= max_chars:
                selected.append(span)
                chars += len(span["quote"])
        return selected
