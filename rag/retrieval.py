"""Rank question matches and identify document-level evidence."""

import re
from collections import Counter
from pathlib import Path

from rank_bm25 import BM25Plus

from .extraction import Passage

STOP = {
    "what",
    "which",
    "when",
    "where",
    "why",
    "who",
    "how",
    "much",
    "many",
    "is",
    "are",
    "was",
    "were",
    "do",
    "does",
    "did",
    "a",
    "an",
    "the",
    "to",
    "for",
    "of",
    "in",
    "from",
    "by",
    "on",
    "and",
    "or",
    "it",
    "its",
    "this",
    "that",
    "be",
    "been",
    "have",
    "has",
    "had",
    "at",
    "as",
    "please",
    "tell",
    "me",
    "about",
    "according",
    "document",
    "pdf",
    "report",
    "main",
    "finding",
    "say",
    "state",
    "show",
    "give",
}


def terms(text):
    return [
        w[:-1] if len(w) > 4 and w.endswith("s") and not w.endswith("ss") else w
        for w in re.findall(r"\w+", text.casefold())
        if w not in STOP
    ]


def wants_overview(question):
    q = " ".join(re.findall(r"\w+", question.casefold().replace("what's", "what is")))
    q = re.sub(r"^(?:can you |could you )?(?:please )?", "", q)
    doc = r"(?:(?:this|the|my|these|our) )?(?:uploaded )?(?:documents?|pdfs?|reports?|files?|papers?|it|this|these)"
    return bool(
        re.fullmatch(
            rf"(?:what (?:is|are) {doc} (?:all )?about|what does {doc} (?:cover|discuss)|"
            rf"(?:summari[sz]e|describe|explain)(?: {doc})?|tell me about {doc}|"
            rf"(?:(?:give|provide|show) (?:me )?)?(?:a |an |the )?(?:brief |short )?"
            rf"(?:summary|overview|main idea|key points)(?: (?:of|for|from) {doc})?)(?: please)?",
            q,
        )
    )


def overview(passages):
    """Favor introductory text and recurring topics, discounting repeated material."""
    rows = []
    seen = set()
    for p in passages:
        words = frozenset(terms(p.text))
        if len(words) >= 3 and words not in seen and any(w.isalpha() for w in words):
            rows.append((p, words))
            seen.add(words)
    frequency = Counter(w for _, words in rows for w in words)
    covered = set()
    chosen = []
    for _ in range(3):

        def score(item):
            i, (_, words) = item
            novelty = words - covered
            weight = sum(frequency[w] for w in novelty) / (len(words) * len(rows))
            return weight + len(novelty) / len(words) / (i + 1)

        if not rows:
            break
        i, (p, words) = max(enumerate(rows), key=score)
        if not words - covered:
            break
        chosen.append((i, p))
        covered.update(words)
    return [p for _, p in sorted(chosen)]


def wants_workflow(question):
    words = set(terms(question))
    triggers = {
        "workflow",
        "flow",
        "pipeline",
        "methodology",
        "procedure",
        "process",
        "step",
        "stage",
        "working",
        "work",
        "method",
    }
    generic = {
        "explain",
        "describe",
        "project",
        "system",
        "study",
        "paper",
        "algorithm",
        "model",
        "proposed",
        "overall",
        "complete",
        "entire",
        "end",
        "detail",
        "detailed",
        "through",
        "walk",
        "used",
        "involved",
        "approach",
        "application",
        "here",
        "research",
        "implementation",
        "solution",
    }
    return bool(words & triggers) and not (words - triggers - generic)


def workflow_passages(pages, tokens, index):
    # Rank method descriptions, then recover neighboring steps in reading order.
    methods = set(
        terms(
            "workflow pipeline methodology procedure system architecture "
            "algorithm approach implementation processing preprocessing "
            "method input output operation framework process"
        )
    )
    sequence = set(
        terms("first next then finally initially subsequently stage step phase")
    )
    scores = index.get_scores(sorted(methods | sequence))
    anchors = []
    for i, words in enumerate(tokens):
        hits = set(words)
        if hits & (methods | sequence):
            anchors.append((scores[i] * (2 if hits & methods else 1), i))
    chosen = set()
    for _, i in sorted(anchors, key=lambda pair: -pair[0])[:8]:
        for j in (i, i + 1, i + 2, i - 1):
            if 0 <= j < len(pages) and pages[j].file == pages[i].file:
                chosen.add(j)
    return [pages[i] for i in sorted(chosen)]


class SearchIndex:
    def __init__(self, passages, warnings=()):
        self.pages = passages
        self.warnings = warnings
        self.tokens = [terms(p.text) or [""] for p in passages]
        self.index = BM25Plus(self.tokens, delta=0) if passages else None

    def search(self, query: set[str], *, minimum_coverage: float) -> list[Passage]:
        scores = self.index.get_scores(list(query))
        ranked = []
        for i, p in enumerate(self.pages):
            if scores[i] <= 0:
                continue
            body = set(self.tokens[i])
            context = set(terms(Path(p.file).stem))
            coverage = len(query & (body | context)) / len(query)
            if any(t.isdigit() and t not in body | context for t in query):
                continue
            ranked.append((coverage, scores[i], i))
        ranked.sort(reverse=True)
        return [
            self.pages[i]
            for coverage, _, i in ranked[:8]
            if coverage >= minimum_coverage
        ]
