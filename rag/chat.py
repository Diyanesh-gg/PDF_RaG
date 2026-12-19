"""Route questions and build grounded, two-field chat responses."""

import re

import requests

from . import luna, ollama
from .retrieval import (
    SearchIndex,
    overview,
    terms,
    wants_overview,
    wants_workflow,
    workflow_passages,
)


class Index(SearchIndex):
    def ask(
        self, question: str, model: str = "", *, use_luna: bool = False
    ) -> dict[str, str]:
        if self.index and wants_workflow(question):
            return self._workflow(question, model, use_luna)
        if self.index and wants_overview(question):
            return self._overview(question, use_luna)
        return self._answer(question, model, use_luna)

    def _result(self, retrieval: str, synthesis: str, answer: str) -> dict[str, str]:
        notice = " ".join(self.warnings[:3])
        return {
            "reasoning_steps": f"Retrieval: {retrieval} {notice}\nSynthesis: {synthesis}",
            "final_answer": answer,
        }

    def _remote(self, question, parts, method):
        retrieval = f"{method} selected {len(parts)} excerpts."
        try:
            answer, cited = luna.generate(question, parts)
        except (requests.RequestException, ValueError, KeyError, TypeError, IndexError):
            return self._result(
                retrieval,
                "Luna request failed or returned invalid JSON.",
                "Check Luna settings and connectivity, or select Local extracts.",
            )
        if not cited:
            return self._result(
                retrieval,
                "Insufficient supporting evidence.",
                "I couldn't verify an answer in the selected PDF text.",
            )
        sources = "; ".join(dict.fromkeys(p.source for p in cited))
        return self._result(
            f"{retrieval} Sources: {sources}",
            "Luna summarized the cited excerpts.",
            answer,
        )

    def _workflow(self, question, model, use_luna):
        if len({p.file for p in self.pages}) > 1:
            return self._result(
                "Multiple documents indexed.",
                "No workflow selected.",
                "Please index the project PDF on its own to explain its workflow.",
            )
        parts = workflow_passages(self.pages, self.tokens, self.index)
        if use_luna:
            parts = parts or overview(self.pages)
            if parts:
                return self._remote(
                    question, parts, "Workflow search with document context"
                )
        if model and parts:
            try:
                parts = ollama.select(model, question, parts)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                parts = []
        if not parts:
            return self._result(
                "No workflow passages selected.",
                "Insufficient evidence.",
                "I couldn't identify the project steps in the readable text.",
            )
        excerpts = parts[:6]
        sources = "; ".join(dict.fromkeys(p.source for p in excerpts))
        return self._result(
            f"Workflow search. Sources: {sources}",
            "Related passages in document order. Some steps may be missing.",
            "\n".join(p.text for p in excerpts),
        )

    def _overview(self, question, use_luna):
        groups = {}
        for p in self.pages:
            groups.setdefault(p.file, []).append(p)
        sources, answers, excerpts = [], [], []
        for name, group in groups.items():
            selected = overview(group)
            excerpts.extend(selected)
            sources.extend(p.source for p in selected)
            summary = " ".join(p.text for p in selected)
            answers.append(
                f"{name} — {summary or 'Too little readable text for an overview.'}"
            )
        if use_luna and excerpts:
            if len(excerpts) > 24:
                return self._result(
                    "More than 24 overview excerpts.",
                    "No request sent.",
                    "Please summarize a smaller batch of PDFs.",
                )
            return self._remote(question, excerpts, "Document overview")
        return self._result(
            f"Reviewed {len(self.pages)} passages. Sources: {', '.join(sources) or 'none'}.",
            "Selected distinct excerpts using opening position and recurring terms.",
            "\n\n".join(answers),
        )

    def _answer(self, question, model, use_luna):
        query = set(terms(question))
        if not query or not self.index:
            return self._result(
                "No searchable question or passages.",
                "No evidence selected.",
                "Please ask a more specific question."
                if self.index
                else "Please upload a readable, unlocked PDF.",
            )
        candidates = self.search(
            query, minimum_coverage=0.35 if model or use_luna else 0.8
        )
        if candidates and use_luna:
            return self._remote(question, candidates, "BM25 and query coverage")
        selected = []
        if candidates and model:
            try:
                selected = ollama.select(model, question, candidates)
            except (OSError, ValueError, KeyError, TypeError, IndexError):
                return self._result(
                    f"Ranked {len(candidates)} excerpts.",
                    "Local model unavailable or invalid output.",
                    "Could not verify the evidence. Check Ollama or use extractive mode.",
                )
        elif candidates:
            for p in candidates:
                if re.search(
                    r"\b(when|how many|how much|year|percentage)\b",
                    question,
                    re.IGNORECASE,
                ) and not re.search(r"\d", p.text):
                    continue
                if re.search(r"\bwhy\b", question, re.IGNORECASE) and not re.search(
                    r"because|due to|caused|result of", p.text, re.IGNORECASE
                ):
                    continue
                if set(terms(p.text)) - query and p.text not in [
                    s.text for s in selected
                ]:
                    selected.append(p)
                if len(selected) == 2:
                    break
        if not selected:
            return self._result(
                f"BM25 found {len(candidates)} candidate excerpts after filtering.",
                "Insufficient direct evidence to support an answer.",
                "I couldn't verify that in the readable PDF text. Please specify the document or provide more detail.",
            )
        evidence = " ".join(f'{p.source}: "{p.text}"' for p in selected)
        return self._result(
            f"BM25 and query coverage over {len(self.pages)} passages. {evidence}",
            ("Local model selected" if model else "Term matching selected")
            + " the following source text verbatim.",
            "\n".join(p.text for p in selected),
        )
