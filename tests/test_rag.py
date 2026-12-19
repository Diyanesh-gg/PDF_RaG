import json
import unittest
from unittest.mock import patch

import pymupdf

from rag import Index, Passage, extract


class TestChat(unittest.TestCase):
    @patch("rag.luna.generate")
    def test_project_flow(self, generate):
        pages = [
            Passage("paper.pdf", 1, "text", "A study of industrial robotics."),
            Passage("paper.pdf", 3, "text", "Proposed methodology"),
            Passage("paper.pdf", 3, "text", "A camera captures a reference frame."),
            Passage("paper.pdf", 4, "OCR", "The robot adjusts its position."),
        ]
        index = Index(pages)
        generate.return_value = ("Capture a frame and adjust position.", pages[2:])
        for q in [
            "explain flow of this project",
            "How does this system work?",
            "Describe the workflow",
            "Explain the methodology",
        ]:
            reply = index.ask(q, use_luna=True)
            self.assertIn("Capture", reply["final_answer"])
            self.assertEqual(generate.call_args.args[1][-2:], pages[2:])
            self.assertIn("p. 4 (OCR)", reply["reasoning_steps"])
        generate.reset_mock()
        index.ask("Explain cash flow in 2030", use_luna=True)
        generate.assert_not_called()

    @patch(
        "rag.luna.settings",
        return_value=("dummy", "https://example.invalid/v1", "test"),
    )
    @patch("rag.luna.requests.post")
    def test_luna(self, post, settings):
        index = Index(
            [Passage("private.pdf", 3, "OCR", "Copper output reached 482 tons.")]
        )
        response = post.return_value
        response.status_code = 200

        def reply(answer, ids):
            content = json.dumps({"answer": answer, "ids": ids})
            response.json.return_value = {
                "choices": [{"message": {"content": content}}]
            }

        index.ask("Copper output?")
        index.ask("Who founded Paris?", use_luna=True)
        post.assert_not_called()
        reply("Output was 482 tons.", [0])
        for q in ["Copper output?", "What is this document about?"]:
            result = index.ask(q, use_luna=True)
            self.assertEqual(result["final_answer"], "Output was 482 tons.")
            self.assertIn("private.pdf, p. 3", result["reasoning_steps"])
            self.assertEqual(
                post.call_args.args[0], "https://example.invalid/v1/chat/completions"
            )
            self.assertNotIn("private.pdf", str(post.call_args.kwargs["json"]))
        for answer, ids in [("999 tons", [0]), ("", []), ("Unsupported", [5])]:
            reply(answer, ids)
            self.assertNotEqual(
                index.ask("Copper output?", use_luna=True)["final_answer"], answer
            )
        response.status_code = 401
        self.assertIn(
            "Check Luna", index.ask("Copper output?", use_luna=True)["final_answer"]
        )

    def test_overview(self):
        intro = Passage(
            "draft.pdf", 1, "OCR", "This study examines urban heat exposure."
        )
        index = Index(
            [
                intro,
                intro,
                Passage("draft.pdf", 2, "text", "Trees reduce heat exposure."),
            ]
        )
        for question in [
            "what is this document about",
            "What's this PDF about?",
            "Summarize this",
            "Give me a brief overview",
        ]:
            reply = index.ask(question)
            self.assertEqual(reply["final_answer"].count(intro.text), 1)
            self.assertIn("draft.pdf, p. 1 (OCR)", reply["reasoning_steps"])
        self.assertIn(
            "couldn't verify",
            index.ask("What is this document about Mars?")["final_answer"],
        )

    def test_overview_groups_and_sparse_text(self):
        index = Index(
            [
                Passage("a.pdf", 1, "text", "Wind farms supply electricity."),
                Passage("b.pdf", 1, "OCR", "1"),
            ]
        )
        answer = index.ask("Summarise these PDFs")["final_answer"]
        self.assertIn("Wind farms", answer)
        self.assertIn("b.pdf — Too little", answer)

    def test_formats(self):
        with pymupdf.open() as image, pymupdf.open() as pdf:
            src = image.new_page(width=500, height=100)
            src.insert_text((20, 55), "Copper output reached 482 tons.", fontsize=24)
            png = src.get_pixmap(matrix=pymupdf.Matrix(2, 2)).tobytes()
            for i in range(3):
                page = pdf.new_page(width=500, height=200)
                if i != 1:
                    page.insert_text(
                        (20, 30), "The regional factory opened in September 2018."
                    )
                if i:
                    page.insert_image(pymupdf.Rect(0, 60, 500, 160), stream=png)
            passages, errors = extract("factory.pdf", pdf.tobytes())
        self.assertFalse(errors, errors)
        self.assertEqual({p.page for p in passages if "482" in p.text}, {2, 3})
        index = Index(passages)
        reply = index.ask("What was copper output?")
        self.assertEqual(list(reply), ["reasoning_steps", "final_answer"])
        self.assertIn("482", reply["final_answer"])
        self.assertIn("OCR", reply["reasoning_steps"])
        self.assertIn("2018", index.ask("When was the factory opened?")["final_answer"])
        for q in [
            "What was copper revenue?",
            "What was copper output in 2025?",
            "Who founded Paris?",
        ]:
            self.assertIn("couldn't verify", index.ask(q)["final_answer"])

    def test_corrupt(self):
        index = Index(*extract("bad.pdf", b"bad"))
        self.assertIn("readable", index.ask("What year?")["final_answer"])

    @patch("rag.ollama.urlopen")
    def test_invalid_model(self, request):
        request.return_value.__enter__.return_value.read.return_value = (
            b'{"response":"{}"}'
        )
        index = Index([Passage("a.pdf", 1, "text", "Copper output reached 482 tons.")])
        self.assertIn(
            "Could not verify", index.ask("Copper output?", "local")["final_answer"]
        )
