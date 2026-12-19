# Folio — Chat with your PDFs

Folio is a Streamlit app for asking questions about searchable PDFs, scanned pages, and documents that mix text and images. Each answer includes a retrieval summary with page references so you can check the source.

**Try it locally without an API key.** Folio uses PyMuPDF, RapidOCR, and BM25+ to find and quote relevant text. You can also connect Ollama for local passage selection or an OpenAI-compatible API for generated answers.

[Quick start](#quick-start) · [Answer providers](#answer-providers) · [Python usage](#python-usage) · [Development](#development)

## Quick start

Use Python 3.12 and Git. Run these commands from a terminal.

```sh
git clone https://github.com/Diyanesh-gg/PDF_RaG.git
cd PDF_RaG
python -m venv .venv
```

If your system uses `python3`, use it to create the virtual environment.

**Windows PowerShell**

```powershell
.\.venv\Scripts\python -m pip install -r requirements.txt
.\.venv\Scripts\python -m streamlit run app.py --server.address 127.0.0.1
```

**macOS and Linux**

```sh
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python -m streamlit run app.py --server.address 127.0.0.1
```

Open [Folio on localhost](http://127.0.0.1:8501).

1. Upload one or more PDFs in **Your library**. Use distinct filenames to keep citations clear.
2. Leave **Local extracts** selected and click **Index PDFs**. Check the sidebar for unreadable pages.
3. Ask a question such as “What is this document about?” or “What was copper output?”
4. Compare the answer with the cited page. If text is missing or garbled, enable **Run OCR on every page** and index again.

Each question searches the current library independently. Include the subject in follow-up questions. For a workflow question such as “How does this system work?”, index one project PDF at a time.

## Answer providers

| Sidebar option | How it answers | Setup |
| --- | --- | --- |
| **Local extracts** | Quotes passages selected by local search | Included by default |
| **Ollama** | Uses a local model to select supporting passages for questions, then quotes them | Run Ollama at `127.0.0.1:11434` and enter an installed instruction model’s name |
| **Luna API** | Generates an answer from selected passages using an OpenAI-compatible Chat Completions endpoint | Configure the three environment variables below |

### Configure Luna API

Copy [`.env.example`](.env.example) to `.env` in the project root if you don't already have one. For OpenAI, use the following format and replace both placeholders.

```dotenv
LUNA_API_KEY=your_private_api_key
LUNA_BASE_URL=https://api.openai.com/v1
LUNA_MODEL=your_chat_completions_model_id
```

For another compatible provider, enter its HTTPS base URL and model ID. Folio appends `/chat/completions` when needed. Environment variables take precedence over `.env`. Reload the app and choose **Luna API**.

> [!IMPORTANT]
> Luna API sends your question and selected PDF text to the configured provider. Use local mode for documents that must stay on your machine. Keep `.env` private and never include keys or confidential PDFs in issues or pull requests.

## How retrieval works

1. **Extract text.** PyMuPDF reads the text layer. RapidOCR processes rendered pages with images or little text. Folio filters low-confidence OCR lines and skips text already present in the native layer.
2. **Build the index.** Folio cleans the text, splits long passages into overlapping windows, and retains the filename, page number, and extraction method for each passage.
3. **Find evidence.** BM25+ and question-term coverage rank factual matches. Overview questions favor opening passages and recurring topics. Workflow questions look for methods and nearby steps in reading order.
4. **Answer or abstain.** Folio returns a two-field JSON object. If it cannot find enough evidence, it asks for clarification or reports the gap.

The index lives in session memory. Changing the uploaded files or OCR setting clears the index and chat history. **Clear conversation** keeps the index.

### Example response

For “What was copper output?” with a sample scanned page in local mode, the response looks like this.

```json
{
  "reasoning_steps": "Retrieval: BM25 and query coverage over 1 passages. production.pdf, p. 2 (OCR): \"Copper output reached 482 tons.\" \nSynthesis: Term matching selected the following source text verbatim.",
  "final_answer": "Copper output reached 482 tons."
}
```

## Python usage

Run this from the repository root with a PDF named `report.pdf`. The example uses local extraction and search.

```python
import json
from pathlib import Path

from rag import Index, extract

pdf = Path("report.pdf")
passages, warnings = extract(pdf.name, pdf.read_bytes())
index = Index(passages, warnings)
response = index.ask("What is this document about?")
print(json.dumps(response, indent=2, ensure_ascii=False))
```

## Limitations

- English questions work best. Keyword search can miss paraphrases or return a related passage that only partially answers the question.
- OCR can confuse digits and lose table structure. Folio reads text in images but cannot infer values from unlabeled charts.
- Luna checks include citation IDs and numeric overlap. These checks cannot establish that every generated claim follows from the cited text. Verify important details against the original pages.

## Development

| Path | Responsibility |
| --- | --- |
| [`app.py`](app.py) | Streamlit interface and session state |
| [`rag/extraction.py`](rag/extraction.py) | PDF parsing, OCR, and text cleanup |
| [`rag/retrieval.py`](rag/retrieval.py) | Indexing, ranking, and passage selection |
| [`rag/chat.py`](rag/chat.py) | Question routing and JSON responses |
| [`rag/luna.py`](rag/luna.py) and [`rag/ollama.py`](rag/ollama.py) | Provider adapters |
| [`tests/`](tests/) | Regression tests with generated PDFs and simulated provider responses |

Run the offline test suite from the repository root with the virtual environment activated.

```sh
python -m unittest -v
```

### Contributing

For a retrieval bug, include the question, expected answer, actual response, and a small synthetic or redacted PDF that reproduces the problem. For a code change, add a focused regression test and run the suite before opening a pull request.
