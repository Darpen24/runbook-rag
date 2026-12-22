# Runbook RAG

[![CI](https://github.com/Darpen24/runbook-rag/actions/workflows/ci.yml/badge.svg)](https://github.com/Darpen24/runbook-rag/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

Retrieval-augmented runbook search with FAISS, cited answers and retrieval evaluation.

A reference implementation for IT teams that want answers from their own runbooks. Ask a question and it finds the relevant passages, answers from them and lists its sources. When nothing in the documents is close enough, it says so and does not call the AI model.

- **Sources on every answer,** so staff can check where it came from
- **Local index:** document chunks and vectors are stored as files on your own machine. With an external AI or embedding provider, text is still sent to that provider
- **Built-in retrieval test,** so you can measure how often it finds the right document

**Status:** runs offline on eight made-up documents with simple stand-ins for the AI and embedding models. It has not been deployed for a client or tested with live models yet. See [known gaps](#known-gaps) and the [design notes](docs/design-notes.md).

## Quick start

Requires Python 3.10 or newer; Python 3.12 was used for local validation. Clone this repository, then:

```bash
git clone https://github.com/Darpen24/runbook-rag.git
cd runbook-rag
python -m venv .venv
# macOS / Linux
source .venv/bin/activate
# Windows PowerShell (use this instead)
# .\.venv\Scripts\Activate.ps1
python -m pip install -e ".[dev]"
python -m runbook_rag ingest
python -m runbook_rag ask "What does error code 809 mean on the VPN?"
python -m runbook_rag eval
python -m pytest -q
```

The installed command `runbook-rag` is also available. No `PYTHONPATH` setup is required.

## Architecture

```mermaid
flowchart LR
    A[Markdown runbooks] --> B[Chunk and embed]
    B --> C[FAISS index]
    Q[Question] --> C
    C --> D{{Similarity threshold}}
    D -->|Relevant| E[Answer with source citations]
    D -->|Weak match| F[Refuse]
    C --> G[Retrieval evaluation]
```

The bundled demo data and prompts live in `src/runbook_rag/resources/`. Root `data/` and `prompts/` (where present) preserve the original fixtures; use the environment overrides to point at those when editing them.

## Explore the code

| Location | Purpose |
|---|---|
| `src/runbook_rag/` | Application logic and command line interface |
| `tests/` | Behavior and regression checks |
| `docs/design-notes.md` | Design choices, original implementation notes and limits |
| `docs/demo-output.txt` | Output captured from a verified offline run |
| `.github/workflows/ci.yml` | Automated lint, tests, package build and demo |

## Verified offline results

These use word hashing, not a real embedding model.

| Metric | Main set | Blind set |
|---|---|---|
| Answerable questions | 15 | 12 |
| Right document in the top 3 | 15 / 15 | 9 / 12 |
| Mean reciprocal rank | 0.956 | 0.611 |
| Answerable but refused, because the match is too weak | 2 / 15 | 8 / 12 |
| Out of scope questions refused | 4 / 4 | 3 / 4 |

The main set shares many words with the documents. The blind set is reworded, partly German, and is not used to choose settings. All 22 tests pass.

## Run it with local models

With [Ollama](https://ollama.com) no text leaves your machine:

```bash
ollama pull qwen3:8b
ollama pull qwen3-embedding:0.6b
python -m pip install -e ".[openai]"
```

Copy the Ollama block from `.env.example` to `.env`, then:

```bash
python -m runbook_rag ingest
python -m runbook_rag eval
python -m runbook_rag eval --blind
```

`eval` suggests a `MIN_SIMILARITY` for your embedding model. Run `ingest` again after changing the embedding model.

`LLM_BASE_URL` and `EMBEDDINGS_BASE_URL` work with any server that has an OpenAI-compatible API, so an EU host is a settings change. Your `OPENAI_API_KEY` is not sent to those servers. Use `LLM_API_KEY` and `EMBEDDINGS_API_KEY` instead.

This path is tested against a small stand-in server. Scores with real models have not been measured yet.

## Known gaps

- **Matches words, not meaning, offline.** "My computer is being replaced, where does the old one go?" is refused even though a laptop returns document exists. Real embeddings should handle this better, but that is untested.
- **No translation offline.** German questions find German documents, but not English ones. Embeddings that cover several languages should fix this, but that is untested.
- **Prompt injection is only filtered.** Common attempts are refused before the AI model is called and the prompt tells the model to ignore the rest. Unusual wording can still get through.
- **Markdown files only.** There is no Confluence, SharePoint or PDF import.
- **No access control.** Everyone who can run it can search every indexed document.

## Configuration and scope

Defaults run offline using a deterministic stub, which is not a language model. Copy `.env.example` to `.env` in the working directory to configure a provider. Existing environment variables take precedence. Install a provider extra with `pip install -e ".[openai]"` or `pip install -e ".[anthropic]"`. Live providers were not validated and require your own credentials.

Set `DOC_DIR` to use your own Markdown documents and `INDEX_DIR` to choose the index location. Rebuild the index after changing embeddings. Similarity thresholds depend on the embedding model.

Demo metrics describe a small synthetic fixture, not production performance. See the captured output and design notes before interpreting results.

## Development

```bash
ruff check .
python -m pytest -q
python -m build
```

## Related repositories

- [incident-triage-agent](https://github.com/Darpen24/incident-triage-agent): sorts tickets and drafts replies from runbooks
- [service-ops-data-platform](https://github.com/Darpen24/service-ops-data-platform): ticket, SLA and team reporting tables

See [contributing](CONTRIBUTING.md) and [security](SECURITY.md). Licensed under [MIT](LICENSE).
