"""Requests to an OpenAI-compatible server such as Ollama, checked against a small local one."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from runbook_rag.answer import answer_question
from runbook_rag.config import Settings
from runbook_rag.embeddings import HashingEmbeddings, build_embeddings
from runbook_rag.evals import suggest_threshold
from runbook_rag.ingest import build_index
from runbook_rag.llm import build_llm
from runbook_rag.search import DocumentSearch


@pytest.fixture()
def server():
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append((self.path, self.headers["Authorization"], body))
            if self.path.endswith("/embeddings"):
                texts = body["input"] if isinstance(body["input"], list) else [body["input"]]
                if not all(isinstance(t, str) for t in texts):  # like Ollama
                    self.send_error(400)
                    return
                vectors = HashingEmbeddings().embed_documents(texts)
                reply = {"object": "list", "model": body["model"], "usage": {"prompt_tokens": 1, "total_tokens": 1},
                         "data": [{"object": "embedding", "index": i, "embedding": v} for i, v in enumerate(vectors)]}
            else:
                message = {"role": "assistant", "content": "<think>\nlet me see\n</think>\n\nUse 12 characters [1]."}
                reply = {"id": "1", "object": "chat.completion", "created": 1, "model": body["model"],
                         "choices": [{"index": 0, "finish_reason": "stop", "message": message}],
                         "usage": {"prompt_tokens": 5, "completion_tokens": 5, "total_tokens": 10}}
            data = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args):
            pass

    httpd = HTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_port}/v1/", requests
    httpd.shutdown()


def test_local_server_is_used_for_both_models(server, tmp_path, monkeypatch):
    url, requests = server
    monkeypatch.setenv("OPENAI_API_KEY", "real-openai-key")
    settings = Settings(
        embeddings_provider="openai", embeddings_model="nomic-embed-text", embeddings_base_url=url, index_dir=tmp_path
    )
    index = build_index(settings)
    llm = build_llm("openai", "qwen3:8b", url, "none")
    answer = answer_question("How many characters must a password have?", index, llm)
    assert answer.text == "Use 12 characters [1]."

    embeddings = [body["input"] for path, _, body in requests if path.endswith("/embeddings")]
    assert all(text.startswith("search_document: ") for text in embeddings[0])
    assert embeddings[-1][0].startswith("search_query: ")
    chat = requests[-1][2]
    assert (chat["model"], chat["temperature"], chat["reasoning_effort"]) == ("qwen3:8b", 0, "none")
    # The OpenAI key must never be sent to another server.
    assert {auth for _, auth, _ in requests} == {"Bearer ollama"}


def test_qwen_embedding_adds_its_instruction_to_questions_only(server):
    url, requests = server
    embeddings = build_embeddings("openai", "qwen3-embedding:0.6b", url)
    embeddings.embed_documents(["VPN guide"])
    embeddings.embed_query("vpn error")
    assert requests[0][2]["input"] == ["VPN guide"]
    assert requests[1][2]["input"][0].endswith("Query: vpn error")


def test_document_search_returns_whole_documents_once():
    matches = DocumentSearch(Settings().doc_dir, HashingEmbeddings()).search("VPN error code 809", k=3)
    assert matches[0].source == "vpn_setup.md"
    assert "809" in matches[0].text
    assert len({m.source for m in matches}) == 3
    assert isinstance(matches[0].score, float)


def test_threshold_lands_in_the_gap():
    assert suggest_threshold([(0.8, True), (0.6, True)], [0.2, 0.3]) == 0.45
    # One wrong document on top should not pull the threshold down.
    assert suggest_threshold([(0.8, True), (0.25, False)], [0.3]) == 0.55
