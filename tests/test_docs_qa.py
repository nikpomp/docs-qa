import json

import httpx
import pytest
from fastapi.testclient import TestClient

from app.answer import write_answer
from app.db import SessionLocal
from app.index import MAX_CHARS, index_folder, split
from app.llm import LLMError, get_llm
from app.main import app
from app.search import SearchIndex


@pytest.fixture
def client(indexed):
    with TestClient(app) as c:
        yield c
    app.dependency_overrides.clear()


def reply(answer="24 days", quote="24 days of paid leave", passage=1, found=True):
    return json.dumps({"found": found, "answer": answer, "citations": [{"passage": passage, "quote": quote}]})


def test_split_keeps_headings_and_size_limit():
    text = "Intro\n\n# One\n\n" + "\n\n".join(f"Paragraph {n} " + "x" * 300 for n in range(12)) + "\n\n# Two\n\n" + "y" * 3000
    chunks = split(text, "title")
    assert [h for h, _ in chunks][0] == "title" and {h for h, _ in chunks} == {"title", "One", "Two"}
    assert all(len(body) <= MAX_CHARS for _, body in chunks)
    joined = " ".join(body for _, body in chunks)
    assert all(f"Paragraph {n} " in joined for n in range(12)) and joined.count("y") == 3000


@pytest.mark.parametrize("mode", ["keyword", "vector", "hybrid"])
@pytest.mark.parametrize("question, source", [
    ("How many days of annual leave do employees receive?", "leave.md"),
    ("Do taxi fares need approval?", "travel.txt"),
    ("How often should I rotate credentials?", "security.txt"),
])
def test_each_mode_finds_the_right_document(indexed, mode, question, source):
    with SessionLocal() as db:
        assert SearchIndex(db).search(db, question, mode=mode)[0].chunk.source == source


@pytest.mark.parametrize("question", ["the of and", "a' | !! & (", "'; DROP TABLE chunks; --"])
def test_odd_questions_are_safe(client, question):
    assert client.post("/ask", json={"question": question}).status_code == 200
    assert client.get("/health").json()["chunks"] == 4


def test_failed_reindex_keeps_the_old_index(indexed, tmp_path, fake_llm):
    broken = fake_llm(lambda _: httpx.Response(500))
    with pytest.raises(LLMError):
        index_folder(indexed, broken)
    with SessionLocal() as db:
        assert len(SearchIndex(db).chunks) == 4


def test_api_embeddings_are_stored_and_used(folder, fake_llm):
    def embed(body):
        rows = [{"index": i, "embedding": [1.0, 0.1] if "paid leave" in t or "holiday" in t else [0.1, 1.0]}
                for i, t in enumerate(body["input"])]
        return {"data": rows[::-1]}
    embedder = fake_llm(embed)
    index_folder(folder, embedder)
    with SessionLocal() as db:
        index = SearchIndex(db, embedder)
        # "holiday" is not in the documents, so only the embedding can match it.
        assert index.search(db, "holiday", mode="vector")[0].chunk.heading == "Annual leave"


def test_answer_with_a_real_quote(client, saying):
    app.dependency_overrides[get_llm] = lambda: saying(reply())
    data = client.post("/ask", json={"question": "How many days of annual paid leave?"}).json()
    assert data["found"] and data["citations"][0]["source"] == "leave.md"


@pytest.mark.parametrize("content", [
    reply(quote="50 days of paid leave"),
    reply(passage=99),
    reply(quote=""),
    json.dumps({"found": True, "answer": "24", "citations": []}),
    json.dumps({"found": False}),
])
def test_unsupported_answers_become_refusals(indexed, saying, content):
    with SessionLocal() as db:
        hits = SearchIndex(db).search(db, "How many days of annual paid leave?")
    result = write_answer("How many days?", hits, saying(content))
    assert result["found"] is False and "24" not in result["answer"]


def test_no_passages_means_no_llm_call(fake_llm):
    def fail(_):
        raise AssertionError("LLM should not be called")
    assert write_answer("Anything?", [], fake_llm(fail))["found"] is False


def test_bad_llm_output_is_a_502(client, saying):
    app.dependency_overrides[get_llm] = lambda: saying("not json")
    assert client.post("/ask", json={"question": "annual leave"}).status_code == 502


def test_without_a_model_returns_passages(client):
    data = client.post("/ask", json={"question": "taxi approval"}).json()
    assert data["mode"] == "search" and data["answer"] is None and data["passages"][0]["source"] == "travel.txt"
    assert client.post("/ask", json={"question": "x"}).status_code == 422
