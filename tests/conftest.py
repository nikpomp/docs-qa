import os

os.environ["DATABASE_URL"] = os.environ.get(
    "TEST_DATABASE_URL", "postgresql+psycopg://docsqa:docsqa@localhost:5432/docsqa_test")
os.environ["LLM_API_KEY"] = ""

import json

import httpx
import pytest

from app.index import index_folder
from app.llm import LLMClient

DOCS = {
    "leave.md": "# Annual leave\n\nEmployees receive 24 days of paid leave each year.\n\n"
                "# Sick leave\n\nA doctor's note is needed after three days of illness.",
    "travel.txt": "Travel claims\n*************\n\nSubmit receipts within 30 days. Taxi fares need a manager's approval.",
    "security.txt": "Passwords\n=========\n\nRotate credentials every quarter and never share them.",
}


@pytest.fixture
def folder(tmp_path):
    for name, text in DOCS.items():
        (tmp_path / name).write_text(text)
    return tmp_path


@pytest.fixture
def indexed(folder):
    index_folder(folder)
    return folder


@pytest.fixture
def fake_llm():
    """Build a client whose replies come from a function of the request body."""
    def build(respond):
        def handle(request):
            body = respond(json.loads(request.content))
            return body if isinstance(body, httpx.Response) else httpx.Response(200, json=body)
        return LLMClient("http://llm.test/v1", "key", "test-model", httpx.MockTransport(handle))
    return build


@pytest.fixture
def saying(fake_llm):
    return lambda content: fake_llm(lambda _: {"choices": [{"message": {"content": content}}]})
