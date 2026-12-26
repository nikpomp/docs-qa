"""Minimal client for any OpenAI-compatible chat completions endpoint."""
import time

import httpx

from app.config import get_settings


RETRY_STATUSES = {429, 503}  # rate limited, overloaded
MAX_ATTEMPTS = 3
MAX_WAIT = 10


class LLMError(RuntimeError):
    pass


class LLMClient:
    def __init__(self, base_url: str, api_key: str, model: str, transport: httpx.BaseTransport | None = None):
        self.model = model
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0, "calls": 0}
        self._http = httpx.Client(
            base_url=base_url.rstrip("/") + "/",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=60,
            transport=transport,
        )

    def _post(self, path: str, body: dict) -> dict:
        """Post JSON, retrying briefly when the provider is busy."""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            try:
                response = self._http.post(path, json=body)
                if response.status_code in RETRY_STATUSES and attempt < MAX_ATTEMPTS:
                    after = response.headers.get("retry-after", "")
                    time.sleep(min(float(after) if after.isdigit() else 2**attempt, MAX_WAIT))
                    continue
                response.raise_for_status()
                return response.json()
            except httpx.HTTPStatusError as exc:
                raise LLMError(f"LLM request failed with status {exc.response.status_code}") from exc
            except (httpx.HTTPError, ValueError) as exc:
                raise LLMError(f"LLM request failed: {type(exc).__name__}") from exc
        raise AssertionError("unreachable")

    def chat(self, messages: list[dict], **options) -> dict:
        """Send a chat request and return the assistant message."""
        body = {"model": self.model, "messages": messages, "temperature": 0, **options}
        data = self._post("chat/completions", body)
        try:
            message = data["choices"][0]["message"]
        except (KeyError, IndexError, TypeError) as exc:
            raise LLMError("LLM response had no message") from exc
        used = data.get("usage") or {}
        self.usage["calls"] += 1
        for key in ("prompt_tokens", "completion_tokens"):
            self.usage[key] += used.get(key, 0)
        return message

    def embed(self, texts: list[str], batch: int = 64) -> list[list[float]]:
        vectors = []
        for start in range(0, len(texts), batch):
            part = texts[start:start + batch]
            data = self._post("embeddings", {"model": self.model, "input": part})
            try:
                rows = sorted(data["data"], key=lambda row: row["index"])
                vectors += [row["embedding"] for row in rows]
            except (KeyError, TypeError) as exc:
                raise LLMError("Embedding response was not in the expected format") from exc
        if len(vectors) != len(texts):
            raise LLMError("Embedding response has the wrong number of vectors")
        return vectors


def get_embedder() -> LLMClient | None:
    s = get_settings()
    if not (s.llm_api_key and s.embedding_model):
        return None
    return LLMClient(s.llm_base_url, s.llm_api_key, s.embedding_model)


def get_llm() -> LLMClient | None:
    """Return the configured client, or None when no model is set up."""
    s = get_settings()
    if not (s.llm_api_key and s.llm_model):
        return None
    return LLMClient(s.llm_base_url, s.llm_api_key, s.llm_model)
