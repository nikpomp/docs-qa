from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from app.answer import write_answer
from app.db import Base, SessionLocal, engine
from app.llm import LLMClient, LLMError, get_embedder, get_llm
from app.search import SearchIndex


@asynccontextmanager
async def lifespan(app: FastAPI):
    Base.metadata.create_all(engine)
    with SessionLocal() as db:
        app.state.index = SearchIndex(db, get_embedder())
    yield


app = FastAPI(title="Docs Q&A", lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)


class Passage(BaseModel):
    source: str
    heading: str
    text: str


class Citation(BaseModel):
    source: str
    heading: str
    quote: str


class Answer(BaseModel):
    mode: str
    found: bool | None = None
    answer: str | None = None
    citations: list[Citation] = []
    passages: list[Passage]


@app.get("/", include_in_schema=False)
def home():
    return FileResponse(Path(__file__).parent / "index.html")


@app.get("/health")
def health(request: Request):
    return {"status": "ok", "chunks": len(request.app.state.index.chunks)}


@app.post("/ask", response_model=Answer)
def ask(body: Question, request: Request, llm: LLMClient | None = Depends(get_llm)):
    try:
        with SessionLocal() as db:
            hits = request.app.state.index.search(db, body.question)
        passages = [Passage(source=h.chunk.source, heading=h.chunk.heading, text=h.chunk.text) for h in hits]
        if llm is None:
            return Answer(mode="search", passages=passages)
        return Answer(mode="answer", passages=passages, **write_answer(body.question, hits, llm))
    except LLMError as exc:
        raise HTTPException(502, str(exc)) from exc
