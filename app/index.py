"""Split documents into chunks and store them.

    python -m app.index corpus/
"""
import re
import sys
from pathlib import Path

from pypdf import PdfReader
from sqlalchemy import delete

from app.db import Base, Chunk, SessionLocal, engine
from app.llm import LLMClient, get_embedder

MAX_CHARS = 1200
UNDERLINE = re.compile(r"^([*=\-~^])\1{2,}$")


def read(path: Path) -> str:
    if path.suffix.lower() == ".pdf":
        return "\n\n".join(page.extract_text() or "" for page in PdfReader(path).pages)
    return path.read_text(encoding="utf-8")


def heading_of(paragraph: str) -> str | None:
    """Recognise '# Title' and titles underlined with ***, ===, --- and similar."""
    lines = paragraph.strip().splitlines()
    if lines and lines[0].startswith("#"):
        return lines[0].lstrip("# ").strip()
    if len(lines) >= 2 and UNDERLINE.match(lines[1].strip()):
        return lines[0].strip()
    return None


def split(text: str, title: str) -> list[tuple[str, str]]:
    """Group paragraphs into (heading, text) chunks without crossing a heading.

    The last paragraph is repeated in the next chunk so that a sentence such as
    "in this case..." keeps the context it refers to.
    """
    chunks, heading, current = [], title, []

    def flush():
        body = "\n\n".join(current).strip()
        if body and not (len(current) == 1 and heading_of(body)):
            chunks.append((heading[:300], body))

    for paragraph in re.split(r"\n\s*\n", text):
        if not paragraph.strip():
            continue
        if new_heading := heading_of(paragraph):
            flush()
            heading, current = new_heading, []
        elif current and len("\n\n".join([*current, paragraph])) > MAX_CHARS:
            flush()
            overlap = current[-1]
            current = [overlap] if len(overlap) + len(paragraph) <= MAX_CHARS else []
        # A single paragraph longer than the limit is cut into pieces.
        pieces = [paragraph[i:i + MAX_CHARS] for i in range(0, len(paragraph), MAX_CHARS)]
        for piece in pieces[:-1]:
            current = [*current, piece]
            flush()
            current = []
        current.append(pieces[-1])
    flush()
    return chunks


def index_folder(folder: Path, embedder: LLMClient | None = None) -> int:
    """Replace the index with the documents in a folder, in one transaction."""
    files = sorted(p for p in folder.rglob("*") if p.suffix.lower() in {".txt", ".md", ".pdf"})
    chunks = [Chunk(source=str(p.relative_to(folder)), heading=heading, text=text)
              for p in files for heading, text in split(read(p).replace("\x00", ""), p.stem)]
    if not chunks:
        raise ValueError(f"No readable .txt, .md or .pdf files in {folder}")
    if embedder:
        for chunk, vector in zip(chunks, embedder.embed([f"{c.heading}\n{c.text}" for c in chunks]), strict=True):
            chunk.embedding = vector
    Base.metadata.create_all(engine)
    with SessionLocal.begin() as db:
        db.execute(delete(Chunk))
        db.add_all(chunks)
    return len(chunks)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m app.index FOLDER")
    print(f"Indexed {index_folder(Path(sys.argv[1]), get_embedder())} chunks")
