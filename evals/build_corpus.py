"""Write the Python language reference bundled with Python to corpus/.

    python -m evals.build_corpus
"""
from pathlib import Path

from pydoc_data.topics import topics

# These three topics repeat the text of many smaller ones.
SKIP = {"compound", "specialnames", "types"}


def build(folder: Path = Path("corpus")) -> int:
    folder.mkdir(exist_ok=True)
    kept = {name: text for name, text in topics.items() if name not in SKIP}
    for name, text in kept.items():
        (folder / f"{name}.txt").write_text(text, encoding="utf-8")
    return len(kept)


if __name__ == "__main__":
    print(f"Wrote {build()} documents")
