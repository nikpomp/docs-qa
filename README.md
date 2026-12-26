# Docs Q&A

Answers questions from your own documents, shows the exact quote behind each answer, and says so when the documents do not cover the question.

**Stack:** Python, FastAPI, PostgreSQL full-text search, scikit-learn, NumPy, any OpenAI-compatible LLM and embedding API, pytest, Docker, GitHub Actions

## How it works

1. **Index.** PDF, Markdown and text files are split at headings into chunks of up to 1,200 characters.
2. **Retrieve.** PostgreSQL keyword search and vector search run separately, then reciprocal rank fusion merges the two rankings. Vectors come from an embedding API, or from local LSA when none is configured.
3. **Answer.** The LLM sees the top five passages and must quote them.
4. **Verify.** Code checks that each quote really appears in the cited passage. An answer with no valid quote becomes a refusal.

## Results

Corpus: 79 topics from the Python language reference, 520 chunks. Test set: 35 answerable questions, labelled with the evidence a correct passage must contain, and 10 questions the documents cannot answer.

| Retrieval | Right passage first | Right passage in top 5 | MRR@10 |
|---|---|---|---|
| Keyword | 42.9% | 60.0% | 0.519 |
| Vector (local LSA) | 34.3% | **82.9%** | 0.544 |
| Hybrid | **45.7%** | 77.1% | **0.588** |

Hybrid ranks the right passage first most often, but vector search alone finds it in the top five more often. With 35 questions, each one is worth 2.9 points, so small gaps are not conclusive.

Known misses are mostly vocabulary gaps: "walrus operator" against the reference's formal wording, for example. API embeddings have not been measured.

### Written answers

Measured with `gemini-3.5-flash-lite` on all 45 questions in December 2026:

| | Result |
|---|---|
| Unanswerable questions refused | 10 of 10 |
| Answerable questions answered with a verified quote | 25 of 35 |
| Of those 25, correct when read by hand | 24 (one was incomplete) |

The other 10 answerable questions were refused, six of them because retrieval had not put the right passage in the top five. The app prefers no answer to an unsupported one, so better retrieval is the next improvement. The unanswerable questions are mostly far from the topic, which makes them easier to refuse.

## Run it

```bash
docker compose up -d
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # LLM settings are optional
python -m evals.build_corpus         # or put your own files in corpus/
python -m app.index corpus
uvicorn app.main:app --reload
```

Open <http://localhost:8000>. Restart the app after re-indexing.

## Test and evaluate

```bash
docker compose exec db createdb -U docsqa docsqa_test
python -m pytest
python -m evals.run
python -m evals.run --answers --delay 3.4   # calls your LLM provider and may cost money
```

## Limits

- Vectors are searched in memory. A large collection would need pgvector or a vector database.
- A verified quote proves where an answer came from, not that the answer is right.
- There is no login, so do not index private documents on a public server.
