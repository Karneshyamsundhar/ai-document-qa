# AI Document Q&A Service

Upload PDFs, ask questions in plain English, and get answers that cite the file and page they came from.

**Live demo:** https://ai-document-qa-app-sty7.onrender.com ([API docs](https://ai-document-qa-app-sty7.onrender.com/docs))

The page opens at once. Its free server sleeps when idle, so the first action can take up to a minute. Everyone shares the same documents and they are cleared on restart, so do not upload anything private.

**Stack:** Python, FastAPI, Retrieval-Augmented Generation (RAG), SQLite and NumPy vector store, OpenAI-compatible LLM API, pytest, Docker, GitHub Actions

## Screenshots

An answer with its source, quoted from the page it came from:

![An answer about annual leave with a citation to page 1 of handbook.pdf](docs/answer.png)

When the documents do not contain the answer, it says so:

![The service replying that it could not find the answer](docs/no-answer.png)

The screenshots show offline mode, which needs no API key.

## How it works

```mermaid
flowchart LR
  subgraph Ingest
    A[PDF] --> B[Extract text per page] --> C[Overlapping chunks] --> D[Embeddings]
  end
  D --> E[(Vector store)]
  subgraph Ask
    Q[Question] --> F[Embed] --> G[Top-k cosine search] --> H[LLM with numbered sources] --> I[Answer and citations]
  end
  E --> G
```

## Run it

Python 3.12 or later:

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt
cp .env.example .env             # optional: add OPENAI_API_KEY
uvicorn app.main:create_app --factory --reload
```

Open the address that Uvicorn prints. Swagger is at `/docs`.

With Docker:

```bash
docker build -t ai-document-qa .
docker run -p 8000:8000 -e OPENAI_API_KEY=your-key -v qa-data:/srv/data ai-document-qa
```

**Without an API key** the service runs in offline mode: retrieval uses hashed word vectors, and answers are sentences quoted from the PDF. It is meant for development and tests, and it matches words rather than meaning.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/documents` | Upload a PDF (multipart field `file`) |
| GET | `/documents` | List documents |
| DELETE | `/documents/{id}` | Delete a document and its chunks |
| POST | `/ask` | Ask a question: `{"question": "...", "document_ids": ["..."]}` |
| GET | `/health` | Health check |

## Design decisions

- **Chunks never cross a page**, so a citation always points to one exact page.
- **Weak matches skip the LLM.** If no chunk passes the similarity threshold, the service says it found nothing instead of letting the model guess.
- **Citations are checked.** Source numbers that the model invents are dropped.
- **PDF text is untrusted.** The prompt tells the model to ignore instructions inside documents, and the page never renders document text as HTML.
- **Exact vector search.** Brute force over NumPy is simple and fast for tens of thousands of chunks. pgvector or FAISS would be the next step.

## Tests

```bash
pytest
ruff check .
```

Tests use the offline providers, so they need no key or network.

## CI/CD

Every push to `main` runs lint and tests, builds and smoke-tests the Docker image, publishes it to GitHub Container Registry, and Render deploys the commit once those checks pass (`autoDeployTrigger: checksPass` in `render.yaml`).

To host your own copy, create a Render Blueprint from this repo. Set `OPENAI_API_KEY` on the service to use an LLM.

## Limitations

- No user accounts: everyone who can reach the service shares the same documents.
- Scanned PDFs need OCR before upload.
- Render's free plan has no persistent disk, so documents are lost when the service restarts.
