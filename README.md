# Agentic AI PDF Assistant

A small English-language RAG chatbot for Agentic AI PDFs. It uses FastAPI, Groq for answer generation, 300-token chunks with 50-token overlap, and hybrid retrieval (semantic similarity + BM25 keyword search). Answers include PDF page citations. The assistant abstains when retrieval or the model cannot find adequate support in the PDFs.

The source PDFs are not included in this repository. Add your own PDF files to the project root before building the index.

## Setup on Windows

Open PowerShell in this folder:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

Edit `.env` and replace `GROQ_API_KEY` with your key from the [Groq console](https://console.groq.com/keys). Keep the key private; `.env` is ignored by Git.

The embedding model is downloaded from Hugging Face on first use unless it is already cached. Set `LOCAL_EMBEDDINGS_ONLY=true` to prevent downloads and require a local model cache.

## Build the index and start the API

Run these commands after dependencies and `.env` are ready:

```powershell
python -m app.ingest
python -m uvicorn app.main:app --reload
```

Open [http://localhost:8000](http://localhost:8000) for the chat page or [http://localhost:8000/docs](http://localhost:8000/docs) for the interactive API documentation.

## API

`POST /chat`

```json
{
  "question": "What is an agentic AI system?"
}
```

The response contains `answer`, `abstained`, and `citations`. Each citation includes its source PDF, page number, and supporting excerpt. `GET /health` reports whether the index and Groq configuration are available.

## Retrieval and abstention

The index uses continuous 300-token chunks with 50-token overlap inside each PDF. Each chunk records the page or page range it covers, and citations retain that page information. Semantic and keyword rankings are combined with reciprocal-rank fusion.

The system uses a retrieval threshold before calling Groq, then instructs Groq to answer only from supplied passages and return citations. It retries temporary service errors once. Invalid, unsupported, or uncited model output becomes the abstention response: “I can’t find a sufficiently supported answer in the provided PDFs.” Retrieval thresholds in `.env` can be adjusted after trying known-answer and out-of-scope questions.

## Notes

- The index is local and can be rebuilt with `python -m app.ingest` after adding or changing PDFs.
- Groq receives the question and selected text excerpts to generate an answer; the API key is read from `.env` and is never returned by the service.
- This first version extracts text PDFs. Scanned pages that contain images without a text layer would need OCR.
