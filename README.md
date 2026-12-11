# Mini RAG Pipeline — Python

A from-scratch **Retrieval-Augmented Generation** system that lets you ask
questions over your own documents and get answers with inline source citations.

Every stage of the RAG pipeline is implemented in plain Python — no black-box
frameworks — so you can read, understand, and modify each piece.

```
Document ──► Chunking ──► Embedding ──► [stored in vector index]
                                                │
Question ──► Embed ──► Cosine Retrieval (top-K) ─┤
                                                │
                     Retrieved chunks ──► LLM Generation ──► Answer + [citations]
```


## The four stages

| Stage | File | What it does |
|-------|------|--------------|
| **Chunking** | `app/rag/chunking.py` | Sentence-aware splitting: 600-char target, 120-char overlap. Each chunk records its char offsets for precise citations. |
| **Embedding** | `app/rag/embeddings.py` | TF-IDF via the hashing trick → 256-dim numpy vectors. Maintains corpus-wide IDF (BM25-style smoothing), L2-normalized. No neural model required. |
| **Retrieval** | `app/rag/store.py` | In-memory vector store with cosine similarity. Returns top-K chunks with scores. Thread-safe. |
| **Generation** | `app/rag/generation.py` | Calls an OpenAI-compatible `/chat/completions` endpoint with a grounded prompt. The system prompt forces the LLM to cite every claim as `[n]`. Citations are extracted and validated post-hoc. |


## Quick start

### 1. Install Python dependencies

```bash
cd rag-py
pip install -r requirements.txt
```

Requires **Python 3.10+**. Dependencies: `fastapi`, `uvicorn`, `numpy`, `httpx`,
`jinja2`, `python-multipart`.

### 2. Configure the LLM

The generation stage needs an OpenAI-compatible chat completions endpoint.
Pick one:

**Option A — z-ai (default, what the demo uses):**
```bash
cp .env.example .env
# Edit .env and set:
#   ZAI_BASE_URL="https://api.z.ai/api/paas/v4"
#   ZAI_API_KEY="your-key"
#   ZAI_MODEL="glm-4-plus"
```

**Option B — OpenAI / any compatible provider:**
```bash
export ZAI_BASE_URL="https://api.openai.com/v1"
export ZAI_API_KEY="sk-..."
export ZAI_MODEL="gpt-4o-mini"
```

**Option C — local Ollama (free, no API key):**
```bash
# Install Ollama, pull a model, then:
export ZAI_BASE_URL="http://localhost:11434/v1"
export ZAI_API_KEY="ollama"
export ZAI_MODEL="llama3.2"
```

> **No LLM key?** The app still runs — chunking, embedding, and retrieval all
> work without one. You'll see the retrieved source passages with similarity
> scores; only the final answer generation is disabled.

### 3. Run it

```bash
python server.py
# or: ./run.sh
```

Open **http://localhost:3000** in your browser.


## Using the app

1. Click **"Load samples"** to index 4 ready-made documents about RAG concepts.
2. Click a **suggested question** or type your own in the question bar.
3. Adjust **top-K** (1–10) to control how many chunks are retrieved.
4. Read the answer — click any **`[n]`** citation chip to highlight its source.
5. Expand source cards to see the similarity score, char offsets, and the
   actual 256-dim embedding vector.

You can also **paste your own text** or **drop a `.txt` / `.md` file** to index
custom documents and ask questions over them.


## Project structure

```
rag-py/
├── server.py                 # Entry point: uvicorn launcher
├── run.sh                    # Convenience script (loads .env, starts server)
├── requirements.txt          # Python dependencies
├── .env.example              # Template — copy to .env and fill in
├── app/
│   ├── main.py               # FastAPI app + all API routes
│   ├── sample_docs.py        # 4 demo documents about RAG
│   └── rag/
│       ├── chunking.py       # Stage 1: sentence-aware chunking
│       ├── embeddings.py     # Stage 2: TF-IDF + hashing (numpy)
│       ├── store.py          # Stage 3: in-memory vector store + retrieval
│       └── generation.py     # Stage 4: LLM generation with citations
└── templates/
    └── index.html            # Single-page frontend (inline CSS + JS)
```


## API reference

| Method | Path | Description |
|--------|------|-------------|
| `GET`  | `/` | Frontend page |
| `GET`  | `/api/stats` | Corpus stats (doc count, chunks, vocab, dim) |
| `GET`  | `/api/documents` | List all documents |
| `POST` | `/api/upload/json` | Upload pasted text `{name, content}` |
| `POST` | `/api/upload` | Upload a file (multipart) |
| `POST` | `/api/sample` | Load the 4 sample documents |
| `GET`  | `/api/documents/{id}` | Document detail with all chunks |
| `DELETE` | `/api/documents/{id}` | Delete one document |
| `DELETE` | `/api/documents` | Clear all documents |
| `POST` | `/api/query` | Run the full pipeline: `{question, topK}` |
| `GET`  | `/api/health` | Health check |


## How the embedding works

The "mini" embedding model is a **TF-IDF vector projected through a hashing
trick**:

1. **Tokenize** the text (lowercase, words + individual CJK characters, drop
   stopwords).
2. **Hash** each token with FNV-1a → a fixed index in a 256-dim vector. A
   second hash determines a sign (+1 / −1) to reduce collision noise.
3. **Weight** by sublinear TF and smoothed IDF (computed across the whole
   corpus during indexing).
4. **L2-normalize** so cosine similarity is just a dot product.

This won't beat a transformer embedding on semantic nuance, but it's fast,
dependency-free, and demonstrates the retrieval stage clearly. Swapping in a
real embedding model (e.g. `sentence-transformers`) only requires changing
`embed()` in `app/rag/embeddings.py` — the rest of the pipeline stays the same.


## Customization ideas

- **Better embeddings:** Replace `EmbeddingModel.embed()` with a call to
  `sentence-transformers` or an API-based embedder. Keep the output
  L2-normalized.
- **Persistent storage:** Swap `RAGStore` for a pgvector / Qdrant / Chroma
  backend. The interface is small (`add_document`, `retrieve`, `stats`).
- **PDF support:** Add a `/api/upload` handler that runs `pypdf` or
  `pdfplumber` to extract text before chunking.
- **Streaming answers:** Switch the `/api/query` route to SSE and stream the
  LLM response token-by-token.
- **Multi-turn:** Track retrieved context per session and include prior turns
  in the generation prompt.
