# RAG Demo — Retrieval-Augmented Generation

A clean, portfolio-ready RAG pipeline using ChromaDB, Sentence Transformers,
and the Anthropic Claude API. Ask questions about your own `.md` or `.txt` documents.

## Project structure

```
rag-demo/
├── docs/                   # Drop your .md / .txt files here
│   ├── rag_overview.md
│   ├── chromadb.md
│   └── chunking.md
├── ingester/
│   └── ingest.py           # Chunk → embed → store in ChromaDB
├── retriever/
│   └── chat.py             # Retrieve → augment prompt → Claude answers
├── evals/
│   └── trulens_eval.py     # RAG Triad evaluation via TruLens
├── chroma_db/              # Auto-created on first ingest (gitignored)
├── requirements.txt
└── README.md
```

## How it works

```
Your documents (.md / .txt)
         │
         ▼
  [ Ingester ]
  Split into chunks
  Embed with all-MiniLM-L6-v2       ← runs locally, ~80 MB download
  Store in ChromaDB (on disk)
         │
         ▼
  [ User asks a question ]
         │
  Embed the question
  Similarity search → top-K chunks
         │
  Inject chunks as context
         ▼
  [ Claude ] → grounded answer + source citations
```

## Setup

```bash
# Create and activate virtual environment
python3 -m venv .venv
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt

# Set your Anthropic API key
export ANTHROPIC_API_KEY=sk-ant-...
```

## Usage

### Step 1 — Ingest your documents

```bash
python3 ingester/ingest.py
```

Output:
```
[Ingester] Found 3 file(s) in 'docs/'.
  ✓ rag_overview.md  →  5 chunk(s)
  ✓ chromadb.md      →  4 chunk(s)
  ✓ chunking.md      →  6 chunk(s)

[Ingester] Done. 15 chunk(s) stored in './chroma_db'.
```

Re-running ingest is safe — it upserts, so no duplicates.

### Step 2 — Chat with your documents

```bash
python3 retriever/chat.py
```

```
============================================================
  RAG Chat  —  ask anything about your documents
  Type 'quit' or 'exit' to stop
  Type 'clear' to reset conversation history
============================================================

You: What is RAG and why is it useful?
[Retrieved 4 chunk(s) from: rag_overview.md]

Claude: RAG (Retrieval-Augmented Generation) combines a retrieval system
with a language model...
[Source: rag_overview.md]
```

### Options

```bash
# Use a custom docs folder
python3 ingester/ingest.py --docs /path/to/my/docs

# Retrieve more chunks per query (default: 4)
python3 retriever/chat.py --top-k 6
```

## Adding your own documents

Just drop `.md` or `.txt` files into the `docs/` folder and re-run the ingester.
ChromaDB will upsert new chunks without duplicating existing ones.

## Evaluation — TruLens RAG Triad

The `evals/` folder scores the pipeline on the three hallucination-detection metrics:

| Metric | What it measures |
|---|---|
| **Context Relevance** | Are retrieved chunks relevant to the query? |
| **Groundedness** | Is the answer supported by the context? |
| **Answer Relevance** | Does the answer address the question? |

TruLens uses a judge LLM (GPT-4o-mini) with chain-of-thought reasoning to score each metric.

```bash
# Claude answers, GPT-4o-mini judges
export ANTHROPIC_API_KEY=sk-ant-...
export OPENAI_API_KEY=sk-...

python3 evals/trulens_eval.py
```

Output:
```
── RAG Triad Scores ──────────────────────────────────────────
 app_name  Context Relevance  Groundedness  Answer Relevance
 RAG Demo               0.87          0.91              0.89
─────────────────────────────────────────────────────────────
```

The TruLens dashboard then opens at **http://localhost:8501** — explore per-question scores, full traces, and the judge's reasoning for each metric. To skip it:

```bash
python3 evals/trulens_eval.py --no-dashboard
```

## Requirements

- Python 3.11+
- `anthropic >= 0.39.0`
- `chromadb >= 0.5.0`
- `sentence-transformers >= 3.0.0`
- `trulens >= 1.0.0` + `trulens-providers-openai >= 1.0.0` (eval only)
- `openai >= 1.0.0` (eval only — used as judge LLM)

> The embedding model (`all-MiniLM-L6-v2`) is downloaded automatically
> on first run (~80 MB, via Hugging Face).

## References

- [ChromaDB docs](https://docs.trychroma.com)
- [Sentence Transformers](https://www.sbert.net)
- [Anthropic API docs](https://docs.anthropic.com)
- [TruLens RAG Triad](https://www.trulens.org/getting_started/core_concepts/rag_triad/)
