"""
TruLens RAG Triad Evaluator  (TruLens 2.x / OTEL API)
------------------------------------------------------
Evaluates the RAG pipeline on three hallucination-detection metrics:

  1. Context Relevance  — are retrieved chunks relevant to the query?
  2. Groundedness       — is the answer supported by the context?
  3. Answer Relevance   — does the answer address the question?

Usage:
    python evals/trulens_eval.py
    python evals/trulens_eval.py --no-dashboard
"""

import argparse
import os
import sys

import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

from trulens.core import TruSession, Feedback
from trulens.core.feedback.selector import Selector
from trulens.apps.app import TruApp
from trulens.core.otel.instrument import instrument
from trulens.otel.semconv.trace import SpanAttributes
from trulens.providers.openai import OpenAI as TruOpenAI

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_COLLECTION = "rag_demo"
DEFAULT_DB_PATH    = "./chroma_db"
DEFAULT_TOP_K      = 4
MODEL              = "claude-sonnet-4-20250514"
MAX_TOKENS         = 1024

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context. If the answer is not in the context, say so."""

EVAL_QUESTIONS = [
    "What is Retrieval-Augmented Generation?",
    "Why does RAG reduce hallucinations?",
    "What are the three steps of the RAG pipeline?",
    "What is ChromaDB and when should I use it?",
    "What chunking strategy works best for markdown files?",
    "What is the recommended chunk size in tokens?",
    "What metadata should be stored with each chunk?",
]

# ── Instrumented RAG class ─────────────────────────────────────────────────────

class RAG:
    def __init__(self, collection_name: str, db_path: str, top_k: int):
        embed_fn = SentenceTransformerEmbeddingFunction(model_name="all-MiniLM-L6-v2")
        client = chromadb.PersistentClient(path=db_path)

        try:
            self.collection = client.get_collection(
                name=collection_name,
                embedding_function=embed_fn,
            )
        except Exception:
            print(f"[Error] Collection '{collection_name}' not found in '{db_path}'.")
            print("        Run the ingester first:  python3 ingester/ingest.py")
            sys.exit(1)

        self.top_k     = top_k
        self.anthropic = anthropic.Anthropic()
        print(f"[Eval] Collection ready — {self.collection.count()} chunk(s) indexed.\n")

    @instrument(
        span_type=SpanAttributes.SpanType.RETRIEVAL,
        attributes={
            SpanAttributes.RETRIEVAL.QUERY_TEXT:         "query",
            SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS: "return",
        },
    )
    def retrieve(self, query: str) -> list[str]:
        """Retrieve top-k relevant chunks for a query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=min(self.top_k, self.collection.count()),
            include=["documents"],
        )
        return results["documents"][0] if results["documents"] else []

    @instrument(span_type=SpanAttributes.SpanType.GENERATION)
    def generate(self, query: str, context_chunks: list[str]) -> str:
        """Generate a grounded answer from retrieved context."""
        context = "\n\n".join(
            f"--- CONTEXT {i+1} ---\n{chunk}"
            for i, chunk in enumerate(context_chunks)
        )
        response = self.anthropic.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": f"{context}\n\nQuestion: {query}"}],
        )
        return response.content[0].text

    @instrument(
        span_type=SpanAttributes.SpanType.RECORD_ROOT,
        attributes={
            SpanAttributes.RECORD_ROOT.INPUT:  "query",
            SpanAttributes.RECORD_ROOT.OUTPUT: "return",
        },
    )
    def query(self, query: str) -> str:
        """Full RAG pipeline: retrieve -> generate."""
        chunks = self.retrieve(query)
        return self.generate(query, chunks)


# ── Feedback functions (RAG Triad) ─────────────────────────────────────────────

def build_feedbacks():
    provider = TruOpenAI(model_engine="gpt-4o-mini")

    # 1. Answer Relevance: input -> output
    f_answer_relevance = (
        Feedback(provider.relevance_with_cot_reasons, name="Answer Relevance")
        .on({
            "prompt": Selector(
                span_type=SpanAttributes.SpanType.RECORD_ROOT,
                span_attribute=SpanAttributes.RECORD_ROOT.INPUT,
            ),
        })
        .on({
            "response": Selector(
                span_type=SpanAttributes.SpanType.RECORD_ROOT,
                span_attribute=SpanAttributes.RECORD_ROOT.OUTPUT,
            ),
        })
    )

    # 2. Context Relevance: query -> each retrieved chunk
    f_context_relevance = (
        Feedback(provider.context_relevance_with_cot_reasons, name="Context Relevance")
        .on({
            "question": Selector(
                span_type=SpanAttributes.SpanType.RECORD_ROOT,
                span_attribute=SpanAttributes.RECORD_ROOT.INPUT,
            ),
        })
        .on({
            "context": Selector(
                span_type=SpanAttributes.SpanType.RETRIEVAL,
                span_attribute=SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS,
                collect_list=False,
            ),
        })
    )

    # 3. Groundedness: retrieved context -> output answer
    f_groundedness = (
        Feedback(provider.groundedness_measure_with_cot_reasons, name="Groundedness")
        .on({
            "source": Selector(
                span_type=SpanAttributes.SpanType.RETRIEVAL,
                span_attribute=SpanAttributes.RETRIEVAL.RETRIEVED_CONTEXTS,
                collect_list=True,
            ),
        })
        .on({
            "statement": Selector(
                span_type=SpanAttributes.SpanType.RECORD_ROOT,
                span_attribute=SpanAttributes.RECORD_ROOT.OUTPUT,
            ),
        })
    )

    return [f_answer_relevance, f_context_relevance, f_groundedness]


# ── Main ───────────────────────────────────────────────────────────────────────

def main(collection: str, db_path: str, top_k: int, open_dashboard: bool):
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[Error] ANTHROPIC_API_KEY not set.  export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)
    if not os.environ.get("OPENAI_API_KEY"):
        print("[Error] OPENAI_API_KEY not set (needed for TruLens judge LLM).")
        print("        export OPENAI_API_KEY=sk-...")
        sys.exit(1)

    session = TruSession()
    session.reset_database()

    rag       = RAG(collection, db_path, top_k)
    feedbacks = build_feedbacks()

    tru_app = TruApp(
        rag,
        app_name="RAG Demo",
        app_version="v1",
        feedbacks=feedbacks,
    )

    print(f"[Eval] Running {len(EVAL_QUESTIONS)} question(s) through the pipeline...\n")

    with tru_app as recording:
        for i, question in enumerate(EVAL_QUESTIONS, 1):
            print(f"  [{i}/{len(EVAL_QUESTIONS)}] {question}")
            rag.query(question)

    print("\n[Eval] All questions processed. Computing scores...")

    leaderboard = session.get_leaderboard()
    print("\n── RAG Triad Scores ──────────────────────────────────────────")
    print(leaderboard.to_string(index=False))
    print("─────────────────────────────────────────────────────────────")
    print("Scores: 0.0 -> 1.0  (higher is better)\n")

    if open_dashboard:
        try:
            from trulens.dashboard import run_dashboard
            print("[Eval] Opening TruLens dashboard at http://localhost:8501 ...")
            run_dashboard(session)
        except (ImportError, Exception) as e:
            print(f"[Warning] Dashboard unavailable: {e}")
            print("[Tip] TruLens dashboard requires Python <= 3.13.")
            print("      Switch with: brew install python@3.12")
            print("      Or rerun with: python3 evals/trulens_eval.py --no-dashboard")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate RAG with TruLens RAG Triad.")
    parser.add_argument("--collection",   default=DEFAULT_COLLECTION)
    parser.add_argument("--db",           default=DEFAULT_DB_PATH)
    parser.add_argument("--top-k",        default=DEFAULT_TOP_K, type=int)
    parser.add_argument("--no-dashboard", action="store_true")
    args = parser.parse_args()

    main(args.collection, args.db, args.top_k, open_dashboard=not args.no_dashboard)
