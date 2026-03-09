"""
RAG Chat (CLI)
--------------
Retrieves relevant chunks from ChromaDB, then asks Claude to answer
the question using only the retrieved context.

Usage:
    python retriever/chat.py
    python retriever/chat.py --collection rag_demo --top-k 4
"""

import argparse
import os
import sys

import anthropic
import chromadb
from chromadb.utils.embedding_functions import SentenceTransformerEmbeddingFunction

# ── Config ─────────────────────────────────────────────────────────────────────

DEFAULT_COLLECTION = "rag_demo"
DEFAULT_DB_PATH    = "./chroma_db"
DEFAULT_TOP_K      = 4
MODEL              = "claude-sonnet-4-20250514"
MAX_TOKENS         = 1024

SYSTEM_PROMPT = """You are a helpful assistant that answers questions strictly based on the provided context.

Rules:
- Only use information present in the CONTEXT sections below.
- If the answer is not in the context, say "I don't have enough information in the provided documents to answer that."
- Always cite which source file(s) you used at the end of your answer, like: [Source: filename.md]
- Be concise and direct."""

# ── Retriever ──────────────────────────────────────────────────────────────────

class RAGRetriever:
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
            print("        Run the ingester first:  python ingester/ingest.py")
            sys.exit(1)

        self.top_k = top_k
        print(f"[RAG] Connected to collection '{collection_name}' "
              f"({self.collection.count()} chunk(s) indexed).\n")

    def retrieve(self, query: str) -> list[dict]:
        """Return top-k most relevant chunks for the query."""
        results = self.collection.query(
            query_texts=[query],
            n_results=min(self.top_k, self.collection.count()),
            include=["documents", "metadatas", "distances"],
        )
        chunks = []
        for doc, meta, dist in zip(
            results["documents"][0],
            results["metadatas"][0],
            results["distances"][0],
        ):
            chunks.append({
                "text":     doc,
                "source":   meta.get("source", "unknown"),
                "chunk":    meta.get("chunk_index", 0),
                "score":    round(1 - dist, 3),   # cosine similarity
            })
        return chunks

    def build_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks into a context block for the prompt."""
        parts = []
        for i, c in enumerate(chunks, 1):
            parts.append(
                f"--- CONTEXT {i} (source: {c['source']}, similarity: {c['score']}) ---\n{c['text']}"
            )
        return "\n\n".join(parts)


# ── Chat loop ──────────────────────────────────────────────────────────────────

def chat(retriever: RAGRetriever):
    client   = anthropic.Anthropic()
    history  = []   # multi-turn conversation history

    print("=" * 60)
    print("  RAG Chat  —  ask anything about your documents")
    print("  Type  'quit' or 'exit' to stop")
    print("  Type  'clear' to reset conversation history")
    print("=" * 60, "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n[Bye!]")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("[Bye!]")
            break

        if user_input.lower() == "clear":
            history.clear()
            print("[History cleared]\n")
            continue

        # Retrieve relevant chunks
        chunks = retriever.retrieve(user_input)

        # Show which sources were pulled (helpful for demos)
        sources = list({c["source"] for c in chunks})
        print(f"[Retrieved {len(chunks)} chunk(s) from: {', '.join(sources)}]")

        context = retriever.build_context(chunks)

        # Inject context into the user message
        augmented_message = f"{context}\n\nQuestion: {user_input}"

        messages = history + [{"role": "user", "content": augmented_message}]

        response = client.messages.create(
            model=MODEL,
            max_tokens=MAX_TOKENS,
            system=SYSTEM_PROMPT,
            messages=messages,
        )

        answer = response.content[0].text
        print(f"\nClaude: {answer}\n")

        # Store plain user question (not augmented) for readable history
        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant", "content": answer})


# ── CLI ────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    if not os.environ.get("ANTHROPIC_API_KEY"):
        print("[Error] ANTHROPIC_API_KEY environment variable not set.")
        print("        Run: export ANTHROPIC_API_KEY=sk-ant-...")
        sys.exit(1)

    parser = argparse.ArgumentParser(description="Chat with your documents using RAG.")
    parser.add_argument("--collection", default=DEFAULT_COLLECTION, help="ChromaDB collection name")
    parser.add_argument("--db",         default=DEFAULT_DB_PATH,    help="ChromaDB storage path")
    parser.add_argument("--top-k",      default=DEFAULT_TOP_K, type=int, help="Chunks to retrieve per query")
    args = parser.parse_args()

    retriever = RAGRetriever(args.collection, args.db, args.top_k)
    chat(retriever)
