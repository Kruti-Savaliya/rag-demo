# What is Retrieval-Augmented Generation (RAG)?

Retrieval-Augmented Generation (RAG) is an AI technique that combines a retrieval system with a language model. Instead of relying solely on the model's training data, RAG first searches a knowledge base for relevant context, then passes that context to the model to generate a grounded answer.

## Why RAG?

Large language models have a knowledge cutoff date and can hallucinate facts. RAG solves both problems by grounding responses in real, up-to-date documents you provide.

## How it works

1. **Ingestion** — Documents are split into chunks, embedded into vectors, and stored in a vector database.
2. **Retrieval** — At query time, the question is embedded and the most similar chunks are fetched.
3. **Generation** — The retrieved chunks are injected into the prompt as context, and the LLM generates a final answer.

## Key components

- **Embeddings model** — Converts text into a numerical vector that captures semantic meaning.
- **Vector store** — A database optimised for similarity search (e.g. ChromaDB, FAISS, Pinecone).
- **Chunking strategy** — How documents are split: by sentence, paragraph, fixed token window, etc.
- **LLM** — Reads the retrieved context and formulates a response.
