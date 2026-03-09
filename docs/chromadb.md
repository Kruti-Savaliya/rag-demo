# ChromaDB

ChromaDB is an open-source, local-first vector database designed for AI applications. It stores embeddings alongside metadata and supports fast similarity search out of the box.

## Key features

- Runs fully in-process — no server to start, no Docker required.
- Persists data to disk automatically.
- Supports filtering by metadata at query time.
- Works with any embedding model.

## Basic usage

```python
import chromadb

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("docs")

collection.add(
    documents=["Hello world", "RAG is powerful"],
    ids=["doc1", "doc2"],
)

results = collection.query(query_texts=["What is RAG?"], n_results=2)
```

## When to use ChromaDB

ChromaDB is ideal for local development, demos, and small-to-medium datasets. For production at scale, consider managed solutions like Pinecone or Weaviate.
