# Chunking Strategies for RAG

Chunking is the process of splitting documents into smaller pieces before embedding. The right strategy significantly affects retrieval quality.

## Fixed-size chunking

Split text every N characters or tokens, with optional overlap. Simple and fast, but can cut sentences mid-way.

- Chunk size: 200–500 tokens is a common sweet spot.
- Overlap: 10–20% overlap helps preserve context across chunk boundaries.

## Sentence-based chunking

Split on sentence boundaries. Produces more natural chunks but variable sizes.

## Paragraph-based chunking

Split on blank lines or heading boundaries. Works well for structured documents like markdown.

## Semantic chunking

Use an embedding model to detect topic shifts and split at semantic boundaries. Highest quality, but slower to compute.

## Choosing a strategy

| Document type       | Recommended strategy     |
|---------------------|--------------------------|
| Articles / markdown | Paragraph-based          |
| Code                | Function / class level   |
| PDFs / reports      | Fixed-size with overlap  |
| Conversations       | Turn-based               |

## Chunk metadata

Always store metadata alongside each chunk: source filename, page number, chunk index. This lets you cite sources in answers and filter at retrieval time.
