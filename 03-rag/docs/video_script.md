# Demo video script (about 2.5 minutes)

Record the screen (macOS: Cmd+Shift+5) with your voice. Have the terminal, the editor and the browser ready.

| # | Time | Show | Say |
|---|---|---|---|
| 1 | 0:00–0:15 | `README.md` (top, architecture diagram) | "This is ChessMentor, a RAG chess coach. It answers from a chess knowledge base plus private club documents." |
| 2 | 0:15–0:35 | `data/openings.json` and `data/club.json` | "The dataset: 52 annotated documents in 5 categories, with id, category, level, ECO, moves, tags and source. The club documents are private data the LLM has never seen." |
| 3 | 0:35–0:50 | terminal: `docker compose ps`, then `chessrag/store.py` schema | "The vector DB is PostgreSQL with pgvector in Docker: a 1536-dimensional vector column with an HNSW cosine index." |
| 4 | 0:50–1:05 | `chessrag/embeddings.py`, then run `python -m chessrag.ingest --reset` | "The embeddings client calls text-embedding-3-small on DIAL. The ingest script chunks the documents, embeds them and uploads 77 vectors." |
| 5 | 1:05–1:15 | `python -m chessrag.cli search "knight attacks two pieces at once"` | "Vector search alone: no keyword match, but 'Fork' comes first by meaning." |
| 6 | 1:15–1:25 | `chessrag/llm.py` and `chessrag/rag.py` (`build_messages`) | "The LLM client talks to gpt-4o on DIAL. The pipeline puts the question and the found chunks in one context window." |
| 7 | 1:25–2:15 | `streamlit run app.py`: ask "What opening should a beginner in our club play as White?", open Sources; turn RAG off and ask again; turn RAG on and ask "How do I win the Lucena position?" | "With RAG it gives the coach's exact recommendation and cites the club document. Without RAG it gives a generic answer. Here are the sources with similarity scores." |
| 8 | 2:15–2:30 | `pytest` output, README limitations | "Tests cover the dataset, chunking, the prompt and a real pgvector search. Limitations are listed in the README. Thanks!" |

After uploading, for example to Google Drive with "Anyone with the link", put the link at the top of `README.md` and in the submission .txt file.
