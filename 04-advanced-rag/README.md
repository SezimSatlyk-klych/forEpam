# ♞ ChessMentor — a RAG chess coach

**Demo video:** [Google Drive](https://drive.google.com/file/d/1cbENwHG0ECcT8HUtfE3l1UjM4Bvrx8Dq/view?usp=drive_link) (see [docs/video_script.md](docs/video_script.md))

> **Module 4, Advanced RAG.** This folder continues the [Module 3 system](../03-rag/).
> **The report is in [REPORT.md](REPORT.md)**: metrics, evaluation set, four iterations and conclusions.
> Evidence Recall@5 on held-out questions grew from 0.632 to 0.965 (**+53%**),
> and the accuracy of the final answers from 0.583 to 0.861 (+48%).

| What | Where |
|---|---|
| Report (kick-off, iterations, results) | `REPORT.md`, tables are updated by the script |
| Automated measurements | `python eval/run_eval.py` (`--answers 1` adds end-to-end answers, `--check` measures only the current system) |
| Labelled questions | `eval/questions.json`, source `eval/build_dataset.py` |
| Improvements | `chessrag/retrieval.py`: hybrid BM25 + vectors, ECO and move-order lookup, follow-up handling, cross-encoder reranking |
| Raw results | `eval/results/` |

Quick start without any API key (local models through Ollama):

```bash
python3 -m venv .venv && source .venv/bin/activate && pip install -r requirements.txt
docker compose up -d && ollama pull nomic-embed-text && ollama pull llama3.2
cp .env.local-models .env
python -m chessrag.ingest --reset
python -m chessrag.cli search "What are the plans for both sides in E97?" --baseline   # before
python -m chessrag.cli search "What are the plans for both sides in E97?"              # after
python -m chessrag.cli search "Does it have any drawbacks?" --after "What is the Dutch Defence?"
streamlit run app.py
```

The sections below describe the base system from Module 3. `RETRIEVAL_MODE=baseline` in `.env` switches the improvements off.

---

## 1. Main idea

| Problem | Solution |
|---|---|
| A general LLM gives generic chess advice. It doesn't know what *this* club teaches, when training happens, or which openings the coach recommends for a rating group. It sometimes invents move orders. | Keep a curated, annotated chess knowledge base in a vector DB. For each question, find the most relevant chunks by meaning, not keywords, and give them to the LLM in the same prompt. Tell the LLM to answer from them and cite them as `[1]`, `[2]`. |

Example questions:
- *"What opening should a beginner in our club play as White?"* — needs the private club document.
- *"How do I win the Lucena position?"* — needs a precise technique, which the KB contains step by step.
- *"A knight attacks two of my pieces at once, what is it called?"* — semantic search finds "Fork" without the keyword.

## 2. Concepts

- **Embedding**: a vector (1536 floats for `text-embedding-3-small`) that represents the meaning of a text. Texts with similar meaning have a high cosine similarity.
- **Chunk**: a piece of a document of up to ~600 characters. Each chunk starts with its document's header (title, category, level, ECO code, moves, tags), so it can be retrieved and understood on its own.
- **Vector search**: the question is embedded with the same model. pgvector returns the `top-k` chunks with the smallest cosine distance (`<=>`), using an HNSW index. Optional metadata filters (category, level) and a minimum-similarity threshold are applied.
- **Augmented prompt**: system rules + the last 6 chat turns + `CONTEXT` (numbered chunks with similarity) + `QUESTION`, all in one context window.
- **Grounding rules**: answer from the context, cite sources, and say *"The knowledge base does not cover this."* when retrieval finds nothing. Never invent club rules.

## 3. Architecture and design

```mermaid
flowchart LR
    subgraph Offline ingestion
        A[data/*.json<br/>52 annotated docs] --> B[load + validate<br/>documents.py]
        B --> C[chunk + header<br/>77 chunks]
        C --> D[EmbeddingClient<br/>text-embedding-3-small]
        D --> E[(PostgreSQL 17 + pgvector<br/>documents, chunks vector 1536<br/>HNSW cosine index)]
    end
    subgraph Online question answering
        U[User: Streamlit or CLI] --> Q[EmbeddingClient<br/>embed question]
        Q --> S[VectorStore.search<br/>top-k, filters, min score]
        E --- S
        S --> P[build_messages<br/>system + history + CONTEXT + QUESTION]
        P --> L[LLMClient<br/>DIAL gpt-4o, streaming]
        L --> U
    end
```

| Component | File | Notes |
|---|---|---|
| Dataset | `data/*.json` | 5 categories, schema in §4 |
| Settings and provider switch | `chessrag/config.py` | `.env`; DIAL (Azure-compatible) or OpenAI or any OpenAI-compatible server |
| Embeddings client | `chessrag/embeddings.py` | batching, dimension check, optional `dimensions` parameter |
| Vector DB layer | `chessrag/store.py` | schema, HNSW index, upserts, filtered cosine search, stats |
| Ingestion script | `chessrag/ingest.py` | idempotent: re-embeds only documents whose chunk hashes changed and deletes removed documents |
| LLM client | `chessrag/llm.py` | chat and streaming |
| RAG pipeline | `chessrag/rag.py` | retrieve → build prompt → generate; RAG on/off switch for comparison |
| Web UI | `app.py` | Streamlit chat, filters, top-k and threshold sliders, sources with scores, DB stats |
| CLI UI | `chessrag/cli.py` | `ask`, `search`, `chat`, `stats` |
| Tests | `tests/` | dataset validation, chunking, prompt building, pipeline with fakes, real pgvector integration test |

### Database schema

```sql
documents(id text PK, title, category, level, tags text[], eco, moves, side, source, content, updated_at)
chunks(id bigserial PK, doc_id → documents ON DELETE CASCADE, chunk_index, content, content_hash,
       embedding vector(1536), UNIQUE(doc_id, chunk_index))
INDEX chunks_embedding_hnsw ON chunks USING hnsw (embedding vector_cosine_ops)
```

## 4. Dataset concept

52 hand-written English documents (77 chunks) in `data/`. The chess content follows standard opening, tactics and endgame theory
and was prepared with LLM help, then checked manually. The club documents are fictional on purpose, to show private knowledge
that no LLM has seen.

| File | Category | Docs | Content |
|---|---|---|---|
| `openings.json` | `opening` | 20 | Italian, Ruy Lopez, Scotch, King's Gambit, Petrov, Sicilian, French, Caro-Kann, Scandinavian, Pirc, Queen's Gambit, Slav, London, King's Indian, Nimzo-Indian, Grünfeld, Catalan, English, Réti, Dutch |
| `tactics.json` | `tactic` | 12 | fork, pin, skewer, discovered attack, deflection/decoy, overloading, removing the defender, back-rank mate, smothered mate, Greek gift, zwischenzug, CCT method |
| `endgames.json` | `endgame` | 10 | opposition, rule of the square, Lucena, Philidor, Tarrasch rule, outside passed pawn, wrong bishop, triangulation, basic mates, king activity |
| `strategy.json` | `strategy` | 6 | opening principles, IQP, outposts, open files, bishop pair, prophylaxis |
| `club.json` | `repertoire` | 4 | **fictional private data**: beginner and intermediate repertoires, weekly training plan, tournament rules |

Each record is annotated:

```json
{
  "id": "opening-italian-game",            // unique, stable id (used for incremental re-ingestion)
  "title": "Italian Game",
  "category": "opening",                   // opening | tactic | endgame | strategy | repertoire
  "level": "beginner",                     // beginner | intermediate | advanced
  "eco": "C50-C54",                        // openings only: Encyclopaedia of Chess Openings code
  "moves": "1.e4 e5 2.Nf3 Nc6 3.Bc4",      // openings only
  "side": "white",                         // openings only: who chooses the opening
  "tags": ["open game", "1.e4", "Evans Gambit"],
  "source": "Compiled from standard opening theory ...",
  "content": ["paragraph 1", "paragraph 2", "paragraph 3"]
}
```

`load_documents` validates the required fields, allowed categories and levels, and unique ids, so a broken record fails ingestion early.

## 5. Technical details

- **Language:** Python 3.10+ (tested on 3.14)
- **Vector DB:** PostgreSQL 17 + pgvector, Docker image `pgvector/pgvector:pg17`, port `5434`
- **Embeddings:** `text-embedding-3-small-1` on EPAM DIAL (1536 dimensions). Configurable through `EMBEDDING_MODEL` and `EMBEDDING_DIM`. With `EMBEDDING_SEND_DIMENSIONS=true` the vectors can be shortened, for example to 512.
- **LLM:** `gpt-4o` on EPAM DIAL through the `openai` SDK `AzureOpenAI` client (`LLM_PROVIDER=openai` switches to OpenAI or a local OpenAI-compatible server such as Ollama), temperature 0.2, streamed answers
- **UI:** Streamlit web app and a CLI

### Run it

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # put your DIAL_API_KEY into .env

docker compose up -d            # PostgreSQL + pgvector on localhost:5434
python -m chessrag.ingest       # embed 77 chunks and upload them (add --reset to rebuild)

streamlit run app.py            # web UI at http://localhost:8501
# or the CLI:
python -m chessrag.cli stats
python -m chessrag.cli search "knight attacks two pieces at once"
python -m chessrag.cli ask "How do I win the Lucena position?"
python -m chessrag.cli ask "What opening should a beginner in our club play as White?" --no-rag   # compare
python -m chessrag.cli chat
```

### Tests

```bash
pytest                                                                         # unit tests, no DB or API key needed
docker exec chessrag-db psql -U rag -d chessrag -c "CREATE DATABASE chessrag_test"
CHESSRAG_TEST_DB=postgresql://rag:rag@localhost:5434/chessrag_test pytest      # plus the real pgvector test
```

## 6. Requirements

Functional:
1. Answer free-text chess questions in a chat, with conversation history.
2. Retrieve relevant chunks by semantic similarity, not keywords. Allow filtering by category and level.
3. Show the retrieved sources with similarity scores next to each answer. The answer cites them as `[n]`.
4. Say clearly when the knowledge base does not cover a question.
5. Allow comparing with a plain LLM answer (RAG on/off).
6. Re-ingestion is incremental and idempotent.

Non-functional:
- No secrets in git. The key is read from `.env`, and `.env` is in `.gitignore`.
- Swappable providers (DIAL, OpenAI or a local server) without code changes.
- Answer latency of about 2–5 s (one embedding call, one indexed SQL query, one streamed completion).

## 7. Limitations

- The knowledge base is small (52 documents) and written in English. Questions outside it fall back to clearly labelled general knowledge.
- The system has no chess engine and does not check moves: it cannot analyse a specific position or a PGN, and answers are only as correct as the dataset.
- Follow-ups are completed with the previous question only, by a simple English rule (Module 4, see `REPORT.md` §8).
- The club documents are fictional and only show how private knowledge is used.
- Needs network access to DIAL or OpenAI. Answers depend on the chosen model.
