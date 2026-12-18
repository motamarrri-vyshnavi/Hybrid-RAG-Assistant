# Gemini + FAISS Hybrid RAG (with Streamlit UI)

A complete, local-first Retrieval-Augmented Generation app that runs on the **Gemini API free tier**.

| Piece | Implementation |
|---|---|
| **Ingestion** | PDF / DOCX / TXT / MD → sentence split → **semantic chunking** (embedding-distance breakpoints) → Gemini embeddings → persisted |
| **Vector DB** | **FAISS** (`IndexIDMap2` + `IndexFlatIP`, cosine) saved to disk, with **SQLite** holding chunks, metadata and raw vectors (so FAISS auto-rebuilds if the file is lost) |
| **Retrieval** | **Hybrid**: dense (Gemini `gemini-embedding-001` + FAISS) + sparse (**BM25**), fused with **RRF** or weighted min-max |
| **Generation** | `gemini-2.5-flash` (streaming), grounded answers with `[n]` citations, optional follow-up question rewriting |
| **Frontend** | Streamlit: upload & ingest, manage documents, tune retrieval live, chat with expandable sources |

## Architecture

```
            INGESTION                                         QUERY
 file ─► loader ─► sentences ─► window embeddings        question ─► (rewrite follow-up)
                      │         (SEMANTIC_SIMILARITY)                  │
                      ▼                                     ┌──────────┴──────────┐
          distance breakpoints (percentile)          Gemini embed            BM25 (rank-bm25)
                      │                              RETRIEVAL_QUERY          over all chunks
                      ▼                                     │                      │
        size merge/split + overlap                    FAISS top-N             keyword top-N
                      │                                     └────── RRF / weighted fusion ──────┐
                      ▼                                                                         ▼
        Gemini embed (RETRIEVAL_DOCUMENT)                                    top-K chunks ─► Gemini ─► answer + sources
                      │
                      ▼
      SQLite (text+meta+vectors)  +  faiss.index   ← data/index/  (persistent)
```

## Project layout

```
rag_gemini_faiss/
├── app.py                 # Streamlit frontend
├── ingest.py              # CLI: ingest / list / delete
├── query.py               # CLI: ask questions
├── requirements.txt
├── .env.example           # copy to .env
├── rag/
│   ├── config.py          # settings (env + defaults)
│   ├── gemini_client.py   # embeddings + generation, rate-limit retries
│   ├── loaders.py         # PDF / DOCX / TXT / MD
│   ├── chunking.py        # semantic chunker
│   ├── store.py           # persistent FAISS + SQLite store
│   ├── retrieval.py       # hybrid retriever (dense + BM25 + fusion)
│   └── pipeline.py        # IngestionPipeline, RAGPipeline
├── data/sample/rag_overview.md
├── data/index/            # created on first run – persistent FAISS + SQLite
├── data/uploads/          # originals uploaded via the UI
└── tests/test_offline.py  # offline tests (no API key needed)
```

## Setup

**Requirements:** Python 3.10+ and a free Gemini API key.

1. **Get a free API key** → <https://aistudio.google.com/apikey>
2. **Create a virtual environment and install dependencies**
   ```bash
   cd rag_gemini_faiss
   python -m venv .venv
   source .venv/bin/activate          # Windows: .venv\Scripts\activate
   pip install -r requirements.txt
   ```
3. **Configure the key**
   ```bash
   cp .env.example .env               # Windows: copy .env.example .env
   # edit .env and set GEMINI_API_KEY=...
   ```
   (You can also paste the key into the Streamlit sidebar instead.)
4. **(Optional) verify the install offline**
   ```bash
   python tests/test_offline.py
   ```
5. **Run the app**
   ```bash
   streamlit run app.py
   ```
   Open <http://localhost:8501>, upload files (try `data/sample/rag_overview.md`), click **Ingest**, then ask questions.

## Using it

### Streamlit UI
- **Ingest**: upload one or more files → *Ingest*. Unchanged files (same SHA-256) are skipped; changed files with the same name are replaced.
- **Semantic chunking settings**: breakpoint percentile (higher → fewer/larger chunks), min/max chunk size, overlap.
- **Indexed documents**: see chunk counts, delete documents (removed from FAISS, SQLite and uploads).
- **Retrieval**: Top-K, **Dense ↔ BM25 weight** (1.0 = semantic only, 0.0 = keyword only), fusion method, follow-up rewriting.
- **Sources** under every answer show the chunk text, page, fused score and the dense/BM25 rank of each hit.

### CLI
```bash
python ingest.py data/sample                 # folder (recursive) or files
python ingest.py --list
python ingest.py --delete rag_overview.md
python ingest.py mydoc.pdf --force --percentile 85

python query.py "How does hybrid retrieval work?" --top-k 5 --alpha 0.5
python query.py "error E-4021" --alpha 0.2 --retrieve-only   # no generation call
```
> If you ingest from the CLI while Streamlit is running, click **↻ Reload index from disk** in the sidebar.

## Persistence

Everything lives in `data/index/`:

| File | Role |
|---|---|
| `chunks.db` | SQLite – documents, chunk text, metadata, raw embeddings (source of truth) |
| `faiss.index` | FAISS index, written atomically after every ingest/delete |

On startup the index is loaded from disk; if `faiss.index` is missing, corrupted, or out of sync with SQLite it is **rebuilt automatically** from the stored vectors (no API calls needed). To start fresh, delete `data/index/`.

## Configuration (`.env`)

| Variable | Default | Notes |
|---|---|---|
| `GEMINI_API_KEY` | – | required |
| `GEMINI_EMBED_MODEL` | `gemini-embedding-001` | |
| `GEMINI_GEN_MODEL` | `gemini-2.5-flash` | try `gemini-2.5-flash-lite` for higher free quota |
| `EMBED_DIM` | `768` | **Changing it requires deleting `data/index/` and re-ingesting.** The app raises a clear error on mismatch. |
| `EMBED_BATCH_SIZE` | `32` | texts per embedding request |
| `EMBED_MIN_INTERVAL` | `0.7` | seconds between embedding calls (throttle) |
| `DATA_DIR` | `./data` | location of index + uploads |

Chunking and retrieval defaults live in `rag/config.py`.

## How the key parts work

**Semantic chunking** (`rag/chunking.py`): each sentence is embedded together with its neighbours (sliding window, `buffer_size=1`) using the `SEMANTIC_SIMILARITY` task type. The cosine distance between consecutive windows is computed, and a boundary is placed wherever it exceeds the chosen percentile (default 90th). Groups are then post-processed: oversized ones are split, tiny ones merged, and `overlap_sentences` of the previous chunk are prepended for context. PDFs are chunked page-by-page (so citations have page numbers).

**Hybrid retrieval** (`rag/retrieval.py`): the query is embedded (`RETRIEVAL_QUERY`) for a FAISS top-N search, and tokenised for a BM25 top-N search. Results are merged with Reciprocal Rank Fusion, `score = α/(k+rank_dense) + (1-α)/(k+rank_bm25)`, or with `weighted` fusion (min-max normalised scores). The BM25 index is rebuilt lazily whenever the corpus changes.

## Free-tier tips

- Free-tier limits (requests/minute, requests/day, tokens/minute) change over time – see <https://ai.google.dev/gemini-api/docs/rate-limits>.
- The client retries `429/5xx` automatically, honouring the server's suggested delay, and throttles embedding calls.
- **Ingestion quota usage**: semantic chunking embeds *every sentence* (batched), then embeds the final chunks once more. Large PDFs can take a while and burn quota. Ways to reduce it: raise `EMBED_BATCH_SIZE`, ingest a few documents at a time, or set `buffer_size=0` in `Settings`.
- **Query quota usage**: 1 embedding call + 1 generation call per question (+1 if follow-up rewriting is on). Turn off rewriting in the sidebar to save requests.
- On the free tier, Google may use submitted content to improve its products – don't ingest confidential documents.

## Troubleshooting

| Problem | Fix |
|---|---|
| `429 RESOURCE_EXHAUSTED` persists | You've hit a quota. Wait, switch to `gemini-2.5-flash-lite`, or ingest fewer files at once. |
| `404 model not found` | Model names change; set `GEMINI_GEN_MODEL` / `GEMINI_EMBED_MODEL` to a currently available model from AI Studio. |
| "Existing index was built with EMBED_DIM=…" | Match `EMBED_DIM` to the old value, or delete `data/index/` and re-ingest. |
| PDF yields "empty" | It's probably a scanned image PDF – run OCR first (e.g. `ocrmypdf`). |
| `faiss` install fails | Use Python 3.10–3.12 and `pip install faiss-cpu`; on Apple Silicon use a recent pip. |

## Extending

- **Scale**: swap `IndexFlatIP` for HNSW/IVF in `VectorStore._new_index` (HNSW doesn't support `remove_ids`, so rebuild from SQLite on delete).
- **Reranking**: add a cross-encoder or LLM rerank step over the fused top-N in `HybridRetriever.retrieve`.
- **More formats**: add loaders in `rag/loaders.py` (HTML, PPTX, …).
