# fmcsa-rag — Daily Build Plan (Days 36–56)

## Project
Production RAG agent over FMCSA trucking regulations (~8,000 pages).
Hybrid retrieval (BM25 + dense + reranker), citations on every claim, groundedness guardrail.

## Stack
- Python 3.12+, LangChain or LlamaIndex, Qdrant, OpenAI embeddings, Cohere reranker
- FastAPI, httpx, truststore, Pydantic v2
- Conventions: `X | None`, `list[X]`, Pydantic everywhere, no `requests`

## Tasks

### DAY 36
**Task:** Project scaffolding.
Create `pyproject.toml` (name `fmcsa-rag`, deps: `langchain`, `langchain-openai`, `qdrant-client`, `cohere`, `rank_bm25`, `pypdf`, `beautifulsoup4`, `httpx`, `truststore`, `fastapi`, `uvicorn`, `pydantic`, `python-dotenv`, `tiktoken`). Directory structure: `fmcsa/`, `fmcsa/ingest/`, `fmcsa/retrieval/`, `fmcsa/agent/`, `fmcsa/api/`, `data/raw/`, `data/chunks/`, `evals/`, `tests/`. Create `.gitignore` (data/raw/, data/chunks/, *.pkl), `.env.example` (`OPENAI_API_KEY=`, `COHERE_API_KEY=`, `QDRANT_URL=`, `QDRANT_API_KEY=`), `fmcsa/__init__.py`.
**Commit message:** `feat: project scaffolding — pyproject.toml, directory structure`

### DAY 37
**Task:** FMCSA corpus downloader.
Create `fmcsa/ingest/downloader.py`. `FMCSADownloader` class using `httpx.AsyncClient` with `truststore`. Target: FMCSA regulations index pages. Download HTML of regulation parts (49 CFR Parts 300-399). Store raw HTML in `data/raw/{part_number}.html`. `DocumentMetadata` Pydantic model: `source_url`, `part_number`, `title`, `downloaded_at`. Save metadata to `data/raw/metadata.json`. Add retry logic (3 attempts, exponential backoff). Create `scripts/download_corpus.py`.
**Commit message:** `feat: FMCSA corpus downloader — httpx async, retry logic, metadata tracking`

### DAY 38
**Task:** Document parser.
Create `fmcsa/ingest/parser.py`. `FMCSAParser` class. `parse_html(html: str, metadata: DocumentMetadata) -> list[ParsedSection]`. `ParsedSection` Pydantic model: `section_id`, `title`, `content`, `source_url`, `part_number`, `word_count`. Use BeautifulSoup to extract regulation sections (h2/h3 headings as section boundaries). Strip navigation, headers, footers. Save parsed sections to `data/chunks/parsed_sections.json`. Create `scripts/parse_corpus.py`.
**Commit message:** `feat: document parser — BeautifulSoup HTML extraction, section metadata`

### DAY 39
**Task:** Text chunking pipeline.
Create `fmcsa/ingest/chunker.py`. `TextChunker` class. `chunk(sections: list[ParsedSection]) -> list[Chunk]`. `Chunk` Pydantic model: `id` (uuid4), `text`, `source_url`, `section_id`, `part_number`, `token_count`, `char_count`. Strategy: recursive character splitting, chunk_size=512 tokens, overlap=50 tokens. Use `tiktoken` for token counting. Preserve `source_url` on every chunk. Save to `data/chunks/chunks.json`. Log chunk count and avg token count.
**Commit message:** `feat: chunking pipeline — recursive split, 512-token chunks, source URL preserved`

### DAY 40
**Task:** BM25 retriever.
Create `fmcsa/retrieval/bm25_retriever.py`. `BM25Retriever` class using `rank_bm25`. `build_index(chunks: list[Chunk])`: tokenizes chunk text, builds BM25Okapi index. `retrieve(query: str, top_k: int = 20) -> list[RetrievalResult]`. `RetrievalResult` Pydantic model: `chunk`, `score`, `retriever`. Persist index to `data/chunks/bm25_index.pkl`. `load_index(path: str)` classmethod. Write unit test with 5 chunks.
**Commit message:** `feat: BM25 retriever — rank_bm25, persistent index, top-k retrieval`

### DAY 41
**Task:** Dense embedding pipeline.
Create `fmcsa/retrieval/embedder.py`. `ChunkEmbedder` using OpenAI `text-embedding-3-small` via `httpx.AsyncClient` with `truststore`. `embed_chunks(chunks: list[Chunk], batch_size: int = 100) -> list[ChunkEmbedding]`. `ChunkEmbedding` Pydantic model: `chunk_id`, `embedding: list[float]`. Progress bar via `rich`. Save embeddings to `data/chunks/embeddings.json`. Log total cost estimate (pricing: $0.02/1M tokens).
**Commit message:** `feat: dense embedding pipeline — OpenAI text-embedding-3-small, batch processing`

### DAY 42
**Task:** Qdrant vector store.
Create `fmcsa/retrieval/vector_store.py`. `QdrantStore` class. `create_collection(name: str, vector_size: int = 1536)`. `upsert(embeddings: list[ChunkEmbedding], chunks: list[Chunk])`: stores vectors with chunk metadata as payload. `search(query_embedding: list[float], top_k: int = 20) -> list[RetrievalResult]`: cosine similarity search. Use `qdrant_client` (cloud or local). Create `scripts/build_index.sh` that runs download → parse → chunk → embed → upsert in sequence.
**Commit message:** `feat: Qdrant vector store — collection setup, upsert, cosine search`

### DAY 43
**Task:** Hybrid retrieval with RRF fusion.
Create `fmcsa/retrieval/hybrid.py`. `HybridRetriever` class. `retrieve(query: str, top_k: int = 10) -> list[RetrievalResult]`: runs BM25 and dense retrieval in parallel (`asyncio.gather`), fuses results with Reciprocal Rank Fusion (RRF, k=60). `rrf_score(rank: int, k: int = 60) -> float`. Merged results deduplicated by `chunk_id`. Returns top_k fused results sorted by RRF score.
**Commit message:** `feat: hybrid retrieval — BM25 + dense + RRF fusion`

### DAY 44
**Task:** Cohere reranker.
Create `fmcsa/retrieval/reranker.py`. `CohereReranker` class using `httpx.AsyncClient` with `truststore` (not the Cohere SDK — use the API directly for truststore support). `rerank(query: str, results: list[RetrievalResult], top_n: int = 5) -> list[RetrievalResult]`. Calls Cohere `rerank` endpoint, returns results sorted by reranker score. Update `HybridRetriever.retrieve()` to call reranker as final step. Add `COHERE_API_KEY` to env.
**Commit message:** `feat: Cohere reranker — post-retrieval reranking, top-5 results`

### DAY 45
**Task:** RAG agent — retrieval to generation.
Create `fmcsa/agent/rag_agent.py`. `RAGAgent` class. `answer(query: str) -> RawAnswer`: calls `HybridRetriever`, formats retrieved chunks into context, calls OpenAI with system prompt instructing it to answer using ONLY provided context and cite sources. `RawAnswer` Pydantic model: `answer_text`, `retrieved_chunks: list[RetrievalResult]`, `model`, `prompt_tokens`, `completion_tokens`.
**Commit message:** `feat: RAG agent — retrieve → generate pipeline`

### DAY 46
**Task:** Citation formatter.
Create `fmcsa/agent/citations.py`. `CitationFormatter`. `format(raw: RawAnswer) -> CitedResponse`. `CitedResponse` Pydantic model: `answer: str`, `citations: list[Citation]`, `cost_usd: float`. `Citation` Pydantic model: `text_snippet`, `source_url`, `part_number`, `section_id`. Logic: match each sentence in `answer_text` to the chunk it most likely came from (substring match or embedding similarity). Append `[Source: url]` inline. Calculate `cost_usd` from token counts and OpenAI pricing.
**Commit message:** `feat: citation formatter — source URL on every claim, cost tracking`

### DAY 47
**Task:** Groundedness guardrail.
Create `fmcsa/agent/guardrail.py`. `GroundednessGuardrail`. `check(response: CitedResponse, chunks: list[RetrievalResult]) -> GroundednessResult`. For each sentence in the answer, use OpenAI to check: "Is this sentence directly supported by any of the retrieved chunks? Answer yes/no and cite the chunk." `GroundednessResult` Pydantic model: `overall_score: float`, `sentence_results: list[SentenceGroundedness]`, `flagged_sentences: list[str]`. If `overall_score < 0.8`, regenerate or append disclaimer.
**Commit message:** `feat: groundedness guardrail — sentence-level support check, auto-disclaimer`

### DAY 48
**Task:** Eval dataset part 1.
Create `evals/dataset.yaml`. Write 25 eval cases. Each case: `id`, `query`, `expected_answer_contains: list[str]`, `expected_source_parts: list[str]` (e.g. "Part 395"), `requires_citation: bool`, `category` (hours_of_service | vehicle_inspection | driver_qualification | cargo | general). Focus on real FMCSA regulation questions.
**Commit message:** `feat: eval dataset — first 25 cases covering FMCSA regulation categories`

### DAY 49
**Task:** Eval dataset part 2 + eval runner.
Add 25 more cases (total 50). Create `evals/runner.py`: for each case runs RAG agent, applies 3 scorers: (a) groundedness score from `GroundednessGuardrail`, (b) helpfulness from LLM-judge, (c) citation accuracy (checks `expected_source_parts` appear in citations). Writes `evals/results.json` with per-case breakdown. Print Rich table.
**Commit message:** `feat: eval dataset complete (50 cases) + 3-scorer eval runner`

### DAY 50
**Task:** Cost-per-query tracking.
Create `fmcsa/agent/cost_tracker.py`. `CostTracker` Pydantic model: `embedding_tokens: int`, `reranker_calls: int`, `llm_prompt_tokens: int`, `llm_completion_tokens: int`, `total_cost_usd: float`. Pricing constants for OpenAI embedding, GPT-4o, Cohere rerank. Wire `CostTracker` into `RAGAgent.answer()` — return it alongside `CitedResponse`. Log cost to stdout on every query. Add `cost_usd` field to FastAPI response.
**Commit message:** `feat: cost-per-query tracking — USD breakdown per embedding/rerank/LLM call`

### DAY 51
**Task:** FastAPI service.
Create `fmcsa/api/app.py`. Endpoints: `POST /query` (body: `QueryRequest{query: str}`, response: `QueryResponse{answer, citations, groundedness_score, cost_usd, latency_ms}`), `GET /health`. Lifespan context manager initializes `RAGAgent`. Stream option: `POST /query/stream` returns Server-Sent Events. All types Pydantic. Run with uvicorn.
**Commit message:** `feat: FastAPI service — /query, /query/stream (SSE), /health`

### DAY 52
**Task:** Fly.io deployment config.
Create `Dockerfile` (python:3.12-slim, install deps, run uvicorn on 0.0.0.0:8000). Create `fly.toml` (app `fmcsa-rag`, region `lax`, port 8000, health check `/health`). Create `.dockerignore`. Create `scripts/deploy.sh` (`flyctl deploy`). Create `scripts/run_local.sh`. Add `FLY_API_TOKEN` to `.env.example`. Test docker build locally.
**Commit message:** `feat: Fly.io deployment — Dockerfile, fly.toml, deploy script`

### DAY 53
**Task:** fleet-ops-copilot final polish.
In the `fleet-ops-copilot` repo: Create full `README.md` (title + tagline + live URL placeholder + eval scorecard link + architecture diagram in ASCII + "what's interesting" bullets + "what I learned" bullets + 3-command run-locally). Update `EVALS.md` with final numbers. Add trace screenshot placeholder note. Ensure all imports use correct conventions (`X | None`, `list[X]`). Run eval suite, update pass rates in EVALS.md.
**Commit message:** `docs: fleet-ops-copilot README, EVALS.md final polish`

### DAY 54
**Task:** acescore final polish.
In the `acescore` repo: Create `README.md` (5-line quickstart showing `pip install acescore`, `acescore run dataset.yaml --report report.html`). Create `examples/` directory with `example_dataset.yaml` and `example_agent.py` showing 5-line integration. Verify CLI works end to end. Create `CHANGELOG.md` (v0.1.0 entry). Final pyproject.toml metadata check.
**Commit message:** `docs: acescore README, examples, CHANGELOG v0.1.0`

### DAY 55
**Task:** fleet-mcp-server final polish.
In the `fleet-mcp-server` repo: Create `README.md` with `claude_desktop_config.json` snippet prominently placed, tool/resource reference table, 3-command run-locally. Create `EVALS.md`. Verify all 4 MCP tools and 2 resource URIs work against initialized DuckDB. Add `scripts/demo.py` showing programmatic tool calls. Final pyproject.toml check.
**Commit message:** `docs: fleet-mcp-server README, EVALS.md, demo script`

### DAY 56
**Task:** fmcsa-rag final polish + all repos reviewed.
In `fmcsa-rag`: Create `README.md` (title: "FMCSA Regulations RAG Agent", tagline, live URL placeholder, architecture diagram, what's interesting, what I learned, 3-command run). Update `EVALS.md` with 50-case eval results (groundedness %, helpfulness %, citation accuracy %). Check all 4 repos have: README.md, EVALS.md, .env.example, Dockerfile or fly.toml. Final commit.
**Commit message:** `docs: fmcsa-rag README, EVALS.md — all 4 portfolio projects complete`
