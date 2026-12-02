# Integrating Corrective-RAG for Automated Compliance Documentation

Automatic compilation of draft documentation from a GitHub repository, using **Corrective RAG (CRAG)** built with **LangGraph**.

The system processes a target repository and fills [OpenRegulatory](https://openregulatory.com) templates for IEC 62304 / ISO 13485 compliance. The case study corpus is **MONAI Deploy App SDK**.

The LLM integration uses `ChatOllama` with Ollama's native chat API. See [MIGRATION.md](MIGRATION.md) for the migration history, functional checks and their limits. Generated drafts require review against the source evidence.

---

## Overview

Two distinct pipelines handle different input types:

**Case 1 — Bug Fixes Documentation List (structured data)**
GitHub Issues are fetched via the GitHub API and compiled directly into the template. Each issue becomes one row in the output table. No semantic retrieval — the data is already structured.

**Case 2 — Software Requirements and Software List (unstructured data)**
A full CRAG pipeline retrieves, grades and refines repository excerpts. The final generator uses a prompt for either requirements extraction or inventorying development and quality-management tools.

---

## Pipeline

### Input preparation

**Corpus ingestion** (`ingest_documents.py`) — required for CRAG when the index is missing. Loads `.md` and `.rst` files, splits them into chunks and persists local embeddings to Chroma. Rerunning ingestion replaces the existing index.

**Template parsing** (`template_parser.py`) — reads the OpenRegulatory `.md` template, splits it into sections, detects the target table (filtering out standard mapping tables), and extracts the field names to be filled.

### Case 1 — Bug Fixes (structured data)

1. `github_fetcher.py` downloads open and closed issues labeled `bug`, excludes pull requests and fetches paginated comments.
2. The CLI uses the first seven records from `data/github_bugs.json`. `direct_compiler.py` asks for a `Field | Value` table containing each template field once and validates the response before transposition.
3. An invalid table can be regenerated once for that issue, sharing the extra attempt with truncation recovery. The CLI saves the transposed report after a successful compilation.

### Case 2 — Software Requirements and Software List (unstructured data)

1. `crag_compiler.py` builds a macro-query from the template title and sends it to the CRAG graph
2. The CRAG graph executes:
   - **Retrieve** — fetch the top-k most similar chunks from Chroma
   - **Grade** — an LLM evaluator classifies each chunk as `correct`, `ambiguous`, or `incorrect`. An invalid JSON classification can be retried once for that chunk, sharing the extra attempt with truncation recovery.
   - **Route** based on cumulative confidence score:
     - `CORRECT` (conf ≥ upper threshold) → generate directly
     - `AMBIGUOUS` (lower ≤ conf < upper) → rewrite query, run corrective retrieval with MMR, re-grade
     - `INCORRECT` (conf < lower) → discard internal knowledge, rewrite the query and search the same Chroma index
   - **Knowledge Refinement** — ambiguous documents are split into fine-grained strips, filtered by cosine similarity, and recomposed to keep only relevant portions
   - **Generate** — compile the selected template from the retrieved evidence and validate the resulting Markdown table
   - **Abstain** — return an abstention when there is insufficient evidence under the pipeline rules
3. The CLI uses `recomposer.py` to wrap the validated table with metadata and save the final report.

---

## Project Structure

```
CRAG/
├── app/
│   ├── compiler/
│   │   ├── direct_compiler.py   # Case 1: structured data pipeline
│   │   └── crag_compiler.py     # Case 2: CRAG single-pass pipeline
│   ├── crag/
│   │   ├── graph.py             # LangGraph workflow
│   │   ├── llm.py               # Grader schema and LLM bindings
│   │   ├── vectorstore.py       # Embeddings, Chroma and retriever
│   │   ├── nodes.py             # Node functions (retrieve, grade, generate, ...)
│   │   ├── prompts.py           # Prompt templates
│   │   └── state.py             # GraphState + CragDocument
│   ├── retriever/
│   │   ├── github_fetcher.py    # GitHub Issues API client
│   │   └── ingest_documents.py  # Document ingestion into Chroma
│   ├── config.py                # Thresholds, paths, constants
│   ├── llm.py                   # Shared Ollama client and JSON validation
│   ├── markdown_table.py        # Structural and template-field validation
│   ├── embeddings.py            # Embedding model
│   ├── recomposer.py            # Assembles the final Markdown report
│   └── template_parser.py       # Parses OpenRegulatory .md templates
│
├── evaluation/
│   ├── datasets.py              # Gold sets for MONAI and Transformers corpora
│   ├── judge.py                 # LLM judge (faithfulness, relevance, table scoring)
│   ├── run_evaluation.py        # CRAG routing + retrieval + generation evaluation
│   ├── evaluate_table.py        # Table completeness / correctness / hallucination
│   └── optimize_threshold.py    # Confidence threshold grid search
│
├── data/
│   ├── monai/                   # MONAI Deploy App SDK source corpus
│   └── vectorstore/             # Chroma DB persistence
│
├── templates/                   # OpenRegulatory Markdown templates
├── reports/                     # Generated compliance reports (output)
├── main.py                      # Entry point
├── requirements.txt
├── docker-compose.yml
├── MIGRATION.md
└── .env.example
```

---

## Setup

### Configure the LLM

For a new setup, copy `.env.example` to `.env` at the project root. In PowerShell use `Copy-Item .env.example .env`. For an existing setup, update the LLM settings in `.env` and keep any existing `GITHUB_TOKEN`.

```bash
cp .env.example .env
```

| Variable | Value for Ollama |
|---|---|
| `LLM_BASE_URL` | HTTP(S) origin of the Ollama server. Use `http://host.docker.internal:11434` from Docker Desktop when Ollama runs on the host, or `http://localhost:11434` when running Python on that host. The client calls `/api/chat`. |
| `LLM_MODEL` | Name and tag of an installed Ollama chat model. The local server requires no API key. |
| `LLM_STRUCTURED_MODE` | `json_mode` (default) sends Ollama's `format: "json"` for the grader and judge. `prompt_json` requests JSON in the prompt. Both modes validate responses with Pydantic. |
| `LLM_CONTEXT_WINDOW` | Optional `num_ctx` in tokens. Leave it unset to use the Ollama server default. |
| `LLM_GRADER_MAX_TOKENS` | `64` |
| `LLM_GENERATOR_MAX_TOKENS` | `2048` for report tables and question answering. |
| `LLM_JUDGE_MAX_TOKENS` | `512` |
| `LLM_REWRITE_MAX_TOKENS` | `128` for query rewriting. |
| `GITHUB_TOKEN` | Optional token for downloading GitHub issues. |

The evaluation judge uses the application profile by default. `LLM_JUDGE_BASE_URL`, `LLM_JUDGE_MODEL`, and `LLM_JUDGE_STRUCTURED_MODE` can override it. A different judge model or endpoint uses its own `LLM_JUDGE_MAX_OUTPUT_TOKENS` and `LLM_JUDGE_CONTEXT_WINDOW` settings, with the default retry ceiling and server context when they are unset.

Ollama receives each role's generation budget as `num_predict`. The default retry ceiling is 4096 tokens and `LLM_MAX_OUTPUT_TOKENS` can override it. A truncated response can be retried once with the same messages and a higher budget. The calculation also accounts for the reported input usage and the configured context window when available.

Git and Docker's build context exclude `.env`. Docker Compose loads it at runtime through `env_file`. The CUDA setup still applies to local embeddings in CRAG and ingestion.

### With Docker

**1. Build the image**
```bash
docker compose build
```

The named `hf-cache` volume stores Hugging Face Hub and Xet caches across `docker compose run --rm` executions. To verify model reuse with an existing image and GPU, run the following two commands. The first may download the weights. The second loads them in offline mode from a fresh container. Both commands only load the embedding model.

```bash
docker compose run --rm -T crag python -B -c "from app.embeddings import get_embedding_model; get_embedding_model()"
docker compose run --rm -T -e HF_HUB_OFFLINE=1 crag python -B -c "from app.embeddings import get_embedding_model; get_embedding_model()"
```

**2. Ingest the corpus** (only needed once, or after corpus changes)
Place the source corpus in `data/monai/` first.
```bash
docker compose run --rm crag python -m app.retriever.ingest_documents
```

**3. Fetch GitHub Issues** (Case 1 only)
```bash
docker compose run --rm crag python -m app.retriever.github_fetcher
```

### Without Docker

**1. Install dependencies**
```bash
python -m pip install -r requirements.txt
```

**2. Ingest the corpus**
Place the source corpus in `data/monai/` first.
```bash
python -m app.retriever.ingest_documents
```

**3. Fetch GitHub Issues** (Case 1 only)
```bash
python -m app.retriever.github_fetcher
```

---

## Usage

### With Docker
```bash
docker compose run --rm crag python main.py
```

### Without Docker
```bash
python main.py
```

Interactive menu:
```
TEMPLATE COMPILER
Seleziona il caso:
  1 - Bug Fixes
  2 - Software Requirements
  3 - Software List
Scelta: _
```

Or pass the case directly:
```bash
# With Docker
docker compose run --rm crag python main.py bugs
docker compose run --rm crag python main.py requirements
docker compose run --rm crag python main.py software-list

# Without Docker
python main.py bugs
python main.py requirements
python main.py software-list
```

The Software List inventories tools used for development, testing, build, CI, issue tracking or quality management. Each entry needs supporting evidence. The compiler uses `N/A` for missing metadata and abstains when the corpus provides no eligible tools.

Validated reports are saved in `reports/`. A same-day rerun adds a numeric suffix such as `_2` so earlier reports are preserved. The CLI reports the provider's finish reason and token use when available. It exits with code 0 after saving a validated report, 2 for abstention and 1 for incomplete output or errors. Only a successful compilation creates a new report.

---

## Evaluation

### With Docker
```bash
docker compose run --rm crag python -m evaluation.run_evaluation
docker compose run --rm crag python -m evaluation.evaluate_table
docker compose run --rm crag python -m evaluation.optimize_threshold
```

### Without Docker
```bash
python -m evaluation.run_evaluation
python -m evaluation.evaluate_table
python -m evaluation.optimize_threshold
```

| Category | Metric | Description |
|----------|--------|-------------|
| Routing | Balanced Accuracy | Avg of answer accuracy and abstain accuracy |
| Routing | Precision / Recall / F1 | Binary classification (answer vs abstain) |
| Generation | Faithfulness (1–5) | Answer grounded in retrieved context |
| Generation | Relevance (1–5) | Answer addresses the query |
| Retrieval | Recall@k Pre/Post | Gold document retrieved / retained after grading |
| Performance | Per-node latency | Timing breakdown by pipeline stage |
