# CiteRight

A research assistant that answers from your documents and the web, cites where each claim came
from, and refuses to make things up.

[![CI](https://github.com/Theepankumargandhi/Multi-Agent-Orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/Theepankumargandhi/Multi-Agent-Orchestration/actions/workflows/ci.yml)

Most chat assistants write a fluent answer first and leave you to work out which parts are true.
CiteRight checks the answer before you see it. Every factual claim is matched against the evidence
it retrieved; claims with no support, or that contradict a source, are removed. If nothing
survives, it says it doesn't have enough evidence instead of guessing.

## What it does

- **Answers from your documents.** Upload or ingest PDFs and Markdown; questions about them use
  hybrid retrieval (vector + BM25, fused with reciprocal-rank fusion). Each citation is a chip:
  click it to read the cited page under the answer.
- **Searches the web, with your permission.** Questions about recent events trigger a web search
  that pauses for your approval first. Answers include links to the pages used.
- **Checks every answer.** A grounding verifier maps each claim to evidence, rejects citations to
  pages it never retrieved, and catches claims that contradict their source (numbers, negation,
  opposite words). See [docs/grounding-verification.md](docs/grounding-verification.md).
- **Checks answers you got somewhere else.** Paste an answer from another chatbot or a colleague
  into **Check an answer** and each sentence comes back as supported, not in your documents, or
  contradicted, with the page that decides it and a copy of the answer with only the supported
  sentences. No language model is involved, so a check is free and gives the same result every
  time. The same check is available to Claude Desktop, Claude Code or Cursor through the MCP
  server; see [docs/mcp-server.md](docs/mcp-server.md).
- **Refuses unsafe requests.** A moderation model checks each message first and fails closed.
- **Does exact maths.** Arithmetic goes to a calculator, not the language model.
- **Remembers conversations.** Threads persist per user; approval decisions survive an API restart.
  Follow-ups such as "and in 2024?" or "is it enabled by default?" are rewritten from the
  conversation into a standalone question before searching.

## How a question flows

```
question → safety check → router ─┬─ your documents (RAG / knowledge graph)
                                  ├─ web search (after you approve)
                                  ├─ calculator
                                  └─ general chat
                       → draft answer → grounding check → release / repair / abstain
```

The flow is a LangGraph state machine with one node per step (17 in total), served by FastAPI
with a React UI. Details: [docs/architecture/agent_runtime_flow.md](docs/architecture/agent_runtime_flow.md).

## Quick start

You need Python 3.11+, Node 22.12+ and a free [Groq API key](https://console.groq.com/keys)
(or an OpenAI key).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt
python -m pip install --no-deps --editable .

cp .env.example .env                 # then set GROQ_API_KEY
python scripts/ingestion/ingest_repo_docs.py   # index this repo's docs so you can ask about them
python run_service.py                # API on http://127.0.0.1:8000
```

In a second terminal:

```bash
cd frontend
npm ci --ignore-scripts
npm run dev                          # UI on http://127.0.0.1:5173
```

Create an account in the UI and ask, for example:

- "How does web search approval work in this project?" (your documents)
- "What is 17 percent of 850?" (calculator)
- "Latest news about open-weight LLMs" (web, asks for approval)

### Checking an answer

Open **Check an answer** in the sidebar, paste the text (up to 8,000 characters) and, if you have
it, the question it was answering. The first 12 claims are checked; pleasantries such as "Hope
this helps!" are skipped. It searches the same documents as **Ask**: the shared docs and your own
uploads.

<!-- not evidence -->
I tried it on a made-up answer about the sample annual report. "Revenue was 4.82 million euro,
up 11 percent" came back supported (page 3). "The Clifden site was offline for 14 days" came back
contradicted, because page 4 says 9 days. "The battery pilot was delayed because the supplier went
bankrupt" was not supported: the report gives a different reason. "Tidewater plans to open an
office in Lisbon" was not found anywhere.

It has the same blind spots as the checker in **Ask**. One I hit while testing: "Memory is on by
default" passed, because the memory doc says "*It* is disabled by default" and the checker does
not work out what "it" refers to. Treat "supported" as "the documents say something close to
this", and read the passage it shows.
<!-- /not evidence -->

### Your own documents

In the app, use **Upload a document** (PDF, Markdown or text, up to 10 MB). The file is indexed
in about a second, **Answer from my documents** switches on, and answers cite the file and page.
Uploads are private: each chunk is tagged with its owner, and a search reads only the shared docs
plus the asker's own files. Only the extracted text is kept, and **Remove** deletes it. Scanned
PDFs without a text layer need OCR first.

To index a folder for everyone on the server instead:

```bash
python scripts/ingestion/ingest_local_rag_pdfs.py --pdf-dir path/to/pdfs   # PDFs
python scripts/ingestion/ingest_repo_docs.py notes/ more-notes.md          # Markdown
```

Embeddings run on your machine for free by default (`RAG_EMBEDDING_BACKEND=local`), so no OpenAI
key is needed.

### Docker

```bash
cp .env.example .env                 # set GROQ_API_KEY
docker compose up --build            # UI on http://127.0.0.1:8080
```

Data (accounts, conversations, document index) persists in the `citeright_data` volume.

### Public demo (Hugging Face Spaces)

`docker/Dockerfile.demo` runs the API and the UI in one container on port 7860, with this
project's docs indexed as sample documents. It sets `DEMO_MODE=true`, which caps questions per
account per hour and for the whole server per day, keeps at most 3 small files per account, and
tells visitors that nothing persists. To publish your own:

1. Create a [Hugging Face](https://huggingface.co) account and a token with write access.
2. In this GitHub repository, add the token as the `HF_TOKEN` secret and set the `HF_SPACE`
   variable to `<your-username>/citeright` (Settings → Secrets and variables → Actions).
3. Run **Actions → Deploy demo → Run workflow**. It creates the Space and uploads the app.
4. In the Space's **Settings → Variables and secrets**, add `GROQ_API_KEY` as a secret. The Space
   rebuilds and restarts.

On the free CPU tier, the Space sleeps when unused and wakes on the next visit, and every restart
deletes accounts, chats and uploads.

## Configuration that matters

| Variable | Default | Effect |
|---|---|---|
| `GROQ_API_KEY` / `OPENAI_API_KEY` | – | At least one is required. |
| `GROUNDING_VERIFICATION_ENABLED` | `true` in `.env.example` | Check claims before release. While on, answers from evidence stream sentence by sentence, each shown once its sources support it. |
| `GROUNDING_MEANING_CHECK` | `false` | Add a small local model that compares meanings to the claim check. First run `python scripts/download_meaning_model.py` (about 96 MB). See [results](docs/grounding-verification.md#optional-meaning-check). |
| `GROUNDING_SECOND_LOOK` | `false` | When the check deletes sentences from a document answer, search again for them and retry once. One extra model call when it runs. See [results](docs/grounding-verification.md#second-look). |
| `EVIDENCE_QUALITY_ENABLED` | `false` | Drop duplicate, stale, injected or conflicting web evidence; web answers then need 2+ independent sources. |
| `GRAPH_WEB_HITL_ENABLED` | `true` | Ask before each web search. |
| `TAVILY_API_KEY` | – | Search with [Tavily](https://tavily.com) (free tier: 1,000 searches a month) instead of the free DuckDuckGo-library backends, which often return nothing or only news. Without it, or if Tavily fails, the free backends are used. |
| `RAG_EMBEDDING_BACKEND` | `local` | `local` (free, on your machine) or `openai`. Each has its own index; an index built with `openai` needs it set to stay visible. |
| `AGENT_MEMORY_ENABLED` | `false` | Opt-in long-term memory per user. |
| `MAX_UPLOAD_BYTES` | `10485760` | Largest file accepted by **Upload a document** (other requests keep `MAX_REQUEST_BYTES`). |
| `DEMO_MODE` | `false` | Public-demo limits: `DEMO_QUESTIONS_PER_HOUR` per account (15), `DEMO_QUESTIONS_PER_DAY` for everyone (300), `DEMO_MAX_DOCUMENTS` per account (3). |
| `WEB_DIR` | – | Serve the built UI from the API's port, with the API under `/api` (used by the demo image). |

Everything else is documented in [.env.example](.env.example).

## Testing and evaluation

```bash
python -m pytest -q                  # ~220 unit and integration tests, no API key needed
python -m ruff check .
cd frontend && npm test              # UI tests with recorded responses
```

CI also runs offline quality gates that must pass on every pull request:

| Gate | What it checks |
|---|---|
| `evals.run_offline_evals` | Router picks the right path on the routing benchmark (≥ 95%). |
| `evals.run_experiments` | Same benchmark through the experiment runner, against a keyword baseline. |
| `evals.grounding_evaluation` | 14 cases: supported, unsupported, fabricated citations, contradictions, repair. |
| `evals.evidence_quality_evaluation` | Prompt injection, duplicates, stale and conflicting evidence. |
| `evals.memory_evaluation` | Tenant isolation, memory poisoning, deletion. |

**Answer accuracy** is measured by asking the real agent 50 questions (project docs, an uploaded
report, questions it cannot answer, false premises, maths and safety). With Groq
`openai/gpt-oss-120b`, 47 of 50 pass and the median answer takes 1.4 s. With OpenAI `gpt-4o-mini`,
49 of 50 pass with the claim check on and 49 with it off, so on these questions it no longer costs a
correct answer. Method, results and the remaining failures:
[docs/answer-evaluation.md](docs/answer-evaluation.md).

Retrieval quality is measured on 28 labelled questions about this repository's docs
(`evals/datasets/retrieval_repo_docs.jsonl`): the right document is in the top 3 for 25 of them.
`python -m evals.rerank_ablation` reruns it against your index and compares optional reranking.
With uploads, they and the project docs share six places and each keeps at least two, so neither
crowds the other out: the right page is found for 20 of 20 questions about two uploaded PDFs, and the
right project document for 27 of 28 (`python -m evals.upload_retrieval_evaluation`, no key needed).

A live smoke test against Groq is opt-in:
`CITERIGHT_LIVE_SMOKE=1 python -m pytest tests/test_live_smoke.py -m integration`.

## Limits

- The grounding check is a deterministic heuristic, not an entailment model. It misses paraphrased
  opposites outside its word lists, unit conversions other than bytes to MB and GB, implicit
  negation, and sentences whose subject is only a pronoun ("It is disabled by default"). It checks
  that a figure belongs to the same period ("2 cents" is not "2 cents a month"), but not that it
  belongs to the same thing. Measured results are in
  [docs/grounding-verification.md](docs/grounding-verification.md).
- The offline gates test logic with authored cases. Answer accuracy is measured separately on 50
  questions; scoring is strict keyword matching, and results vary by a question or two between runs.
- Groq's free tier allows the safety model 3 requests a minute; beyond that a second model does the
  check, so answers no longer wait.
- Without `TAVILY_API_KEY`, web search uses free backends that block automated clients
  unpredictably; questions about recent events get the weakest results. Factual questions
  search web pages before news, and other backends are tried when the first returns nothing.

## Repository map

| Path | Contents |
|---|---|
| `agent/` | LangGraph agent, retrieval, grounding, safety, memory, tools |
| `run_mcp.py`, `agent/citeright_mcp.py` | CiteRight as an MCP server |
| `service/` | FastAPI app: auth, streaming, approvals, conversation store |
| `frontend/` | React UI |
| `evals/` | Offline evaluation gates and datasets |
| `scripts/ingestion/` | Document ingestion |
| `client/`, `schema/` | Python client and shared request/response models |
| `docs/` | Architecture, grounding, evidence quality, memory, security |

The repository started as a broader agent platform (coding agent, document workbench, training
experiments). Those parts are preserved on the `archive/full-platform` branch.

## License

MIT
