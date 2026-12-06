# გზამკვლევი · Gzamkvlevi

**A private, offline AI guide to Georgian law and public services.** Ask in Georgian or English about residence permits,
registering a business, state grants or renting a home. A team of AI agents finds the exact law article, answers, and
checks every sentence of its answer against the law text. Everything runs on a normal laptop: no cloud, no API keys,
no data leaves the computer.

> Solo final project, HIGGS "AI Agents" course 2026. Not legal advice.

| | |
|---|---|
| **Ask** | Questions in Georgian or English → short answer + the exact article (matsne.gov.ge, Public Service Hall) |
| **Life navigator** | "I'm a foreigner moving to Tbilisi, want to open an IT company and rent a flat" → specialists work in parallel → personal checklist → calendar file (.ics) |
| **Lease checker** | Upload a lease (PDF/TXT) → risky clauses with the matching Civil Code article and what to ask the landlord → downloadable report |
| **Always current** | A weekly job re-downloads the laws and re-indexes only what changed |

---

## Contents
1. [Why this project](#1-why-this-project) · 2. [Architecture](#2-architecture) · 3. [The agents](#3-the-agents) ·
4. [Libraries and why](#4-libraries-and-tools-and-why) · 5. [Project structure](#5-project-structure) ·
6. [Run it](#6-run-it) · 7. [Tests and evaluation](#7-tests-and-evaluation) · 8. [Engineering decisions](#8-engineering-decisions-measured-not-guessed) ·
9. [Limits, scaling, future](#9-limits-scaling-and-future-work) · 10. [Course features](#10-course-features-checklist)

---

## 1. Why this project

Georgian paperwork is spread across hundreds of law articles (matsne.gov.ge) and service pages, written in legal Georgian.
Foreigners can't read them; Georgians often can't find them. General chatbots answer confidently and **invent** fees,
deadlines and rules, and they send your private questions (your lease, your residence status) to a cloud.

Gzamkvlevi is built around three promises:

1. **Grounded** — answers come only from retrieved law text; every answer cites the article; every sentence is checked
   against it; when the documents don't cover a question it says *"I don't have information"* instead of guessing.
2. **Private by default** — runs locally with Ollama. Azure OpenAI is an optional chat provider; when enabled, prompts and retrieved passages are sent to the configured Azure deployment. Embeddings remain local.
3. **For a low-resource language** — Georgian is poorly served by AI tools; this project measures and works around
   what a small local model can and can't do in Georgian (see §8).

## 2. Architecture

```mermaid
flowchart LR
    U[Browser<br/>landing + app, ka/en, light/dark] -- SSE stream --> API[FastAPI<br/>web/main.py]
    API --> G[LangGraph agent<br/>agent/graph.py]
    API --> N[Navigator<br/>map-reduce]
    API --> L[Lease checker<br/>agent/lease.py]
    G <--> M[(SQLite<br/>conversation memory)]
    G --> R[Retrieval<br/>agent/core.py]
    N --> R
    L --> R
    R <--> C[(Chroma index<br/>3,045 passages)]
    R <--> O[Ollama<br/>bge-m3 embeddings + default qwen3:8b chat]
    R -. optional chat .-> A[Azure OpenAI v1<br/>GPT-5 mini deployment]
    F[fetch_docs / update_docs<br/>weekly] --> C
    S[matsne.gov.ge<br/>psh.gov.ge, GITA] --> F
```

**Request flow (Ask):** the browser posts a question → FastAPI streams Server-Sent Events: the agent's steps as they happen,
then the answer token by token, then sources + the per-sentence check.

**Data:** `scripts/fetch_docs.py` downloads three laws in Georgian **and** official English (Civil Code lease articles
531–580, Law on Entrepreneurs, Law on the Legal Status of Aliens), four grant-program resolutions, GITA program pages and
509 Public Service Hall Q&As (extracted from the site's embedded Next.js data). Laws are split **by article**, so every
chunk carries a citable title like *"Civil Code, Article 549"*. `scripts/build_index.py` embeds 3,045 chunks with bge-m3
into Chroma (cosine).

## 3. The agents

```mermaid
flowchart TD
    START((question)) --> SUP[supervisor<br/>routes by embeddings, LLM only if unsure;<br/>follow-ups stay with the same specialist]
    SUP --> CL{clarify<br/>detail missing?}
    CL -- yes --> HITL[/interrupt: ask the user<br/>e.g. 'on what basis: work, study, family…?'/]
    HITL --> ACT
    CL -- no --> ACT[act<br/>the specialist's LLM picks one of ITS tools]
    ACT --> GR{grade}
    GR -- another agent's documents<br/>match clearly better --> HO[handoff]
    GR -- weak results --> RW[rewrite<br/>retry 1: switch tool<br/>retry 2: legal-terms query]
    RW --> ACT
    GR -- still weak after 3 tries --> HO
    GR -- good --> RESP[respond<br/>compress → answer → verify]
    HO --> RESP
    RESP --> END((answer + sources<br/>+ sentence check))
```

Four specialists share one loop but have **their own tools** (the LLM chooses; tool calling via `bind_tools`):

| Specialist | Tools |
|---|---|
| Public services & business | `search_service_hall`, `search_entrepreneurs_law` |
| Immigration & residence | `check_residence_options` (maps work/study/family/investment/property to the law's wording), `search_aliens_law`, `search_service_hall` |
| Grants & funding | `match_programs` (business type → the official program documents), `search_grant_documents` |
| Renting | `check_clauses` (scans an uploaded lease), `search_civil_code` |

**Agent behaviours** (all visible in the app's *"How I found this"* panel):
- **Self-correction** — when the best match is below 0.58 the agent first switches tool, then rewrites the query in legal terms.
- **Handoff** — if another specialist's documents match clearly better (+0.08), the question moves there.
- **Human in the loop** — LangGraph `interrupt()` pauses the graph to ask a follow-up question; the reply resumes it.
- **Memory** — `SqliteSaver` checkpointer; a browser keeps one thread, so follow-ups ("And does a family member count?")
  keep their context and the conversation survives a server restart.
- **Honest refusal** — no passage above the calibrated 0.55 relevance → instant "I don't have information", no model call.
- **Verification** — each answer sentence is embedded and compared with the cited passages (same language only):
  supported / partly / not supported. The app shows a badge *"Checked against the law: 2 of 3 sentences confirmed"*;
  one click reveals which sentence is backed by which article.
- **Life navigator** — map-reduce with LangGraph `Send`: the situation is split into parts, each routed to its
  specialist and answered in parallel, then exported as an `.ics` calendar plan.

## 4. Libraries and tools, and why

| Need | Choice | Why this and not something else |
|---|---|---|
| Chat LLM | **qwen3:8b** via Ollama by default; optional Azure OpenAI / Azure AI Foundry GPT-5 mini | Ollama remains the default. Azure uses the deployment name on the OpenAI-compatible v1 Chat Completions endpoint, which supports the function-tool schemas used by the agent. |
| Embeddings | **bge-m3** | Multilingual: matches a Georgian or English question to Georgian or English law text. Also powers routing (<0.1 s) and sentence verification — no extra model. |
| Model runtime | **Ollama** | Local, CPU-friendly, one HTTP API for both models; settings for one-request-at-a-time, flash attention and a q8 cache keep both models in ~7 GB. |
| Vector DB | **Chroma** | Embedded (no server), persistent on disk, metadata filters (topic, source) that the tools use. |
| Agents | **LangGraph** | Explicit graph with conditional edges, `interrupt()` for human-in-the-loop, `Send` for parallel map-reduce, SQLite checkpointer for memory — the patterns from the course. |
| LLM glue | **LangChain** (`langchain-ollama`, `langchain-openai`, `langchain-chroma`, text splitters) | Tool binding, streaming callbacks, Chroma integration. |
| Web | **FastAPI + Server-Sent Events**, plain HTML/CSS/JS | Streams steps and tokens with no frontend build step. Design made with the taste-skill kit (dealt palette, gate-checked at 5 screen sizes). |
| Scraping | requests + BeautifulSoup, pypdf | Laws from matsne's HTML; lease uploads as PDF. |
| Tests | pytest | Offline unit tests + integration tests that skip when Ollama is down. |

## 5. Project structure

```
app/
├── agent/
│   ├── core.py        models, routing, retrieval, compression, answer, verification
│   ├── graph.py       LangGraph: supervisor → clarify → act ⟲ rewrite → handoff → respond; navigator
│   ├── lease.py       risky-clause rules, PDF reading, report
│   └── calendar.py    navigator → .ics
├── web/
│   ├── main.py        FastAPI: /api/chat (SSE), /api/stop, /api/answer_en, /api/navigator, /api/calendar,
│   │                  /api/lease/upload, /api/lease/report, /api/changes, /health
│   └── static/        index.html (landing), app.html (app), assets/ (design kit)
├── scripts/
│   ├── fetch_docs.py  download laws, Service Hall Q&As, grant programs
│   ├── build_index.py chunk + embed into Chroma
│   ├── update_docs.py law-change monitor (re-index only changed files), schedule_update.ps1 (weekly task)
│   ├── evaluate.py    35-question evaluation through the full agent (resumable)
│   ├── calibrate.py   relevance-threshold calibration
│   ├── chat.py        terminal chat with memory
│   └── compare_models.py, check_fixes.py, demo_run.py
├── tests/             test_offline.py (24 tests), test_integration.py (needs Ollama)
├── data/              raw/ (downloaded laws), chroma/ (index), eval/ (results)
├── start.ps1          one-command start on Windows
├── Dockerfile, docker-compose.yml
└── requirements.txt   pinned versions
```

## 6. Run it

**Requirements:** 16 GB RAM, ~10 GB disk, [Ollama](https://ollama.com) for bge-m3 embeddings, Python 3.12+. No GPU needed.

**Windows, one command** (creates the venv, pulls the models, downloads the laws, builds the index on first run):
```powershell
powershell -ExecutionPolicy Bypass -File start.ps1
```

**Manual**
```bash
python -m venv .venv && .venv\Scripts\pip install -r requirements.txt
ollama pull qwen3:8b && ollama pull bge-m3
.venv\Scripts\python -m scripts.fetch_docs      # ~2 min
.venv\Scripts\python -m scripts.build_index     # ~25 min on a CPU
.venv\Scripts\python -m uvicorn web.main:app --port 8000   # open http://localhost:8000
```

**Optional Azure OpenAI / Azure AI Foundry chat**

Copy `.env.example` to `.env`, then set the provider and your exact deployment name. Keep the key local; `.env` is ignored by git:
```dotenv
LLM_PROVIDER=azure_openai
AZURE_OPENAI_ENDPOINT=https://<resource-name>.services.ai.azure.com
AZURE_OPENAI_API_KEY=<your-api-key>
AZURE_OPENAI_DEPLOYMENT=<exact-GPT-5-mini-deployment-name>
LLM_TIMEOUT_S=60
```
The endpoint may also use `https://<resource-name>.openai.azure.com`; both are normalized to `/openai/v1/` without an API-version parameter. Azure requests use the `api-key` header and deployment name as `model`. Chat uses the v1 Chat Completions API because the agent binds function-tool JSON schemas; no separate JSON response schema is sent. The Azure model receives all retrieved passages without the local character-budget truncation, and no explicit token caps are sent; its own context window still applies. Each Azure inference request times out after at most 60 seconds and uses the existing fallback. Ollama must still run locally for bge-m3 embeddings. After changing `.env`, stop and restart the app (for example, run `start.ps1` again) so the provider configuration is reloaded.

**Docker**
```bash
docker compose up -d     # ollama + model download + app; open http://localhost:8000
```
`/health` reports whether the model server and the index are up (used by the Docker healthcheck).

**Recommended Ollama settings** (user environment variables): `OLLAMA_NUM_PARALLEL=1`, `OLLAMA_MAX_LOADED_MODELS=2`,
`OLLAMA_KEEP_ALIVE=30m`, `OLLAMA_FLASH_ATTENTION=1`, `OLLAMA_KV_CACHE_TYPE=q8_0`.

**Keep the laws current:** `powershell -File scripts\schedule_update.ps1` registers a weekly Windows task running
`scripts.update_docs`; changes are logged to `data/changes.json` and shown on the site ("Laws checked: …").

**Operations:** requests and timings are logged to `data/app.log`; updates to `data/update.log`.

## 7. Tests and evaluation

```bash
.venv\Scripts\python -m pytest                      # 24 offline tests in ~10 s (+ integration tests if Ollama runs)
.venv\Scripts\python -m scripts.evaluate --fresh    # 35 questions through the full agent → data/eval/results.md
```

**Evaluation set** (`scripts/evaluate.py`): 10 hand-written questions with a known article and key fact, 20 real
Public Service Hall questions (their official answer is the reference), and 5 questions the documents don't cover.

**Final results** (`data/eval/results.md`, 2026-11-25, all fixes in, through the full agent):

| Metric | Hand-written | Public Service Hall | Unanswerable | All |
|---|---|---|---|---|
| Routing accuracy | 100% (10/10) | 100% (20/20) | – | **100%** (30/30) |
| Retrieval hit rate @4 | 90% (9/10) | 100% (20/20) | – | **97%** (29/30) |
| Answer correctness | 90% (9/10) | 100% (20/20) | 100% (5/5) | **97%** (34/35) |
| Honest "I don't know" on out-of-scope questions | – | – | 100% (5/5) | **100%** |
| Sentences confirmed by the law (faithfulness) | – | – | – | 58% |
| Median time per question (CPU laptop) | – | – | – | 124 s |

**How the numbers moved** (each run is kept in `data/eval/`):

| Run | Routing | Retrieval | Correct | Faithfulness | Median time | What changed before it |
|---|---|---|---|---|---|---|
| First (`results_before.*`) | 83% | 80% | 80% | 97% | 86 s | — |
| Midday (`results_midday.json`) | 97% | 93% | 83% | 93% | 88 s | cross-check + handoff between specialists |
| Final, first pass (`results_final_v1.json`) | 100% | 97% | 94% | 58% | 124 s | complete answers instead of 3 sentences, follow-up handling, English official articles |
| **Final** | **100%** | **97%** | **97%** | 58% | 124 s | each article given once, in the answer's language; gentler refusal rule (the 5 out-of-scope questions are still refused) |

The trade-off is deliberate and visible: complete answers explain *how* to apply, not just *who* may apply, but they
add explanatory sentences that are not word-for-word in the law, so fewer sentences pass the strict check and answers
take longer. The app shows the check per answer ("2 of 3 sentences confirmed"), so the user sees it too.
The one remaining miss ("Where can a foreigner apply for a residence permit?") is answered after the evaluation's deliberately vague reply "general information" to the agent's follow-up question; with a real reason ("for work") it is answered correctly.

Answer correctness is strict: hand-written = the key fact appears; Public Service Hall = embedding similarity to the
official answer ≥ 0.75 (a correct but much shorter answer can fail it); unanswerable = the assistant refused instead of guessing.

## 8. Engineering decisions (measured, not guessed)

Every number below comes from a test run in this project.

| Problem found | What we measured | Fix |
|---|---|---|
| Model choice | gemma3:4b invented an answer when the text had none; qwen3:8b refused | qwen3:8b |
| Georgian is slow | ~1 token per Georgian character; CPU reads ~30 tok/s, writes ~4.5 tok/s → 125 s per answer | Contextual compression (keep only sentences similar to the question) + removing triple-repeated titles: **125 s → 44 s** |
| Relevance threshold | answerable top scores ≥ 0.62, unanswerable ≤ 0.49 (`calibrate.py`) | cut-off 0.55 → off-topic questions refused instantly |
| Empty context | after compression, a test answer invented a fee from an empty context | the model is never called without context (a unit test guards it) |
| Tool picker copied tool descriptions as its search query | evaluation question 1 answered the wrong thing with high confidence | the LLM only chooses the tool; search uses the user's words |
| 8B model writes broken Georgian queries | Georgian rewrite produced gibberish | self-correction switches tool first, rewrites in English legal terms (bge-m3 is cross-lingual) |
| Vague questions routed to the wrong agent | 4 of 7 evaluation misses | cross-check + handoff: routing 83% → 97%, retrieval 80% → 93% |
| Answers cut mid-word | Georgian ≈ 1 token/char hit the 160-token cap | complete answers with a 900-token safety stop, repetition penalty and a **Stop** button that really stops the model |
| The model refused questions the text clearly answered | the same article appeared twice, in Georgian and English | each article once, in the answer's language + "answer with what is relevant": correctness **94% → 97%**, out-of-scope still 100% refused |
| Clumsy Georgian answers | same question: Georgian 119 s & weak, English 34 s & correct | "🇬🇧 English answer" re-answers from the **official English text of the same articles**, checked English-to-English |
| Machine ran out of RAM during long runs | evaluation stalled twice | evaluation saves after every question and resumes |

## 9. Limits, scaling and future work

**Honest limits**
- **Speed:** on a CPU laptop an answer takes ~30 s (English) to 1–3 min (Georgian). Steps and tokens stream so the wait is visible, and Stop works.
- **Georgian writing quality** of an 8B model is the weakest part; the English answer button and the sentence check mitigate it.
- **Coverage:** three laws, four grant programs and the Public Service Hall Q&As — not all of Georgian law.
- **Not legal advice.** The rule-based lease checker knows six risk types; it can miss others.

**Scaling**
| Bottleneck | Next step |
|---|---|
| CPU generation (4.5 tok/s) | Any GPU (10–50× faster), or a hosted model behind the same `ChatOllama` interface (`OLLAMA_HOST`) |
| One request at a time | Ollama `NUM_PARALLEL` > 1 on a GPU; FastAPI already handles concurrent streams |
| Georgian quality | A 12–14B model or a Georgian-tuned model; the agent code does not change |
| Embedded Chroma | Chroma server or pgvector; `search()` is the only function that touches it |
| More laws | Add a matsne id to `LAWS` in `fetch_docs.py` and a tool to `TOOLS` — the pipeline, citations and tests already generalise |

**Sustainability** — laws change: `update_docs.py` re-downloads weekly and re-indexes only changed files (seconds instead
of a 25-minute rebuild), logging exactly which articles changed. Versions are pinned in `requirements.txt`; the index can
always be rebuilt from public sources with two scripts.

**Future work** — more laws (Tax Code, Labour Code), user accounts with saved plans, reminders before navigator deadlines,
filling official forms from the conversation, a mobile layout for the lease camera upload.

## 10. Course features checklist

| Course topic | Where |
|---|---|
| LLMs, local models (L1, L2, L4) | Ollama, qwen3:8b, model comparison script |
| RAG with a vector DB (L3, L4) | Chroma + bge-m3, article-level chunks, citations, compression, calibrated threshold |
| Evaluation (L4) | `scripts/evaluate.py`, `scripts/calibrate.py`, results in `data/eval/` |
| LangGraph, conditional edges, loops (L5) | `agent/graph.py`: grade → rewrite → act loop, handoff |
| Human in the loop (L5) | `interrupt()` follow-up questions, lease upload request |
| Memory (L5) | `SqliteSaver` checkpointer, follow-up handling |
| Multi-agent, supervisor, tools (L6) | supervisor + 4 specialists with their own tools, handoff, map-reduce navigator (`Send`) |
| Claude Code (L8) | built with Claude Code skills: `ponytail` (minimal code) and `taste-skill` (design) |
