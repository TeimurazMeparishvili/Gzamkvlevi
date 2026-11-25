# გზამკვლევი (Gzamkvlevi): Georgian paperwork & rights assistant

Solo final project for the HIGGS "AI Agents" course. A website plus a self-made multi-agent assistant that runs fully locally on Ollama.

## Pitch (decided 2026-11-25)
"A private, offline AI legal navigator for Georgian, a low-resource language. Runs on a normal laptop, no data leaves the device, every sentence is checked against the actual law."
Standout features: **A. Sentence verification** (each answer sentence colored by embedding similarity to the cited chunks, click opens the article) and **B. Life-situation navigator** (user describes their situation → specialists run in parallel → one personal checklist with sources). Also chosen: **C. Lease risk report** (`agent/lease.py`: rule-based clause scan + Civil Code search → standalone HTML report, browser "Save as PDF", because there's no Georgian TTF font for a PDF library) and **D. Law-change monitor** (`scripts/update_docs.py`: re-download, re-index only changed files, log to data/changes.json; weekly via `scripts/schedule_update.ps1`).

## Agents (LangGraph, `agent/graph.py`)
Graph: `supervisor → clarify (interrupt) → act ⟲ rewrite → respond`. `act` = the specialist's LLM picks one of its own tools (TOOLS dict);
`grade` loops back when best match < 0.58: retry 1 switches tool, retry 2 rewrites the query in English legal terms (qwen3 writes poor Georgian).
`trace` records every step for the website. Navigator (`build_navigator`) = map-reduce with Send; `agent/calendar.py` exports it as .ics.
A supervisor routes each question to one specialist:
1. **Public services & law**: procedures from Georgian laws (matsne.gov.ge) and Public Service Hall rules.
2. **Grants & funding**: Enterprise Georgia, GITA, Rural Development Agency, EU and scholarship programs.
3. **Immigration & visas**: rules for foreigners in Georgia (the English/global audience).
4. **Rental contract checker**: the user uploads a lease, and the agent flags risky clauses against the Civil Code.

## Required course features (graded, so never cut these as "extra")
- RAG with Chroma and Ollama embeddings (bge-m3), and every answer cites its sources
- A LangGraph supervisor with specialist agents, plus tool calling
- Human in the loop: the agent asks a follow-up question when the user's situation is unclear
- Conversation memory saved with the SQLite checkpointer
- An evaluation script: a test question set scored on retrieval hit rate and answer correctness
- A Georgian/English website served by FastAPI

## Grading criteria (from the course; deadline 2026-11-27)
1. Idea, innovation, pitch → pitch deck (5–7 slides)
2. Architecture and design → architecture diagram in README, designed website
3. Implementation
4. LLM / AI implementation
5. Project structure → clean folders, requirements.txt
6. Libraries and tools → README explains why each was chosen
7. Code quality and testing → pytest in tests/ + evaluation script with results
8. Sustainability, scaling, future development → README section
9. Deployment and operations → Dockerfile + docker-compose, start script, /health, logging
10. Documentation and reproducibility → README setup steps, pinned versions, fetch/build scripts

## Stack and constraints
- Python venv at `.venv`. Run with `.venv\Scripts\python`.
- LLM: Ollama on localhost:11434, with `qwen3:8b` (chosen 2026-11-25: gemma3:4b is 2x faster but made up an answer when the documents had none; call with `think: false`) and `bge-m3` for embeddings.
- The laptop is CPU-only with 16 GB RAM. Keep `num_ctx` small (2048 to 4096) and stream responses.
- The local models' Georgian is weak and they invent facts, so answers must come from retrieved documents only and say "consult a professional" when unsure.
- C: is nearly full. Keep all data, caches and temp files inside this folder on D:.
- Send Georgian text to Ollama through Python (UTF-8), never through curl in Git Bash.
- Skills in `.claude/skills`: `ponytail` (minimal code) and `design-taste-frontend` (website design).
- Course example code to reuse patterns from: `../ai-llm-course`.
