# გზამკვლევი (Gzamkvlevi): Georgian paperwork & rights assistant

Solo final project for the HIGGS "AI Agents" course. A website plus a self-made multi-agent assistant that runs fully locally on Ollama.

## Agents (LangGraph)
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

## Stack and constraints
- Python venv at `.venv`. Run with `.venv\Scripts\python`.
- LLM: Ollama on localhost:11434, with `gemma3:4b` or `qwen3:8b` (to be decided after testing) and `bge-m3` for embeddings.
- The laptop is CPU-only with 16 GB RAM. Keep `num_ctx` small (2048 to 4096) and stream responses.
- The local models' Georgian is weak and they invent facts, so answers must come from retrieved documents only and say "consult a professional" when unsure.
- C: is nearly full. Keep all data, caches and temp files inside this folder on D:.
- Send Georgian text to Ollama through Python (UTF-8), never through curl in Git Bash.
- Skills in `.claude/skills`: `ponytail` (minimal code) and `design-taste-frontend` (website design).
- Course example code to reuse patterns from: `../ai-llm-course`.
