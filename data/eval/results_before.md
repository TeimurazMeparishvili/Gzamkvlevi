# Evaluation results

35 questions, model qwen3:8b, embeddings bge-m3, top-4 retrieval.

| Metric | Hand-written | Public Service Hall | Unanswerable | All |
|---|---|---|---|---|
| Routing accuracy | 100% (10/10) | 75% (15/20) | – | 83% (25/30) |
| Retrieval hit rate @4 | 90% (9/10) | 75% (15/20) | – | 80% (24/30) |
| Answer correctness | 80% (8/10) | 75% (15/20) | 100% (5/5) | 80% (28/35) |
| Sentences verified as supported (faithfulness) | – | – | – | 97% |
| Agent self-corrected (switched tool / rewrote query) | 0% (0/10) | 20% (4/20) | 100% (5/5) | 26% (9/35) |
| Agent asked a follow-up question | – | – | – | 17% (6/35) |
| Median time per question | – | – | – | 86 s |

Answer correctness: hand-written = key fact present; Public Service Hall = embedding similarity to the official answer ≥ 0.75; unanswerable = the assistant said it has no information instead of guessing.
