# Evaluation results

35 questions, model qwen3:8b, embeddings bge-m3, top-4 retrieval.

| Metric | Hand-written | Public Service Hall | Unanswerable | All |
|---|---|---|---|---|
| Routing accuracy | 100% (10/10) | 100% (20/20) | – | 100% (30/30) |
| Retrieval hit rate @4 | 90% (9/10) | 100% (20/20) | – | 97% (29/30) |
| Answer correctness | 90% (9/10) | 100% (20/20) | 100% (5/5) | 97% (34/35) |
| Sentences verified as supported (faithfulness) | – | – | – | 58% |
| Agent self-corrected (switched tool / rewrote query) | 0% (0/10) | 0% (0/20) | 100% (5/5) | 14% (5/35) |
| Agent asked a follow-up question | – | – | – | 17% (6/35) |
| Median time per question | – | – | – | 124 s |

Answer correctness: hand-written = key fact present; Public Service Hall = embedding similarity to the official answer ≥ 0.75; unanswerable = the assistant said it has no information instead of guessing.
