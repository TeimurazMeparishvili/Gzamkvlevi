"""Print top search scores for answerable vs unanswerable questions, to pick MIN_SCORE. Run: .venv\\Scripts\\python -m scripts.calibrate"""
from scripts.evaluate import HAND, UNANSWERABLE, psh_questions
from agent.core import search

good = [(q, t) for q, t, *_ in HAND] + [(q, t) for q, t, *_ in psh_questions(10)]
for label, qs in (("ANSWERABLE", good), ("UNANSWERABLE", UNANSWERABLE)):
    print(label)
    for q, t in qs:
        hits = search(q, t)
        print(f"  {hits[0][2]:.3f}  {t:11} {q[:55]:55} -> {hits[0][1]['title'][:50]}")
