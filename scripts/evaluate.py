"""Evaluation of the full agent (supervisor, tools, self-correction): routing accuracy, retrieval hit rate@4, answer correctness, faithfulness, refusals on unanswerable questions.
Run from app/: .venv\\Scripts\\python -m scripts.evaluate [--quick] [--fresh]   -> data/eval/results.md and results.json
Resumes automatically from data/eval/partial.jsonl after a crash; --fresh starts over."""
import json, pathlib, random, sys, time
import numpy as np
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from agent.core import EMB, NO_INFO, lang, warmup, _unit
from agent.graph import build

AGENT = build(InMemorySaver())

OUT = pathlib.Path("data/eval")
PARTIAL = OUT / "partial.jsonl"  # one line per finished question, so a crash or reboot never loses progress

# Hand-written: (question, topic, expected source title contains, answer must contain any of)
HAND = [
    ("Can I sublet my apartment without the landlord's permission?", "rental", "Article 549", ["consent", "permission", "not"]),
    ("Can the landlord end the lease early if I don't pay the rent?", "rental", "Article 558", ["terminate", "end", "yes"]),
    ("Must the landlord keep the flat in usable condition during the lease?", "rental", "Article 532", ["condition", "suitable", "usable"]),
    ("რას ნიშნავს ქირავნობის ხელშეკრულება?", "rental", "მუხლი 531", ["ქირ", "სარგებლობ"]),
    ("შემიძლია ბინა სხვას გავაქირავო გამქირავებლის თანხმობის გარეშე?", "rental", "მუხლი 549", ["თანხმობ", "არ"]),
    ("ვის შეუძლია საქართველოს მოქალაქეობის გამარტივებული წესით მიღება?", "immigration", "გამარტივებული წესით", ["დაქორწინ", "მოქალაქ"]),
    ("Where can a foreigner apply for a residence permit in Georgia?", "immigration", "ბინადრობის ნებართვის", ["Public Service Hall", "Justice", "House", "agency"]),
    ("რას აფინანსებს პროგრამა „აწარმოე საქართველოში“?", "grants", "აწარმოე საქართველოში", ["დაფინანს", "თანადაფინანს", "მეწარმ", "წარმო"]),
    ("რა არის GITA-ს ინოვაციური სტარტაპების აქსელერაციის პროგრამა?", "grants", "აქსელერაციის", ["სტარტაპ", "აქსელერაც"]),
    ("What is an individual entrepreneur under Georgian law?", "law", "Law on Entrepreneurs", ["individual", "entrepreneur", "natural person"]),
]
# The documents don't cover these: the right answer is "I don't have information".
UNANSWERABLE = [("What is the speed limit on Georgian highways?", "law"), ("Who won the 2018 football World Cup?", "law"),
                ("რა ღირს თბილისის მეტროში მგზავრობა?", "law"), ("What is the corporate tax rate in Estonia?", "grants"),
                ("რა ამინდი იქნება ხვალ ბათუმში?", "immigration")]


def psh_questions(n):
    """Real Public Service Hall Q&As: title = question, its text = the official answer, its title = expected source."""
    items = []
    for topic in ("law", "immigration"):
        for x in json.loads(pathlib.Path(f"data/raw/{topic}/psh.json").read_text(encoding="utf-8")):
            q = x["title"].removeprefix("Public Service Hall: ").strip()
            if q.endswith("?") and len(q) > 30:
                items.append((q, topic, x["title"], x["text"]))
    random.Random(7).shuffle(items)
    return items[:n]


def similarity(a, b):
    v = _unit(EMB.embed_documents([a, b]))
    return float(v[0] @ v[1])


def run(n_psh):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in PARTIAL.read_text(encoding="utf-8").splitlines()] if PARTIAL.exists() else []
    done = {r["question"] for r in rows}
    cases = [("hand", q, t, src, kw, None) for q, t, src, kw in HAND] + \
            [("psh", q, t, src, None, gold) for q, t, src, gold in psh_questions(n_psh)] + \
            [("unanswerable", q, t, None, None, None) for q, t in UNANSWERABLE]
    for i, (kind, q, topic, src, kw, gold) in enumerate(cases, 1):
        if q in done:
            continue
        t0 = time.time()
        cfg = {"configurable": {"thread_id": f"eval-{i}"}}
        out = AGENT.invoke({"messages": [HumanMessage(q)]}, cfg)  # the full agent: supervisor, tools, self-correction
        asked = "__interrupt__" in out
        if asked:  # the agent asked a follow-up question: answer it neutrally so the run can continue
            out = AGENT.invoke(Command(resume="general information" if lang(q) == "en" else "ზოგადი ინფორმაცია"), cfg)
        text, sources, verified = out["messages"][-1].content, out.get("sources") or [], out.get("verified") or []
        refused = text.strip() in NO_INFO.values()
        row = {"kind": kind, "question": q, "topic": topic, "routed": out["topic"], "route_ok": out["topic"] == topic,
               "hit": any(src in s["title"] for s in sources) if src else None, "asked_followup": asked,
               "tries": out.get("tries", 1), "tools": out.get("used", []), "trace": out.get("trace", []),
               "refused": refused, "answer": text, "seconds": round(time.time() - t0, 1),
               "supported": round(np.mean([v["level"] == "supported" for v in verified if v["level"] != "note"]), 2)
                            if any(v["level"] != "note" for v in verified) else None}
        if kind == "hand":
            row["correct"] = (not refused) and any(k.lower() in text.lower() for k in kw)
        elif kind == "psh":
            row["similarity"] = round(similarity(text, gold), 2)
            row["correct"] = (not refused) and row["similarity"] >= 0.75
        else:
            row["correct"] = refused
        rows.append(row)
        with PARTIAL.open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"[{i}/{len(cases)}] {kind:12} route={'ok' if row['route_ok'] else 'X':2} hit={row['hit']!s:5} "
              f"correct={row['correct']!s:5} {row['seconds']:5.1f}s  {q[:60]}", flush=True)
    return rows


def pct(xs):
    xs = [x for x in xs if x is not None]
    return f"{100 * sum(xs) / len(xs):.0f}% ({sum(xs)}/{len(xs)})" if xs else "–"


def report(rows):
    by = lambda k: [r for r in rows if r["kind"] == k]
    answered = [r for r in rows if r["kind"] != "unanswerable" and not r["refused"]]
    md = ["# Evaluation results", "", f"{len(rows)} questions, model qwen3:8b, embeddings bge-m3, top-4 retrieval.", "",
          "| Metric | Hand-written | Public Service Hall | Unanswerable | All |", "|---|---|---|---|---|",
          f"| Routing accuracy | {pct([r['route_ok'] for r in by('hand')])} | {pct([r['route_ok'] for r in by('psh')])} | – | {pct([r['route_ok'] for r in rows if r['kind'] != 'unanswerable'])} |",
          f"| Retrieval hit rate @4 | {pct([r['hit'] for r in by('hand')])} | {pct([r['hit'] for r in by('psh')])} | – | {pct([r['hit'] for r in rows])} |",
          f"| Answer correctness | {pct([r['correct'] for r in by('hand')])} | {pct([r['correct'] for r in by('psh')])} | {pct([r['correct'] for r in by('unanswerable')])} | {pct([r['correct'] for r in rows])} |",
          f"| Sentences verified as supported (faithfulness) | – | – | – | {np.mean([r['supported'] for r in answered if r['supported'] is not None]):.0%} |",
          f"| Agent self-corrected (switched tool / rewrote query) | {pct([r['tries'] > 1 for r in by('hand')])} | {pct([r['tries'] > 1 for r in by('psh')])} | {pct([r['tries'] > 1 for r in by('unanswerable')])} | {pct([r['tries'] > 1 for r in rows])} |",
          f"| Agent asked a follow-up question | – | – | – | {pct([r['asked_followup'] for r in rows])} |",
          f"| Median time per question | – | – | – | {np.median([r['seconds'] for r in rows]):.0f} s |", "",
          "Answer correctness: hand-written = key fact present; Public Service Hall = embedding similarity to the official answer ≥ 0.75; "
          "unanswerable = the assistant said it has no information instead of guessing.", ""]
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "results.md").write_text("\n".join(md), encoding="utf-8")
    (OUT / "results.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    if "--fresh" in sys.argv:
        PARTIAL.unlink(missing_ok=True)
    warmup()
    report(run(n_psh=5 if "--quick" in sys.argv else 20))
