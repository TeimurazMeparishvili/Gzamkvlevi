"""End-to-end scenarios on real data: all agents, human in the loop, memory, navigator, lease report.
Run from app/: .venv\\Scripts\\python -m scripts.demo_run   -> data/eval/demo_transcript.md + demo_report.html"""
import pathlib, sqlite3, time
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from agent.core import warmup
from agent.graph import build, build_navigator
from agent.lease import report_html, scan

OUT = pathlib.Path("data/eval"); OUT.mkdir(parents=True, exist_ok=True)
DB = OUT / "demo_memory.sqlite"
DB.unlink(missing_ok=True)
log = []


def say(*lines):
    for line in lines:
        print(line, flush=True)
        log.append(line)


def chat(graph, thread, question, auto_reply=None, contract=None):
    """One user turn; answers a follow-up question with auto_reply if the graph pauses."""
    config = {"configurable": {"thread_id": thread}}
    payload = {"messages": [HumanMessage(question)], **({"contract": contract} if contract else {})}
    t = time.time()
    say(f"\n**User:** {question}")
    out = graph.invoke(payload, config)
    if "__interrupt__" in out:
        ask = out["__interrupt__"][0].value
        say(f"**Assistant asks (human in the loop):** {ask}", f"**User:** {auto_reply}")
        out = graph.invoke(Command(resume=auto_reply), config)
    say(f"**Assistant** [{out.get('topic')}, {time.time() - t:.0f}s]: {out['messages'][-1].content}")
    for s in out.get("sources") or []:
        say(f"  - [{s['n']}] {s['title']} (score {s['score']})")
    marks = {"supported": "✅", "partly": "🟡", "unsupported": "❌"}
    if out.get("verified"):
        say("  Verification: " + " ".join(f"{marks[v['level']]}{v['score']}" for v in out["verified"]))
    return out


warmup()
with SqliteSaver.from_conn_string(str(DB)) as saver:
    g = build(saver)
    say("# Demo transcript", "", "## 1. Law & public services")
    chat(g, "t1", "რა დოკუმენტებია საჭირო სრულწლოვანი პირის სამგზავრო პასპორტის მისაღებად?")
    say("", "## 2. Immigration + human in the loop + memory follow-up")
    chat(g, "t2", "How do I get a residence permit in Georgia?", auto_reply="For work, I got a job offer in Tbilisi.")
    chat(g, "t2", "How long is it valid?")
    say("", "## 3. Grants")
    chat(g, "t3", "რა დაფინანსება არსებობს ტექნოლოგიური სტარტაპებისთვის?")
    say("", "## 4. Rental contract checker (tool calling)")
    lease = pathlib.Path("tests/sample_lease.txt").read_text(encoding="utf-8")
    out = chat(g, "t4", "Please check my lease contract for risky clauses.", contract=lease)
    say(f"  Flags found: {len(out.get('flags') or [])}")
    say("", "## 5. Question the documents don't cover")
    chat(g, "t5", "What is the speed limit on Georgian highways?")

with SqliteSaver.from_conn_string(str(DB)) as saver:  # a fresh graph object = like restarting the server
    n = len(build(saver).get_state({"configurable": {"thread_id": "t2"}}).values["messages"])
    say("", "## 6. Memory after restart", f"Thread t2 reloaded from SQLite with {n} messages.")

say("", "## 7. Life-situation navigator")
situation = "I'm a foreigner moving to Tbilisi, I want to open an IT company and rent a flat"
say(f"**User:** {situation}")
t = time.time()
nav = build_navigator().invoke({"situation": situation, "sections": []})
for sec in nav["sections"]:
    say(f"\n### {sec['topic']} — {sec['query']}", sec["text"], *[f"  - [{s['n']}] {s['title']}" for s in sec["sources"]])
say(f"\n(navigator total {time.time() - t:.0f}s, {len(nav['sections'])} sections)")

flags = scan(lease)
(OUT / "demo_report.html").write_text(report_html(flags, "ka"), encoding="utf-8")
say("", "## 8. Lease risk report", f"{len(flags)} risky clauses -> data/eval/demo_report.html")
(OUT / "demo_transcript.md").write_text("\n".join(log), encoding="utf-8")
