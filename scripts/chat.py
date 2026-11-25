"""Terminal chat with the full graph. Run from app/: .venv\\Scripts\\python -m scripts.chat [thread-id]
Same thread-id later = the conversation continues (SQLite memory)."""
import sys, sqlite3
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from agent.core import warmup
from agent.graph import build

graph = build(SqliteSaver(sqlite3.connect("data/memory.sqlite", check_same_thread=False)))
config = {"configurable": {"thread_id": sys.argv[1] if len(sys.argv) > 1 else "cli"}}


def run(payload):
    """Stream answer tokens; return the follow-up question if the graph paused, else None."""
    for mode, data in graph.stream(payload, config, stream_mode=["messages", "updates"]):
        if mode == "messages" and "answer" in data[1].get("tags", []):
            print(data[0].content, end="", flush=True)
        elif mode == "updates" and "__interrupt__" in data:
            return data["__interrupt__"][0].value
        elif mode == "updates" and "supervisor" in data:
            print(f"[{data['supervisor']['topic']}] ", end="", flush=True)
    values = graph.get_state(config).values
    print("\n" + "\n".join(f"  [{s['n']}] {s['title']} ({s['score']}) {s['url']}" for s in values.get("sources") or []))
    print("  agent steps: " + " | ".join(values.get("trace") or []))


if __name__ == "__main__":
    warmup()
    print("Gzamkvlevi: type a question (empty line = quit)")
    while q := input("\n> ").strip():
        ask = run({"messages": [HumanMessage(q)]})
        while ask:  # human in the loop: answer the follow-up question, then the graph resumes
            ask = run(Command(resume=input(f"? {ask}\n> ")))
