"""FastAPI website. Run from app/:  .venv\\Scripts\\python -m uvicorn web.main:app --port 8000   then open http://localhost:8000"""
import json, logging, os, pathlib, sqlite3, threading, time
from fastapi import FastAPI, File, Request, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response, StreamingResponse
from fastapi.staticfiles import StaticFiles
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.types import Command
from pydantic import BaseModel
from agent.calendar import to_ics
from agent.core import DB_DIR, OLLAMA, answer, english_hits, warmup
from agent.graph import build, build_navigator, is_followup
from agent.lease import read_contract, report_html, scan

APP_DIR = pathlib.Path(__file__).resolve().parent.parent
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                    handlers=[logging.FileHandler(APP_DIR / "data" / "app.log", encoding="utf-8"), logging.StreamHandler()])
log = logging.getLogger("gzamkvlevi")

MEMORY_DB = pathlib.Path(os.environ.get("MEMORY_DB", APP_DIR / "data" / "memory.sqlite"))  # Docker: a volume
MEMORY_DB.parent.mkdir(parents=True, exist_ok=True)
AGENT = build(SqliteSaver(sqlite3.connect(MEMORY_DB, check_same_thread=False)))
NAVIGATOR = build_navigator()
app = FastAPI(title="Gzamkvlevi")
threading.Thread(target=warmup, daemon=True).start()  # load the models while the page opens


class Ask(BaseModel):
    thread: str
    message: str = ""
    reply: str | None = None      # answer to the agent's follow-up question (resumes the paused graph)
    contract: str | None = None   # lease text, for the rental agent


def event(kind, **data):
    return f"data: {json.dumps({'type': kind, **data}, ensure_ascii=False)}\n\n"


CANCEL = set()  # threads whose user pressed Stop


class Stopped(Exception):
    pass


class StopOnRequest(BaseCallbackHandler):
    """Raises inside the model's token stream when the user presses Stop: the Ollama connection closes and generation
    ends at once, so a long answer can't keep the single model busy (and block the next question)."""
    raise_error = True

    def __init__(self, thread):
        self.thread = thread

    def on_llm_new_token(self, token, **kwargs):
        if self.thread in CANCEL:
            raise Stopped()


class Thread(BaseModel):
    thread: str


@app.post("/api/stop")
def stop(req: Thread):
    CANCEL.add(req.thread)
    return {"ok": True}


@app.post("/api/chat")
def chat(req: Ask):
    """Server-sent events: step (agent trace), token (answer text), ask (follow-up question), done (sources etc.), stopped."""
    CANCEL.discard(req.thread)
    config = {"configurable": {"thread_id": req.thread}, "callbacks": [StopOnRequest(req.thread)]}
    if req.reply is not None:
        payload = Command(resume=req.reply)
    else:
        payload = {"messages": [HumanMessage(req.message)], **({"contract": req.contract} if req.contract else {})}

    def stream():
        t, shown = time.time(), 0
        try:
            for mode, data in AGENT.stream(payload, config, stream_mode=["messages", "updates"]):
                if mode == "messages" and "answer" in data[1].get("tags", []) and data[0].content:
                    yield event("token", text=data[0].content)
                elif mode == "updates":
                    if "__interrupt__" in data:
                        yield event("ask", text=data["__interrupt__"][0].value)
                        return
                    for update in data.values():
                        trace = (update or {}).get("trace") or []
                        for step in trace[shown:]:
                            yield event("step", text=step)
                        shown = max(shown, len(trace))
            v = AGENT.get_state(config).values
            yield event("done", answer=v["messages"][-1].content, topic=v.get("topic"), sources=v.get("sources") or [],
                        verified=v.get("verified") or [], flags=v.get("flags") or [])
            log.info("chat thread=%s topic=%s %.1fs", req.thread, v.get("topic"), time.time() - t)
        except Exception as e:  # never leave the page hanging: tell it what went wrong
            if req.thread in CANCEL:
                log.info("chat thread=%s stopped by the user after %.1fs", req.thread, time.time() - t)
                yield event("stopped")
            else:
                log.exception("chat failed")
                yield event("error", text=str(e))
        finally:
            CANCEL.discard(req.thread)

    return StreamingResponse(stream(), media_type="text/event-stream")


@app.post("/api/answer_en")
def answer_en(req: Thread):
    """Re-answer the thread's last question in English from the SAME law passages (no new search). The 8B model writes
    Georgian slowly and clumsily; its English from the same Georgian sources is clearer and ~4x faster."""
    v = AGENT.get_state({"configurable": {"thread_id": req.thread}}).values
    if not v.get("hits"):
        return {"error": "nothing to translate"}
    q = v.get("question") or ""
    previous = [m.content for m in v["messages"][:-2] if isinstance(m, HumanMessage)]
    if previous and is_followup(q):
        q = f"Previous question: {previous[-1]}\n{q}"
    t = time.time()
    result = answer(q, english_hits(v["hits"]), "en")
    log.info("english answer thread=%s %.1fs", req.thread, time.time() - t)
    return result


class Situation(BaseModel):
    situation: str


@app.post("/api/navigator")
def navigator(req: Situation):
    """Streams one checklist section per specialist as each finishes."""
    def stream():
        try:
            for update in NAVIGATOR.stream({"situation": req.situation, "sections": []}, stream_mode="updates"):
                for sec in (update.get("step") or {}).get("sections", []):
                    yield event("section", **sec)
            yield event("done")
        except Exception as e:
            log.exception("navigator failed")
            yield event("error", text=str(e))
    return StreamingResponse(stream(), media_type="text/event-stream")


class Sections(BaseModel):
    sections: list
    lang: str = "en"


@app.post("/api/calendar")
def calendar(req: Sections):
    return Response(to_ics(req.sections, req.lang), media_type="text/calendar",
                    headers={"Content-Disposition": 'attachment; filename="gzamkvlevi-plan.ics"'})


@app.post("/api/lease/upload")
async def upload(file: UploadFile = File(...)):
    data = await file.read()
    if len(data) > 5_000_000:
        return {"error": "file too large (max 5 MB)"}
    text = read_contract(data, file.filename or "")
    return {"text": text, "chars": len(text)}


class Lease(BaseModel):
    contract: str
    lang: str = "ka"


@app.post("/api/lease/report")
def lease_report(req: Lease):
    return HTMLResponse(report_html(scan(req.contract), req.lang),
                        headers={"Content-Disposition": 'attachment; filename="lease-risk-report.html"'})


@app.get("/api/changes")
def changes():
    """Feature D on the page: when the sources were last refreshed and what changed."""
    log_file = APP_DIR / "data" / "changes.json"
    raw = list((APP_DIR / "data" / "raw").glob("*/*.json"))
    return {"checked": max((f.stat().st_mtime for f in raw), default=0),
            "changes": json.loads(log_file.read_text(encoding="utf-8"))[:5] if log_file.exists() else []}


@app.get("/health")
def health():
    """For monitoring and Docker: is the model server up and is the document index there?"""
    import chromadb, urllib.request
    try:
        version = json.load(urllib.request.urlopen(f"{OLLAMA}/api/version", timeout=3))["version"]
    except Exception:
        version = None
    chunks = chromadb.PersistentClient(str(DB_DIR)).get_collection("docs").count()
    ok = bool(version) and chunks > 0
    return Response(json.dumps({"ok": ok, "ollama": version, "chunks": chunks}), status_code=200 if ok else 503, media_type="application/json")


STATIC = APP_DIR / "web" / "static"
app.mount("/assets", StaticFiles(directory=STATIC / "assets"), name="assets")  # the design kit (system.css, fragments, moments)


@app.get("/")
def index():
    return FileResponse(STATIC / "index.html")


@app.get("/app")
def app_page():
    return FileResponse(STATIC / "app.html")


@app.get("/favicon.svg")
@app.get("/share.jpg")
def page_file(request: Request):
    return FileResponse(STATIC / request.url.path.lstrip("/"))  # the tab icon and the link-preview picture
