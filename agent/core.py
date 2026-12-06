"""Shared model settings plus the fixes for speed, RAM and made-up answers. Every agent imports from here."""
import json, os, pathlib, re
import httpx
import numpy as np
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_openai import ChatOpenAI
from openai import OpenAIError
from dotenv import load_dotenv

# Speed + RAM: one small context, short answers (writing Georgian runs ~4.5 tokens/s), no "thinking", model stays loaded between questions.
APP_DIR = pathlib.Path(__file__).resolve().parent.parent
load_dotenv(APP_DIR / ".env")
LLM_PROVIDER = os.environ.get("LLM_PROVIDER", "ollama").lower()
OLLAMA = os.environ.get("OLLAMA_HOST", "http://localhost:11434")  # Docker sets http://ollama:11434
OLLAMA = OLLAMA if "://" in OLLAMA else "http://" + OLLAMA.replace("0.0.0.0", "localhost")  # Ollama itself allows "0.0.0.0:11434"


def azure_openai_base_url(endpoint):
    endpoint = endpoint.rstrip("/")
    return endpoint + "/" if endpoint.endswith("/openai/v1") else endpoint + "/openai/v1/"


def create_llm(http_client=None):
    provider = os.environ.get("LLM_PROVIDER", "ollama").lower()
    if provider == "azure_openai":
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT", "").strip()
        api_key = os.environ.get("AZURE_OPENAI_API_KEY", "")
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT", "").strip()
        if not endpoint or not api_key or not deployment:
            raise ValueError("Azure OpenAI requires AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, and AZURE_OPENAI_DEPLOYMENT.")
        timeout = min(float(os.environ.get("LLM_TIMEOUT_S", "60")), 60)
        http_client = http_client or httpx.Client(headers={"api-key": api_key}, timeout=timeout)
        return ChatOpenAI(
            model=deployment, base_url=azure_openai_base_url(endpoint), api_key=api_key,
            http_client=http_client, timeout=timeout, reasoning_effort="minimal",
        )
    if provider != "ollama":
        raise ValueError(f"Unsupported LLM_PROVIDER: {provider}")
    return ChatOllama(model="qwen3:8b", base_url=OLLAMA, num_ctx=4096, num_predict=160, temperature=0.1,
                      reasoning=False, keep_alive=1800)


def copy_llm(model, update):
    update = dict(update)
    if isinstance(model, ChatOpenAI):
        update.pop("num_predict", None)
        update.pop("repeat_penalty", None)
    return model.model_copy(update=update)


def invoke_or_none(model, *args, **kwargs):
    try:
        return model.invoke(*args, **kwargs)
    except (OpenAIError, json.JSONDecodeError):
        return None
    except AttributeError:
        if LLM_PROVIDER == "azure_openai":
            return None
        raise


LLM = create_llm()
SHORT = copy_llm(LLM, {"num_predict": 5})  # one-word replies (routing, warmup)
# Answers may be as complete as the law text allows. 900 tokens is only a safety stop (~3 min of Georgian), and
# repeat_penalty stops the small model from looping; the prompt + context (~1,300 tokens) + 900 still fit num_ctx 4096.
FULL = copy_llm(LLM, {"num_predict": 900, "repeat_penalty": 1.15})
ANSWER_LLM = {"en": FULL, "ka": FULL}
EMB = OllamaEmbeddings(model="bge-m3", base_url=OLLAMA, keep_alive=1800)

DB_DIR = pathlib.Path(__file__).resolve().parent.parent / "data" / "chroma"
TOP_K = 4           # chunks sent to the model: fewer = faster prompt processing
MIN_SCORE = 0.55     # calibrated 2026-11-25 (scripts/calibrate.py): answerable top scores >= 0.62, unanswerable <= 0.49
ROUTE_MARGIN = 0.03  # if the top two topics are closer than this, ask the LLM instead

TOPICS = {
    "law": "Georgian laws, Public Service Hall, registering a business, individual entrepreneur, taxes, ID card, passport, property registration. "
           "კანონი, იუსტიციის სახლი, ბიზნესის რეგისტრაცია, ინდივიდუალური მეწარმე, გადასახადი, პირადობის მოწმობა, პასპორტი, ქონების რეგისტრაცია",
    "grants": "Grants, funding, startup support, Enterprise Georgia, GITA, Rural Development Agency, scholarships, EU programs. "
              "გრანტი, დაფინანსება, სტარტაპი, აწარმოე საქართველოში, ინოვაციების სააგენტო, სოფლის განვითარება, სტიპენდია",
    "immigration": "Visa, residence permit, foreigners in Georgia, work permit, visa-free stay, citizenship. "
                   "ვიზა, ბინადრობის ნებართვა, უცხოელი, სამუშაო ნებართვა, უვიზო მიმოსვლა, მოქალაქეობა",
    "rental": "Renting an apartment, lease contract, landlord, tenant, deposit, rent, eviction. "
              "ბინის ქირავნობა, ქირავნობის ხელშეკრულება, გამქირავებელი, დამქირავებელი, დეპოზიტი, ქირა, გამოსახლება",
}
_topic_vecs = None

NO_INFO = {"ka": "ამის შესახებ ინფორმაცია არ მაქვს. გთხოვთ, მიმართოთ სპეციალისტს.",
           "en": "I don't have information about this in my documents. Please consult a specialist."}
INCOMPLETE = {"ka": "პასუხის გენერირება დასრულებამდე შეწყდა. გთხოვთ, სცადოთ ხელახლა.",
              "en": "The answer was cut off before completion. Please try again."}
SYSTEM = {"ka": "შენ ხარ ასისტენტი. უპასუხე მხოლოდ ქართულად და მხოლოდ მოცემული ტექსტის საფუძველზე, სრულად, მაგრამ ზედმეტი სიტყვების გარეშე. "
                "თუ ტექსტში არის ნაბიჯები, საჭირო დოკუმენტები, სად უნდა მიმართო, საფასური ან ვადები — ჩამოთვალე ისინი მოკლე სიის სახით. "
                "არ გაიმეორო ერთი და იგივე. "
                "თუ ტექსტში არის კითხვასთან დაკავშირებული ინფორმაცია, უპასუხე მისით, თუნდაც კითხვის მხოლოდ ნაწილს პასუხობდეს. "
                f"მხოლოდ თუ ტექსტში საერთოდ არაფერია შესაბამისი, თქვი ზუსტად: '{NO_INFO['ka']}'",
          "en": "You are an assistant for Georgian paperwork. Answer in English using ONLY the given text: completely, but without filler. "
                "If the text gives steps, required documents, where to apply, fees or deadlines, list them as a short list. "
                "Do not repeat yourself. "
                "If the text contains information relevant to the question, answer with it, even if it covers only part of the question. "
                f"Only if the text has nothing relevant, say exactly: '{NO_INFO['en']}'"}


def lang(text):
    return "ka" if any("Ⴀ" <= c <= "ჿ" for c in text) else "en"


def _unit(v):
    v = np.array(v)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def route(question, allow_llm=True):
    """Pick a specialist with embeddings (<1 s); only ask the LLM when two topics are too close to call."""
    global _topic_vecs
    if _topic_vecs is None:
        _topic_vecs = _unit(EMB.embed_documents(list(TOPICS.values())))
    sims = _topic_vecs @ _unit(EMB.embed_query(question))
    order = sims.argsort()[::-1]
    names = list(TOPICS)
    if not allow_llm or sims[order[0]] - sims[order[1]] >= ROUTE_MARGIN:
        return names[order[0]]
    reply = invoke_or_none(SHORT, f"Topics: {', '.join(names)}. Which ONE topic fits this question? Reply with the topic word only.\n{question}")
    if reply is None:
        return names[order[0]]
    reply = reply.content.lower()
    return next((n for n in names if n in reply), names[order[0]])


_db = None


def search(query, topic, k=TOP_K, sources=None):
    """Chroma search inside one topic, optionally only in some source URLs. Returns [(text, {title, source}, score 0..1)]."""
    global _db
    if _db is None:
        from langchain_chroma import Chroma
        _db = Chroma("docs", EMB, persist_directory=str(DB_DIR), collection_metadata={"hnsw:space": "cosine"})
    where = {"$and": [{"topic": topic}, {"source": {"$in": sources}}]} if sources else {"topic": topic}
    return [(d.page_content, d.metadata, s) for d, s in _db.similarity_search_with_relevance_scores(query, k=k, filter=where)]


# The three laws exist in official English on matsne with the same article numbers.
LAW_EN = {"სამოქალაქო კოდექსი": "Civil Code", "მეწარმეთა შესახებ კანონი": "Law on Entrepreneurs",
          "კანონი უცხოელთა სამართლებრივი მდგომარეობის შესახებ": "Law on the Legal Status of Aliens"}


LAW_KA = {v: k for k, v in LAW_EN.items()}


def same_language_hits(hits, lg):
    """Give the model each law article once, in the answer's language: Georgian Article 549 <-> official English
    Article 549. Mixed-language duplicates made the 8B model refuse questions the text clearly answered.
    Sources that exist in one language only (Service Hall, grants) stay as they are."""
    search("warmup", "law", k=1)  # makes sure the index is open
    out, seen = [], set()
    for text, meta, score in hits:
        if lg == "en":
            m = re.match(r"(.+), მუხლი (\d+)$", meta["title"])
            title = m and m.group(1) in LAW_EN and f"{LAW_EN[m.group(1)]}, Article {m.group(2)}"
        else:
            m = re.match(r"(.+), Article (\d+)$", meta["title"])
            title = m and m.group(1) in LAW_KA and f"{LAW_KA[m.group(1)]}, მუხლი {m.group(2)}"
        found = _db.get(where={"title": title}) if title else None
        if found and found["documents"]:
            for doc, md in zip(found["documents"], found["metadatas"]):
                if doc not in seen:
                    seen.add(doc); out.append((doc, md, score))
        elif text not in seen:
            seen.add(text); out.append((text, meta, score))
    return out


def english_hits(hits):
    return same_language_hits(hits, "en")


def _sentences(text):
    return [s.strip() for s in re.split(r"(?<=[.!?;:])\s+|\n+", text) if len(s.strip()) > 3]


def compress(question, hits, budget):
    """Contextual compression: keep only the sentences most similar to the question, up to `budget` characters.
    Georgian costs ~1 token per character and the CPU reads ~30 tokens/s, so this is the biggest speed win."""
    norm = lambda s: re.sub(r"\W+", " ", s).strip().lower()
    seen = {norm(m["title"].split(": ", 1)[-1]) for _, m, _ in hits}  # titles are shown once per block, so skip their repeats
    parts = []
    for i, (t, _, _) in enumerate(hits):
        for s in _sentences(t):  # title lines are already in `seen`, so they're skipped here
            if norm(s) not in seen:
                seen.add(norm(s)); parts.append((i, s))
    if budget is None or sum(len(s) for _, s in parts) <= budget:
        keep = set(range(len(parts)))
    else:
        vecs = _unit(EMB.embed_documents([question] + [s for _, s in parts]))
        keep, used = set(), 0
        for j in np.argsort(-(vecs[1:] @ vecs[0])):
            if used + len(parts[j][1]) <= budget:
                keep.add(int(j)); used += len(parts[j][1])
    blocks = []
    for i, (t, m, _) in enumerate(hits):
        kept = " ".join(s for j, (k, s) in enumerate(parts) if k == i and j in keep)
        if kept:
            blocks.append(f"[{i + 1}] {m['title']}: {kept}")
    return "\n\n".join(blocks)


BUDGET = {"ka": 1000, "en": 1800}  # context characters (~1,000 tokens): enough law text to explain how to apply, not just who


def answer(question, hits, lg=None):
    """hits = [(text, meta, score)]. Returns {text, sources, verified}. Sources come from code, never from the model.
    Inside a LangGraph node the LLM tokens still stream out through graph.stream(stream_mode="messages")."""
    lg = lg or lang(question)
    hits = [h for h in sorted(hits, key=lambda h: -h[2]) if h[2] >= MIN_SCORE][:TOP_K]
    if hits:
        hits = same_language_hits(hits, lg)[:TOP_K]
    if not hits:  # nothing relevant: answer instantly, no chance to invent facts
        return {"text": NO_INFO[lg], "sources": [], "verified": []}
    budget = None if isinstance(ANSWER_LLM[lg], ChatOpenAI) else BUDGET[lg]
    context = compress(question, hits, budget)
    if not context:  # never let the model answer from an empty context: that's where invented facts come from
        return {"text": NO_INFO[lg], "sources": [], "verified": []}
    msg = invoke_or_none(ANSWER_LLM[lg].with_config(tags=["answer"]),
                         [("system", SYSTEM[lg]), ("user", f"Text:\n{context}\n\nQuestion: {question}")])
    if msg is None:
        return {"text": NO_INFO[lg], "sources": [], "verified": []}
    text = msg.content.strip()
    finish_reason = msg.response_metadata.get("done_reason", msg.response_metadata.get("finish_reason"))
    if finish_reason == "length":  # hit the token cap: drop the half-written last sentence,
        if not text:
            return {"text": INCOMPLETE[lg], "sources": [], "verified": []}
        text = re.sub(r"[^.!?\n]*$", "", text).strip() or re.sub(r"\s+\S*$", "", text) + "…"  # or the half word if it's the only one
    if not text:
        return {"text": INCOMPLETE[lg], "sources": [], "verified": []}
    if text != NO_INFO[lg]:  # the model often tacks the refusal sentence onto a real answer: drop it there
        text = text.replace(NO_INFO[lg], "").strip() or NO_INFO[lg]
    sources = [{"n": i + 1, "title": m["title"], "url": m["source"], "quote": t, "score": round(s, 2)} for i, (t, m, s) in enumerate(hits)]
    # Embeddings compare across languages with lower scores, so an English answer checked only against Georgian text
    # would look "unconfirmed" even when right: check only same-language pairs, otherwise show no check at all.
    same = [s for s in sources if lang(s["quote"]) == lg]
    return {"text": text, "sources": sources, "verified": verify(text, same) if same else []}


CAVEAT = re.compile(r"don't have information|not (specified|mentioned|provided) in|consult a specialist|ინფორმაცია არ მაქვს|სპეციალისტს|არ არის მითითებული", re.I)
SUPPORTED, PARTLY = 0.70, 0.60  # from tests: true sentences 0.73-0.88, invented 0.51-0.54; recheck in evaluation


def verify(text, sources):
    """Feature A: score every answer sentence against the cited passages with embeddings (no LLM call).
    Returns [{sentence, score, source (n of best passage), level: supported|partly|unsupported|note}]."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?։])\s+|\n+", text) if len(s.strip()) > 3]
    if not sentences or not sources:
        return [{"sentence": s, "score": 0.0, "source": None, "level": "unsupported"} for s in sentences]
    vecs = _unit(EMB.embed_documents(sentences + [s["quote"] for s in sources]))
    sims = vecs[:len(sentences)] @ vecs[len(sentences):].T
    out = []
    for s, row in zip(sentences, sims):
        if CAVEAT.search(s):  # "I don't have information about X" is an honest gap, not a claim to check
            out.append({"sentence": s, "score": None, "source": None, "level": "note"}); continue
        best = int(row.argmax())
        level = "supported" if row[best] >= SUPPORTED else "partly" if row[best] >= PARTLY else "unsupported"
        out.append({"sentence": s, "score": round(float(row[best]), 2), "source": sources[best]["n"], "level": level})
    return out


def warmup():
    """Load both models into RAM at server start so the first real question isn't slow."""
    EMB.embed_query("warmup")
    invoke_or_none(SHORT, "hi")
