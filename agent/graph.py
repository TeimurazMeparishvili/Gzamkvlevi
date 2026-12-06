"""LangGraph multi-agent system.
supervisor -> clarify (human in the loop) -> act (the specialist's LLM picks a tool) -> grade -> [rewrite -> act]* -> [handoff] -> respond
Each specialist = the same agent loop with its own tools. Memory via the SQLite checkpointer. Navigator = map-reduce planner."""
import operator, re
from typing import Annotated, TypedDict
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.types import Send, interrupt
from agent.core import LLM, answer, copy_llm, invoke_or_none, lang, route, search
from agent.lease import scan

SPECIALISTS = ["law", "grants", "immigration", "rental"]
GOOD = 0.58        # best search score that counts as "found it" (correct answers came from 0.59-0.62+ in tests)
MAX_TRIES = 3      # 1 search + up to 2 self-corrections: retry 1 = Georgian legal wording, retry 2 = a different tool
PICKER = copy_llm(LLM, {"num_predict": 60})   # tool choice / query rewrite: short outputs only


class State(TypedDict):
    messages: Annotated[list[BaseMessage], add_messages]  # the whole conversation (saved by the checkpointer)
    topic: str
    question: str      # user question + their answer to a follow-up question
    query: str         # current search query (the agent rewrites it when results are weak)
    tool: str          # last tool the agent chose
    used: list         # tools tried this turn (the second retry switches to an unused one)
    tries: int
    hits: list         # everything found so far this turn: [(text, meta, score)]
    contract: str      # lease text uploaded on the website (rental agent)
    flags: list        # feature C: risky lease clauses
    sources: list      # sources of the last answer, for the website
    verified: list     # feature A: each answer sentence with its support score
    trace: list        # what the agent did this turn, shown on the website


# ---------- tools: each specialist has its own; every tool takes one search query ----------
PSH = ["https://psh.gov.ge/"]
MATSNE = lambda i: [f"https://matsne.gov.ge/ka/document/view/{i}", f"https://matsne.gov.ge/en/document/view/{i}"]
PROGRAMS = {  # business type keywords -> official program documents
    r"აგრო|agro|farm|ფერმ|სოფლ|მეურნ|ვენახ|vineyard|ღვინ|wine": MATSNE(6906141),
    r"startup|სტარტაპ|tech|ტექნოლ|ინოვაც|innov|IT\b|AI\b|software|პროგრამ": MATSNE(6461044) + MATSNE(4075799),
    r"წარმო|manufact|product|ტურიზ|touris|hotel|სასტუმრ|მრეწველ|industr": MATSNE(2362780),
}
RESIDENCE = {  # purpose keywords -> wording the Law on Aliens uses
    r"სამუშ|მუშაობ|work|job|employ": "სამუშაო ბინადრობის ნებართვა / work residence permit",
    r"სწავლ|stud|university|უნივერსიტ": "სასწავლო ბინადრობის ნებართვა / study residence permit",
    r"ოჯახ|famil|marri|ცოლ|ქმარ|spouse": "ოჯახის გაერთიანების მიზნით ბინადრობის ნებართვა / family reunification residence permit",
    r"ინვესტ|invest|ბიზნეს|business": "საინვესტიციო ბინადრობის ნებართვა / investment residence permit",
    r"უძრავ|property|real estate|ბინა|apartment": "უძრავი ქონების საკუთრების საფუძველზე ბინადრობის ნებართვა / residence permit for property owners",
}


def match_programs(q, s):
    urls = next((u for pat, u in PROGRAMS.items() if re.search(pat, f"{q} {s['question']}", re.I)), None)
    return search(q, "grants", sources=urls), []


def residence_options(q, s):
    extra = " ".join(v for pat, v in RESIDENCE.items() if re.search(pat, f"{q} {s['question']}", re.I))
    return search(f"{q} {extra}", "immigration", sources=MATSNE(2278806) + PSH), []


def check_clauses(q, s):
    flags = scan(s.get("contract") or "")
    return [(a["quote"], {"title": a["title"], "source": a["url"]}, a["score"]) for f in flags for a in f["articles"]], flags


# topic -> {tool name: (description for the LLM, function(query, state) -> (hits, flags))}; first tool = fallback
TOOLS = {
    "law": {
        "search_service_hall": ("Public Service Hall rules: passports, ID cards, civil registry, property registration, fees and deadlines.",
                                lambda q, s: (search(q, "law", sources=PSH), [])),
        "search_entrepreneurs_law": ("Law on Entrepreneurs: company forms (IE, LLC, JSC), founding, registration, management.",
                                     lambda q, s: (search(q, "law", sources=MATSNE(5230186)), [])),
    },
    "immigration": {
        "check_residence_options": ("Residence permit types and requirements for a given purpose (work, study, family, investment, property).", residence_options),
        "search_aliens_law": ("Law on the Legal Status of Aliens: entry, stay, visas, permits, obligations of foreigners.",
                              lambda q, s: (search(q, "immigration", sources=MATSNE(2278806)), [])),
        "search_service_hall": ("Public Service Hall procedures for foreigners: residence cards, citizenship, applications.",
                                lambda q, s: (search(q, "immigration", sources=PSH), [])),
    },
    "grants": {
        "match_programs": ("Find the state funding programs that fit the user's type of business and read their rules.", match_programs),
        "search_grant_documents": ("Search all grant and funding documents (Produce in Georgia, agro co-financing, GITA).",
                                   lambda q, s: (search(q, "grants"), [])),
    },
    "rental": {
        "search_civil_code": ("Civil Code lease articles 531-580: rights and duties of landlord and tenant, rent, deposit, termination.",
                              lambda q, s: (search(q, "rental"), [])),
        "check_clauses": ("Scan the user's uploaded lease contract for risky clauses. Use only if a contract is uploaded.", check_clauses),
    },
}
SCHEMAS = {t: [{"type": "function", "function": {"name": n, "description": d, "parameters": {
    "type": "object", "properties": {"query": {"type": "string", "description": "search query"}}, "required": ["query"]}}}
    for n, (d, _) in tools.items()] for t, tools in TOOLS.items()}


# ---------- human in the loop ----------
# (topic: (question is about..., the detail we need, follow-up question ka / en))
CLARIFY = {
    "immigration": (r"ბინადრ|residen|permit|ნებართვ",
                    r"სამუშ|მუშაობ|work|job|employ|სწავლ|stud|ოჯახ|famil|marri|ცოლ|ქმარ|ინვესტ|invest|ბიზნეს|business|უძრავ|property|real estate|პენსი|retire",
                    "რის საფუძველზე გსურთ ბინადრობა: სამუშაო, სწავლა, ოჯახი, ინვესტიცია თუ უძრავი ქონება?",
                    "On what basis do you want to live in Georgia: work, study, family, investment or property?"),
    "grants": (r"გრანტ|grant|დაფინანს|fund|დახმარებ|support",
               r"აგრო|agro|farm|ფერმ|სოფლ|მეურნ|startup|სტარტაპ|tech|ტექნოლ|ინოვაც|innov|წარმო|manufact|product|ტურიზ|touris|hotel|სასტუმრ|IT\b",
               "რა სახის ბიზნესია: სოფლის მეურნეობა, ტექნოლოგიური სტარტაპი, წარმოება თუ ტურიზმი?",
               "What kind of business is it: agriculture, a tech startup, manufacturing or tourism?"),
    "law": (r"რეგისტრაც|დავარეგისტრ|გავხსნა|დავაფუძნ|register|open a (company|business)|start a (company|business)|set up",
            r"ინდივიდუალ|individual|ი/მ|\bIE\b|შპს|LLC|limited|სააქციო|joint.stock|კოოპერატ|cooperative|მეწარმე",
            "რომელი ფორმით: ინდივიდუალური მეწარმე (ი/მ) თუ შეზღუდული პასუხისმგებლობის საზოგადოება (შპს)?",
            "Which form: individual entrepreneur (IE) or limited liability company (LLC)?"),
}


# ---------- nodes ----------
FOLLOWUP_START = re.compile(r"^\s*(and|also|what about|how about|but|so|და|ხოლო|ან|მაგრამ|ასევე|ესე იგი)(?=[\s,])", re.I)  # whole word only: "ან" must not match "ანგარიში"


REFERS_BACK = re.compile(r"\b(it|its|this|that|these|those|they|them|there)\b|(?:^|\s)(ის|ეს|ამის|იმის|მისი|მას|ამას|იქ|ასეთი?)(?=[\s,?.!]|$)", re.I)


def is_followup(q):
    """A follow-up refers back to the conversation: it starts with 'and/also/what about' or says 'it/this/ეს/ის'.
    Being short is NOT enough: 'ბინის ქირაობა' after a residence question is a new topic, not a follow-up."""
    return bool(FOLLOWUP_START.match(q) or REFERS_BACK.search(q))


def supervisor(state: State):
    q = state["messages"][-1].content
    earlier = any(isinstance(m, HumanMessage) for m in state["messages"][:-1])
    if earlier and state.get("topic") and is_followup(q):
        # a short follow-up ("And does a family member count?") stays with the previous specialist;
        # routed alone, "family member" would pull it to immigration
        topic, how = state["topic"], "follow-up → stays with the"
    else:
        topic, how = route(q), "supervisor →"
    return {"topic": topic, "tries": 0, "hits": [], "flags": [], "tool": "", "used": [], "trace": [f"{how} {topic} agent"]}


def clarify(state: State):
    """Ask the user a follow-up question when the answer depends on a detail they didn't give (pauses the graph)."""
    q, topic, lg = state["messages"][-1].content, state["topic"], lang(state["messages"][-1].content)
    rule, contract, trace = CLARIFY.get(topic), state.get("contract") or "", list(state["trace"])
    if rule and re.search(rule[0], q, re.I) and not re.search(rule[1], q, re.I):
        reply = interrupt(rule[2] if lg == "ka" else rule[3])
        q, trace = f"{q}\n{reply}", trace + [f"asked the user: {reply}"]
    if topic == "rental" and not contract and re.search(r"შეამოწმ|check|review|გადახედ", q, re.I):
        contract = interrupt("ჩასვით ან ატვირთეთ ქირავნობის ხელშეკრულების ტექსტი." if lg == "ka"
                             else "Please paste or upload the text of your lease contract.")
        trace.append("asked the user for the lease text")
    # short follow-ups ("and how long is it valid?") keep the previous question as search context
    previous = [m.content for m in state["messages"][:-1] if isinstance(m, HumanMessage)]
    query = f"{previous[-1]} {q}" if previous and is_followup(q) else q
    return {"question": q, "query": query, "contract": contract, "trace": trace}


def act(state: State):
    """The specialist's LLM picks one of its tools; after a rewrite it reuses the same tool with the new query."""
    topic, tools, query = state["topic"], TOOLS[state["topic"]], state["query"]
    if state["tries"] == 1:
        usable = [n for n in tools if n != "check_clauses" or state.get("contract")]  # no lease uploaded: nothing to scan
        name = next((n for n in usable if n not in state["used"]), state["tool"])  # retry 1: switch to another tool
    elif state["tries"] >= 2:
        name = state["tool"]  # retry 2: keep the tool, use the rewritten query
    else:
        has_contract = topic == "rental" and bool(state.get("contract"))
        prompt = (f"You are the {topic} specialist. Choose ONE tool and give it a short search query.\n"
                  f"User question: {state['question']}" + ("\nA lease contract is uploaded." if has_contract else ""))
        reply = invoke_or_none(PICKER.bind_tools(SCHEMAS[topic]), prompt)
        calls = reply.tool_calls if reply else []
        call = next((c for c in calls if c["name"] in tools), None)
        name = call["name"] if call else next(iter(tools))  # small local models sometimes skip tools: use the default
        # The LLM only picks the tool; we search with the user's own words. In evaluation the 8B model sometimes copied
        # the tool description as its "query", which matched generic articles with a high score and skipped self-correction.
        if has_contract and name != "check_clauses" and re.search(r"შეამოწმ|check|review|risk|სარისკო", state["question"], re.I):
            name = "check_clauses"  # a "check my lease" request always runs the clause scan
    found, flags = tools[name][1](query, state)
    if query != state["question"] and name != "check_clauses":
        # the query carries the previous question as context (short follow-up); also search the question alone,
        # so a short NEW question ("Can I sublet my flat?") isn't diluted by an unrelated earlier one
        found += tools[name][1](state["question"], state)[0]
    best = max((h[2] for h in found), default=0)
    merged = {h[0]: h for h in state["hits"] + found}  # same chunk found twice -> keep once
    return {"tool": name, "used": state["used"] + [name], "query": query, "tries": state["tries"] + 1, "hits": list(merged.values()),
            "flags": state["flags"] + flags, "trace": state["trace"] + [f"{name}(\"{query[:60]}\") → best match {best:.2f}"]}


CLEARLY_BETTER = 0.08  # another agent's documents must beat ours by this much to take the question over


def better_topic(state: State):
    """Cross-check after the first search: does another specialist's documents match the question clearly better?
    In evaluation, vague questions sent to the wrong agent found mediocre matches there (0.64) while the right
    documents scored 0.78-0.81, so 'found something' alone was not enough to keep the question."""
    best = max((h[2] for h in state["hits"]), default=0)
    others = {t: search(state["question"], t, k=1) for t in SPECIALISTS if t != state["topic"]}
    topic, hit = max(((t, h[0]) for t, h in others.items() if h), key=lambda x: x[1][2], default=(None, None))
    return topic if hit and hit[2] >= best + CLEARLY_BETTER and hit[2] >= GOOD else None


def grade(state: State):
    best = max((h[2] for h in state["hits"]), default=0)
    if state["flags"]:
        return "respond"
    if state["tries"] == 1 and better_topic(state):
        return "handoff"
    if best >= GOOD:
        return "respond"
    return "rewrite" if state["tries"] < MAX_TRIES else "handoff"


def handoff(state: State):
    """The specialist found nothing even after self-correcting: ask the other agents' documents before giving up.
    Fixes vague questions the supervisor sent to the wrong specialist (4 of 7 misses in the evaluation)."""
    q = state["question"]
    best_topic, best_hits = None, []
    for topic in SPECIALISTS:
        if topic == state["topic"]:
            continue
        found = search(q, topic)
        if found and found[0][2] > (best_hits[0][2] if best_hits else 0):
            best_topic, best_hits = topic, found
    own = max((h[2] for h in state["hits"]), default=0)
    if best_hits and best_hits[0][2] >= GOOD and best_hits[0][2] > own:
        why = "nothing in my documents" if own < GOOD else "another agent's documents match better"
        return {"topic": best_topic, "hits": best_hits,
                "trace": state["trace"] + [f"{why} → handed off to the {best_topic} agent (best match {best_hits[0][2]:.2f})"]}
    return {"trace": state["trace"] + ["checked the other agents too → nothing reliable"]}


def rewrite(state: State):
    """Self-correction: results were weak. Retry 1: act() switches to another tool with the user's own words.
    Retry 2: rewrite the query in formal English legal terms (the 8B model writes poor Georgian; bge-m3 matches across languages)."""
    if state["tries"] == 1:
        return {"query": state["question"], "trace": state["trace"] + ["weak results → switching to a different tool"]}
    reply = invoke_or_none(PICKER,
        "Rewrite this question as a short search query in formal legal terms, the way a law or a government service page "
        f"would phrase it. Reply with the query only.\nQuestion: {state['question']}")
    new = reply.content.strip().strip('"') if reply else ""
    return {"query": new or state["question"], "trace": state["trace"] + [f"still weak → rewrote query in legal terms: \"{new[:60]}\""]}


def respond(state: State):
    q, lg, flags = state["question"], lang(state["question"]), state["flags"]
    if flags:  # the findings are already exact: write them out directly (faster, and the model can't drop them)
        i = 0 if lg == "ka" else 1
        head = (f"ხელშეკრულებაში {len(flags)} სარისკო პუნქტი ვიპოვე:", f"I found {len(flags)} risky clauses in your lease:")[i]
        text = "\n".join([head] + [f"{n}. „{f['clause']}“ — {f['why'][i]} {('ჰკითხეთ გამქირავებელს:', 'Ask the landlord:')[i]} {f['ask'][i]}"
                                   for n, f in enumerate(flags, 1)])
        arts = {a["title"]: a for f in flags for a in f["articles"]}.values()
        result = {"text": text, "verified": [],
                  "sources": [{"n": n, "title": a["title"], "url": a["url"], "quote": a["quote"], "score": round(a["score"], 2)} for n, a in enumerate(arts, 1)]}
    else:
        previous = [m.content for m in state["messages"][:-1] if isinstance(m, HumanMessage)]
        if previous and is_followup(q):  # "And does a family member count?" means nothing without the earlier question
            q = f"{'წინა კითხვა' if lg == 'ka' else 'Previous question'}: {previous[-1]}\n{q}"
        result = answer(q, state["hits"], lg)
    return {"messages": [AIMessage(result["text"])], "sources": result["sources"], "verified": result["verified"],
            "trace": state["trace"] + ["answered" if result["sources"] or flags else "no reliable source → said so"]}


def build(checkpointer=None):
    g = StateGraph(State)
    for name, fn in [("supervisor", supervisor), ("clarify", clarify), ("act", act), ("rewrite", rewrite),
                     ("handoff", handoff), ("respond", respond)]:
        g.add_node(name, fn)
    g.add_edge(START, "supervisor")
    g.add_edge("supervisor", "clarify")
    g.add_edge("clarify", "act")
    g.add_conditional_edges("act", grade, ["respond", "rewrite", "handoff"])
    g.add_edge("rewrite", "act")
    g.add_edge("handoff", "respond")
    g.add_edge("respond", END)
    return g.compile(checkpointer=checkpointer)


# ---------- Feature B: life-situation navigator (map-reduce with Send, like the course's 8_map_reduce.py) ----------
class NavState(TypedDict):
    situation: str
    sections: Annotated[list, operator.add]  # each parallel step appends its checklist section


CHECKLIST = {"ka": "ჩამოთვალე ტექსტიდან ყველაზე მნიშვნელოვანი პუნქტები მოკლე სიის სახით (ნაბიჯები, დოკუმენტები, უფლებები, მოვალეობები, საფასური ან ვადები — რასაც ტექსტი შეიცავს).",
             "en": "List the most important points from the text as a short checklist (steps, documents, rights, obligations, fees or deadlines: whatever the text contains)."}

# Query expansion: a situation fragment like "rent a flat" is too vague to match legal wording, so each topic adds its core question.
EXPAND = {
    "immigration": ("როგორ მიიღოს უცხოელმა ბინადრობის ნებართვა საქართველოში და რა დოკუმენტებია საჭირო?",
                    "How can a foreigner get a residence permit in Georgia and which documents are needed?"),
    "law": ("როგორ დავარეგისტრირო მეწარმე ან კომპანია, რა დოკუმენტები და საფასურია საჭირო?",
            "How do I register an entrepreneur or a company in Georgia, and which documents and fees are needed?"),
    "rental": ("რა უფლება-მოვალეობები აქვთ გამქირავებელს და დამქირავებელს ქირავნობის ხელშეკრულებით?",
               "What are the rights and obligations of the landlord and the tenant under a rental contract?"),
    "grants": ("რა სახელმწიფო გრანტები და დაფინანსების პროგრამები არსებობს და ვის შეუძლია მიმართვა?",
               "Which state grant and funding programs exist, and who can apply?"),
}


def plan(state: NavState):
    """Split the situation into parts and send each part to its specialist; parts with the same topic are merged."""
    parts = [p.strip() for p in re.split(r"[,;.!?]|\s(?:and|და|ასევე|also)\s", state["situation"]) if len(p.split()) >= 2]
    by_topic = {}
    for p in parts or [state["situation"]]:
        by_topic.setdefault(route(p, allow_llm=False), []).append(p)
    lg = lang(state["situation"])
    return [Send("step", {"topic": t, "query": ". ".join(ps), "lang": lg}) for t, ps in by_topic.items()]


def step(task: dict):
    lg = task["lang"]
    query = f"{EXPAND[task['topic']][0 if lg == 'ka' else 1]} {task['query']}"
    result = answer(f"{query} {CHECKLIST[lg]}", search(query, task["topic"]), lg)
    return {"sections": [{"topic": task["topic"], "query": task["query"], **result}]}


def build_navigator():
    g = StateGraph(NavState)
    g.add_node("step", step)
    g.add_conditional_edges(START, plan, ["step"])
    g.add_edge("step", END)
    return g.compile()
