"""End-to-end tests with the real local models. Skipped automatically when Ollama is not running."""
import json, urllib.request
import pytest


def ollama_up():
    try:
        return bool(json.load(urllib.request.urlopen("http://localhost:11434/api/version", timeout=2)))
    except Exception:
        return False


pytestmark = [pytest.mark.integration, pytest.mark.skipif(not ollama_up(), reason="Ollama is not running")]


@pytest.mark.parametrize("q,topic", [
    ("როგორ დავარეგისტრირო ინდივიდუალური მეწარმე?", "law"), ("How do I get a residence permit in Georgia?", "immigration"),
    ("რა გრანტები არსებობს სტარტაპებისთვის?", "grants"), ("Can my landlord keep my deposit?", "rental"),
])
def test_routing(q, topic):
    from agent.core import route
    assert route(q) == topic


def run(q):
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from agent.graph import build
    return build(InMemorySaver()).invoke({"messages": [HumanMessage(q)]}, {"configurable": {"thread_id": q}})


def test_agent_answers_from_the_right_article():
    out = run("Can I sublet my apartment without the landlord's permission?")
    assert out["topic"] == "rental"
    assert any("549" in s["title"] or "550" in s["title"] for s in out["sources"])
    assert "Article 54" in out["messages"][-1].content or "Article 55" in out["messages"][-1].content


def test_agent_says_it_does_not_know_instead_of_guessing():
    from agent.core import NO_INFO
    out = run("Who won the 2018 football World Cup?")
    assert out["messages"][-1].content == NO_INFO["en"] and out["sources"] == []


def test_lease_check_uses_its_tool():
    import pathlib
    from langchain_core.messages import HumanMessage
    from langgraph.checkpoint.memory import InMemorySaver
    from agent.graph import build
    lease = pathlib.Path(__file__).with_name("sample_lease.txt").read_text(encoding="utf-8")
    out = build(InMemorySaver()).invoke({"messages": [HumanMessage("Please check my lease for risky clauses.")], "contract": lease},
                                        {"configurable": {"thread_id": "lease"}})
    assert len(out["flags"]) == 5 and "check_clauses" in out["used"]
