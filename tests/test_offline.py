"""Fast tests that need no AI model: rules, parsers, files, graph structure. Run: .venv\\Scripts\\python -m pytest"""
import json, pathlib, re
from datetime import date
import pytest

from agent.calendar import to_ics
from agent.core import NO_INFO, answer, compress, lang
from agent.graph import CLARIFY, SCHEMAS, TOOLS, build, build_navigator, is_followup
from agent.lease import RED_FLAGS, report_html
from scripts.update_docs import changed_titles

LEASE = pathlib.Path(__file__).with_name("sample_lease.txt").read_text(encoding="utf-8")


def sentences_flagged(text):
    parts = re.split(r"(?<=[.;!?])\s+|\n+", text)
    return {q.split(" / ")[1] for pat, (q, *_) in RED_FLAGS.items() if any(re.search(pat, s, re.I) for s in parts)}


def test_lease_rules_find_every_risky_clause_and_skip_harmless_ones():
    assert sentences_flagged(LEASE) == {"return of deposit", "termination of lease, notice period", "change of rent amount",
                                        "contractual penalty", "maintenance and repairs"}
    assert sentences_flagged("8. ბინაში შინაური ცხოველების ყოლა დასაშვებია.") == set()  # "pets allowed" is not a risk


def test_lease_rules_work_in_english():
    assert "return of deposit" in sentences_flagged("The deposit is non-refundable.")
    assert "termination of lease, notice period" in sentences_flagged("The landlord may terminate the lease at any time without notice.")


def test_report_is_a_standalone_page_in_both_languages():
    flag = {"clause": "დეპოზიტი არ ბრუნდება.", "query": "დეპოზიტის დაბრუნება / return of deposit", "why": ("ka", "why en"),
            "ask": ("ka", "ask en"), "articles": [{"title": "Civil Code, Article 552", "url": "https://matsne.gov.ge/x", "quote": "q", "score": 0.7}]}
    en = report_html([flag], "en")
    assert en.startswith("<!doctype html>") and "Lease Risk Report" in en and "Article 552" in en and "not legal advice" in en
    assert "ქირავნობის ხელშეკრულების რისკების ანგარიში" in report_html([], "ka")


def test_calendar_file_is_valid_ics():
    ics = to_ics([{"topic": "immigration", "text": "მიმართეთ სააგენტოს; წარადგინეთ პასპორტი, განაცხადი.", "sources": []},
                  {"topic": "rental", "text": "Check the deposit clause.", "sources": []}], "en", start=date(2026, 12, 1))
    lines = ics.split("\r\n")
    assert lines[0] == "BEGIN:VCALENDAR" and ics.count("BEGIN:VEVENT") == 2
    assert "DTSTART;VALUE=DATE:20261201" in ics and "DTSTART;VALUE=DATE:20261202" in ics
    assert all(len(l.encode()) <= 75 for l in lines), "RFC 5545 line folding"
    assert "\\;" in ics and "\\," in ics, "special characters escaped"


def test_law_change_detection():
    old = json.dumps([{"title": "Art 1", "text": "a"}, {"title": "Art 2", "text": "b"}, {"title": "Art 3", "text": "c"}]).encode()
    new = json.dumps([{"title": "Art 1", "text": "a"}, {"title": "Art 2", "text": "changed"}, {"title": "Art 4", "text": "new"}]).encode()
    assert changed_titles(old, new) == ["Art 2", "Art 3", "Art 4"]  # edited, removed, added
    assert changed_titles(new, new) == []


@pytest.mark.parametrize("q,expected", [
    ("And does a family member count?", True), ("How long is it valid?", True), ("და რა დოკუმენტებია საჭირო?", True),
    ("რა ღირს ეს?", True), ("Can I sublet my flat?", False), ("ბინის ქირაობა", False), ("how can i rent a house?", False),
    ("ანგარიშის გახსნა როგორ ხდება?", False),  # "ან" ("or") must not match the start of "ანგარიში"
])
def test_follow_up_detection(q, expected):
    assert is_followup(q) == expected


@pytest.mark.parametrize("topic,q,asks", [
    ("immigration", "How do I get a residence permit?", True), ("immigration", "Residence permit for work", False),
    ("grants", "რა გრანტები არსებობს?", True), ("grants", "გრანტები სტარტაპებისთვის", False),
    ("law", "How do I register a business?", True), ("law", "How do I register as an individual entrepreneur?", False),
])
def test_follow_up_question_is_asked_only_when_a_detail_is_missing(topic, q, asks):
    about, detail, *_ = CLARIFY[topic]
    assert bool(re.search(about, q, re.I) and not re.search(detail, q, re.I)) == asks


def test_no_relevant_passages_means_honest_refusal_without_calling_the_model():
    weak = [("text", {"title": "t", "source": "s"}, 0.2)]
    assert answer("რა ღირს მეტრო?", weak) == {"text": NO_INFO["ka"], "sources": [], "verified": []}
    assert answer("Speed limit?", []) == {"text": NO_INFO["en"], "sources": [], "verified": []}


def test_model_is_never_called_with_an_empty_context():
    # a passage that only repeats its title compresses to nothing -> refusal, not an invented answer
    assert compress("x", [("Title", {"title": "Title"}, 0.9)], 700) == ""
    assert answer("x?", [("Title", {"title": "Title"}, 0.9)])["text"] == NO_INFO["en"]


def test_compression_keeps_facts_and_drops_repeated_titles():
    ctx = compress("price?", [("Q: price?\nThe fee is 50 GEL.", {"title": "Public Service Hall: Q: price?"}, 0.8)], 700)
    assert "50 GEL" in ctx and ctx.count("Q: price?") == 1


def test_language_detection():
    assert lang("რა ღირს?") == "ka" and lang("How much?") == "en"


def test_graph_shapes():
    nodes = list(build().get_graph().nodes)
    assert nodes == ["__start__", "supervisor", "clarify", "act", "rewrite", "handoff", "respond", "__end__"]
    build_navigator()
    assert set(TOOLS) == {"law", "grants", "immigration", "rental"}
    assert all(len(SCHEMAS[t]) == len(TOOLS[t]) >= 2 for t in TOOLS), "every specialist chooses between 2+ tools"
