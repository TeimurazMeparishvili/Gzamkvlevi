"""Feature C: lease risk check + downloadable report. Rule-based (fast, cannot invent), with Civil Code articles found by search."""
import html, io, re
from datetime import date
from agent.core import search

# pattern -> (search query for the Civil Code, why it is risky ka/en, what to ask the landlord ka/en)
RED_FLAGS = {
    r"დეპოზიტ\S*[^.]{0,40}(არ (ბრუნდება|დაბრუნდება|უბრუნდება))|non.?refundable|deposit[^.]{0,40}(not|never) (be )?return": (
        "დეპოზიტის დაბრუნება / return of deposit",
        ("დეპოზიტი არ ბრუნდება ნებისმიერ შემთხვევაში — ეს შეიძლება უსამართლო იყოს, თუ ბინას ზიანი არ მიდგომია.",
         "The deposit is never returned — this can be unfair if the flat is left undamaged."),
        ("რა შემთხვევაში დამიბრუნდება დეპოზიტი და რა ვადაში?", "In which cases and within what time will the deposit be returned?")),
    r"ნებისმიერ დროს[^.]{0,60}(მოშალ|შეწყვიტ|გამოსახლ)|terminate[^.]{0,40}(at any time|without (prior )?notice)|გაფრთხილების გარეშე": (
        "ქირავნობის ხელშეკრულების მოშლა, გაფრთხილების ვადა / termination of lease, notice period",
        ("გამქირავებელს შეუძლია ხელშეკრულების მოშლა გაფრთხილების გარეშე — კანონი გაფრთხილების ვადას ითვალისწინებს.",
         "The landlord can end the lease without notice — the law provides for notice periods."),
        ("რამდენი ხნით ადრე უნდა გამაფრთხილოთ ხელშეკრულების მოშლამდე?", "How much notice will you give before ending the lease?")),
    r"ცალმხრივად|unilateral|(ქირის|ქირა)[^.]{0,40}(გაზრდ|ზრდ)|increase the rent|rent (may|can|shall) be increased": (
        "ქირის ოდენობის შეცვლა / change of rent amount",
        ("ქირის ცალმხრივი გაზრდა — ხელშეკრულების პირობები, როგორც წესი, ორივე მხარის თანხმობით იცვლება.",
         "Rent can be raised one-sidedly — contract terms are normally changed by agreement of both sides."),
        ("რამდენად და რამდენჯერ შეიძლება ქირის გაზრდა?", "By how much and how often can the rent be increased?")),
    r"პირგასამტეხლო|ჯარიმ|penalt|\bfine[sd]?\b": (
        "პირგასამტეხლო, ჯარიმა / contractual penalty",
        ("ხელშეკრულება ჯარიმას/პირგასამტეხლოს ითვალისწინებს — შეამოწმეთ, არის თუ არა მისი ოდენობა გონივრული.",
         "The contract has a penalty — check that its amount is reasonable."),
        ("რა შემთხვევაში და რა ოდენობით გამოიყენება ჯარიმა?", "When exactly is the penalty applied, and how much is it?")),
    r"ყველა (სახის )?(რემონტ|შეკეთებ)|all (the )?repairs|any (and all )?damage|ნებისმიერი ზიან": (
        "ნივთის შენახვა, რემონტი, ნაკლი / maintenance and repairs",
        ("ყველა რემონტი დამქირავებელზეა — კანონით გამქირავებელი ვალდებულია ნივთი ვარგის მდგომარეობაში შეინარჩუნოს.",
         "All repairs are on the tenant — by law the landlord must keep the property in usable condition."),
        ("ვინ იხდის ძირითად რემონტს (სახურავი, მილები, გათბობა)?", "Who pays for major repairs (roof, pipes, heating)?")),
    r"(შესვლის|შემოსვლის) უფლება[^.]{0,40}ნებისმიერ|enter[^.]{0,40}(at any time|without (prior )?notice)": (
        "დამქირავებლის სარგებლობის უფლება / tenant's right of use",
        ("გამქირავებელს შეუძლია ბინაში შესვლა ნებისმიერ დროს — ეს ზღუდავს თქვენს სარგებლობის უფლებას.",
         "The landlord can enter at any time — this limits your right to use the flat."),
        ("რა შემთხვევაში და რამდენი ხნით ადრე გაფრთხილებით შეგიძლიათ ბინაში შესვლა?", "When, and with how much notice, can you enter the flat?")),
}


def read_contract(data: bytes, filename: str) -> str:
    """Uploaded lease -> text. PDF via pypdf, anything else read as UTF-8 text."""
    if filename.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(p.extract_text() or "" for p in PdfReader(io.BytesIO(data)).pages)
    return data.decode("utf-8", errors="replace")


def scan(contract: str):
    """Return one flag per risky clause found: {clause, query, why, ask, articles}."""
    sentences = re.split(r"(?<=[.;!?])\s+|\n+", contract)
    flags = []
    for pattern, (query, why, ask) in RED_FLAGS.items():
        clause = next((s.strip() for s in sentences if re.search(pattern, s, re.I)), None)
        if clause:
            articles = [{"title": m["title"], "url": m["source"], "quote": t, "score": s} for t, m, s in search(query, "rental", k=2)]
            flags.append({"clause": clause, "query": query, "why": why, "ask": ask, "articles": articles})
    return flags


def report_html(flags, lg="ka"):
    """Standalone HTML report; the browser's Print -> Save as PDF turns it into a PDF with correct Georgian letters."""
    i = 0 if lg == "ka" else 1
    t = [("ქირავნობის ხელშეკრულების რისკების ანგარიში", "Lease Risk Report"), ("სარისკო პუნქტი", "Risky clause"),
         ("რატომ არის სარისკო", "Why it matters"), ("ჰკითხეთ გამქირავებელს", "Ask the landlord"), ("კანონი", "The law"),
         ("სარისკო პუნქტები ვერ მოიძებნა.", "No risky clauses found."), ("PDF-ად შენახვა", "Save as PDF"),
         ("ეს ანგარიში ავტომატურად შეიქმნა და არ არის იურიდიული კონსულტაცია. მნიშვნელოვანი გადაწყვეტილების წინ მიმართეთ იურისტს.",
          "This report was generated automatically and is not legal advice. Consult a lawyer before important decisions.")]
    e = html.escape
    items = "".join(
        f"<section><h2>{n}. {e(f['query'].split(' / ')[i])}</h2>"
        f"<p class=clause><b>{t[1][i]}:</b> „{e(f['clause'])}“</p>"
        f"<p><b>{t[2][i]}:</b> {e(f['why'][i])}</p><p><b>{t[3][i]}:</b> {e(f['ask'][i])}</p>"
        + "".join(f"<details><summary>{t[4][i]}: <a href='{e(a['url'])}'>{e(a['title'])}</a></summary><p>{e(a['quote'])}</p></details>" for a in f["articles"])
        + "</section>" for n, f in enumerate(flags, 1)) or f"<p>{t[5][i]}</p>"
    return f"""<!doctype html><html lang="{lg}"><meta charset="utf-8"><title>{t[0][i]}</title>
<style>body{{font:15px/1.6 system-ui,sans-serif;max-width:760px;margin:32px auto;padding:0 16px;color:#1d2330}}
h1{{font-size:24px}}h2{{font-size:17px;margin:0 0 8px}}section{{border:1px solid #e3d6c4;border-left:4px solid #c0392b;border-radius:8px;padding:14px 16px;margin:14px 0}}
.clause{{background:#fbf3ea;padding:8px 10px;border-radius:6px}}details{{margin-top:6px;color:#44506a}}a{{color:#1f5fa8}}
small{{color:#6b7385}}button{{padding:8px 14px;border-radius:6px;border:1px solid #1d2330;background:#1d2330;color:#fff;cursor:pointer}}
@media print{{button{{display:none}}details{{display:block}}details>p{{display:block}}}}</style>
<h1>{t[0][i]}</h1><p><small>{date.today().isoformat()} · Gzamkvlevi</small></p>
<button onclick="print()">{t[6][i]}</button>{items}<p><small>{t[7][i]}</small></p></html>"""
