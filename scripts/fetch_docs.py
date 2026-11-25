"""Step 1: download source documents into data/raw/<topic>/*.json as [{text, source, title}], one item per law article.
Run from app/: .venv\\Scripts\\python -m scripts.fetch_docs"""
import json, re, pathlib, requests
from bs4 import BeautifulSoup

RAW = pathlib.Path("data/raw")
H = {"User-Agent": "Mozilla/5.0"}

# (topic, matsne id, short name, article range or None for whole law)
LAWS = [
    ("rental", 31702, {"ka": "სამოქალაქო კოდექსი", "en": "Civil Code"}, (531, 580)),
    ("immigration", 2278806, {"ka": "კანონი უცხოელთა სამართლებრივი მდგომარეობის შესახებ", "en": "Law on the Legal Status of Aliens"}, None),
    ("law", 5230186, {"ka": "მეწარმეთა შესახებ კანონი", "en": "Law on Entrepreneurs"}, None),
]
# Grant programs are set by government resolutions; these exist in Georgian only.
GRANT_DOCS = [
    (2362780, "სახელმწიფო პროგრამა „აწარმოე საქართველოში“"),
    (6906141, "აგროთანადაფინანსების სახელმწიფო პროგრამა"),
    (6461044, "GITA: ინოვაციური სტარტაპების აქსელერაციის პროგრამა"),
    (4075799, "GITA: გრანტის გაცემის წესი"),
]
ARTICLE = {"ka": r"მუხლი", "en": r"Article"}


def matsne_articles(doc_id, lang, name, rng):
    url = f"https://matsne.gov.ge/{lang}/document/view/{doc_id}"
    body = BeautifulSoup(requests.get(url, headers=H, timeout=120).text, "html.parser").select_one("#maindoc")
    text = body.get_text("\n", strip=True)
    # split at each "Article N." heading; keep the heading with its article
    parts = re.split(rf"\n(?=(?:{ARTICLE[lang]})\s+\d+(?:\d|\s)*[\.\s])", "\n" + text)
    out = []
    for p in parts:
        m = re.match(rf"(?:{ARTICLE[lang]})\s+(\d+)", p)
        if not m or (rng and not rng[0] <= int(m.group(1)) <= rng[1]):
            continue
        title = f"{name[lang]}, {ARTICLE[lang]} {m.group(1)}"
        out.append({"text": p.strip(), "source": url, "title": title})
    return out or [{"text": text, "source": url, "title": name[lang]}]  # no "Article" headings: keep whole text, the chunker splits it


JUNK = {"calendar tick", "screen alt", "fab", "შესვლა", "მთავარი", "პროგრამები", "გაზიარება", "page_not_found"}


def web_page(url):
    """Plain text of one web page, without menus/footer. shortcut: generic HTML cleanup, needs a per-site selector if a site's menus leak in."""
    page = BeautifulSoup(requests.get(url, headers=H, timeout=60).text, "html.parser")
    for tag in page(["nav", "header", "footer", "script", "style"]):
        tag.decompose()
    lines = [l for l in (page.find("main") or page.body).get_text("\n", strip=True).splitlines() if l not in JUNK]
    return {"text": "\n".join(lines), "source": url, "title": lines[0] if lines else url}


def program_links(index_url, must):
    from urllib.parse import urljoin
    page = BeautifulSoup(requests.get(index_url, headers=H, timeout=60).text, "html.parser")
    return sorted({urljoin(index_url, a["href"]) for a in page.find_all("a", href=True) if must in a["href"]})


def fetch_grants():
    pages = [web_page(u) for u in program_links("https://gita.gov.ge/programs", "/programs/")]
    pages.append(web_page("https://www.rda.gov.ge/faq"))
    pages = [p for p in pages if len(p["text"]) > 300]
    for doc_id, name in GRANT_DOCS:
        pages += matsne_articles(doc_id, "ka", {"ka": name}, None)  # drop empty/JS-only pages
    path = RAW / "grants" / "web_ka.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(pages, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"{path}: {len(pages)} pages, {sum(len(p['text']) for p in pages)} chars")
    for p in pages:
        print(f"  {len(p['text']):6} {p['title'][:70]}")


def fetch_psh():
    """Public Service Hall: the homepage embeds every service Q&A as Next.js data; each record is language + title + HTML content."""
    html = requests.get("https://psh.gov.ge/", headers=H, timeout=120).text  # no www: its certificate is for psh.gov.ge only
    data = "".join(json.loads(m) for m in re.findall(r'self\.__next_f\.push\(\[1,("(?:[^"\\]|\\.)*")\]\)', html))
    rec = r'"language":"(ka|en)","title":("(?:[^"\\]|\\.)*"),"short_title":(?:"(?:[^"\\]|\\.)*"|null),"content":("(?:[^"\\]|\\.)*")'
    out, seen = {"law": [], "immigration": []}, set()
    for lg, title, content in re.findall(rec, data):
        title = json.loads(title)
        text = BeautifulSoup(json.loads(content), "html.parser").get_text("\n", strip=True).replace("\xa0", " ")
        if len(text) < 150 or text in seen:
            continue
        seen.add(text)
        topic = "immigration" if re.search(r"ბინადრ|უცხოელ|ვიზ|მოქალაქეობ|resid|foreign|visa|citizenship", title, re.I) else "law"
        out[topic].append({"text": f"{title}\n{text}", "source": "https://psh.gov.ge/", "title": f"Public Service Hall: {title}", "lang": lg})
    for topic, items in out.items():
        path = RAW / topic / "psh.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{path}: {len(items)} Q&As, {sum(len(i['text']) for i in items)} chars")


def fetch_laws():
    for topic, doc_id, name, rng in LAWS:
        for lang in ("ka", "en"):
            items = matsne_articles(doc_id, lang, name, rng)
            assert items, f"no articles parsed from {doc_id}/{lang}"
            path = RAW / topic / f"matsne_{doc_id}_{lang}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(items, ensure_ascii=False, indent=1), encoding="utf-8")
            print(f"{path}: {len(items)} articles, {sum(len(i['text']) for i in items)} chars")


def fetch_all():
    fetch_laws()
    fetch_psh()
    fetch_grants()


if __name__ == "__main__":
    fetch_all()
