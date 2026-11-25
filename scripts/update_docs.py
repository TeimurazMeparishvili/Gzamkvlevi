"""Feature D: law-change monitor. Re-downloads every source, re-indexes ONLY the files that changed, logs what changed.
Run from app/: .venv\\Scripts\\python -m scripts.update_docs     (scheduled weekly by scripts/schedule_update.ps1)"""
import json, logging, pathlib
from datetime import datetime
from langchain_chroma import Chroma
from agent.core import EMB, DB_DIR
from scripts.build_index import RAW, load_chunks
from scripts.fetch_docs import fetch_all

LOG = pathlib.Path("data/changes.json")


def items_by_title(raw: bytes):
    return {i["title"]: i["text"] for i in json.loads(raw)} if raw else {}


def changed_titles(old: bytes, new: bytes):
    """Which articles/pages were added, removed or edited, e.g. 'Civil Code, Article 560'."""
    a, b = items_by_title(old), items_by_title(new)
    return sorted(t for t in a.keys() | b.keys() if a.get(t) != b.get(t))


def main():
    before = {f: f.read_bytes() for f in RAW.glob("*/*.json")}
    try:
        fetch_all()
    except Exception:  # one site down must not block re-indexing what did download
        logging.exception("download failed part-way; re-indexing whatever changed")
    changed = [f for f in RAW.glob("*/*.json") if before.get(f) != f.read_bytes()]
    if not changed:
        logging.info("no changes in %d source files", len(before))
        return []
    db = Chroma("docs", EMB, persist_directory=str(DB_DIR), collection_metadata={"hnsw:space": "cosine"})
    entries = []
    for f in changed:
        topic = f.parent.name
        old_sources = sorted({i["source"] for i in json.loads(before[f])}) if f in before else []
        if old_sources:  # drop this file's old chunks (a source URL belongs to one file within a topic)
            db._collection.delete(where={"$and": [{"topic": topic}, {"source": {"$in": old_sources}}]})
        chunks = load_chunks([f])
        db.add_documents(chunks)
        titles = changed_titles(before.get(f), f.read_bytes())
        entries.append({"date": datetime.now().isoformat(timespec="seconds"), "file": f"{topic}/{f.name}",
                        "chunks": len(chunks), "changed": titles[:50], "changed_count": len(titles)})
        logging.info("re-indexed %s/%s: %d chunks, %d articles changed", topic, f.name, len(chunks), len(titles))
    LOG.write_text(json.dumps(entries + (json.loads(LOG.read_text(encoding="utf-8")) if LOG.exists() else []),
                              ensure_ascii=False, indent=1), encoding="utf-8")
    return entries


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s",
                        handlers=[logging.FileHandler("data/update.log", encoding="utf-8"), logging.StreamHandler()])
    main()
