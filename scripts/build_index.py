"""Step 2: chunk data/raw/<topic>/*.json and embed into Chroma (data/chroma). Run from app/: .venv\\Scripts\\python -m scripts.build_index"""
import json, pathlib, time
from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from agent.core import EMB, DB_DIR

RAW = pathlib.Path("data/raw")
# Small chunks: Georgian costs many tokens per word, and every chunk we send slows the model's reading.
SPLIT = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=100)


def load_chunks(files=None):
    docs = []
    for f in sorted(files or RAW.glob("*/*.json")):
        for item in json.loads(f.read_text(encoding="utf-8")):
            for piece in SPLIT.split_text(item["text"]):
                # the title goes into every chunk so a split-off part still says which article/service it is
                text = piece if piece.startswith(item["title"]) else f"{item['title']}\n{piece}"
                docs.append(Document(text, metadata={"topic": f.parent.name, "title": item["title"], "source": item["source"]}))
    return docs


if __name__ == "__main__":
    docs = load_chunks()
    print(f"{len(docs)} chunks from {len(list(RAW.glob('*/*.json')))} files")
    db = Chroma("docs", EMB, persist_directory=str(DB_DIR), collection_metadata={"hnsw:space": "cosine"})
    db.reset_collection()  # rebuild from scratch so re-runs don't duplicate chunks
    t = time.time()
    for i in range(0, len(docs), 64):
        db.add_documents(docs[i:i + 64])
        print(f"  {min(i + 64, len(docs))}/{len(docs)}  {time.time() - t:.0f}s", flush=True)
    print("done")
