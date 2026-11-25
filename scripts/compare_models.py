r"""Compare local models on Georgian RAG-style answers. Run: .venv\Scripts\python scripts\compare_models.py"""
import json, time, urllib.request, pathlib

MODELS = ["gemma3:4b", "qwen3:8b"]
CTX = ("საქართველოს კანონის თანახმად, ინდივიდუალური მეწარმის რეგისტრაცია ხდება იუსტიციის სახლში. "
       "რეგისტრაციისთვის საჭიროა პირადობის მოწმობა და განცხადება. რეგისტრაციის საფასური არის 50 ლარი, "
       "ხოლო დაჩქარებული მომსახურება (იმავე დღეს) — 100 ლარი. რეგისტრაციის ვადა არის 1 სამუშაო დღე.")
TESTS = [
    ("რამდენი ღირს ინდივიდუალური მეწარმის რეგისტრაცია და რა დოკუმენტებია საჭირო?", ["50", "პირადობ"]),
    ("შემიძლია თუ არა რეგისტრაცია იმავე დღეს? რა ღირს?", ["100"]),
    ("რა ღირს შპს-ს რეგისტრაცია?", []),  # not in context: should say it doesn't know
]
SYSTEM = ("შენ ხარ ასისტენტი. უპასუხე მხოლოდ ქართულად და მხოლოდ მოცემული ტექსტის საფუძველზე. "
          "თუ პასუხი ტექსტში არ არის, თქვი: 'ამის შესახებ ინფორმაცია არ მაქვს, მიმართეთ სპეციალისტს.'")

def ask(model, q):
    body = {"model": model, "stream": False, "think": False,
            "options": {"num_ctx": 2048, "temperature": 0.2},
            "messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": f"ტექსტი:\n{CTX}\n\nკითხვა: {q}"}]}
    req = urllib.request.Request("http://localhost:11434/api/chat", json.dumps(body).encode("utf-8"),
                                 {"Content-Type": "application/json"})
    t = time.time()
    r = json.load(urllib.request.urlopen(req, timeout=900))
    return r["message"]["content"].strip(), time.time() - t, r.get("eval_count", 0) / max(r.get("eval_duration", 1) / 1e9, 1e-9)

out = []
for m in MODELS:
    for q, must in TESTS:
        a, sec, tps = ask(m, q)
        hit = all(k in a for k in must) if must else ("არ მაქვს" in a or "სპეციალისტ" in a)
        out.append({"model": m, "q": q, "answer": a, "sec": round(sec, 1), "tok_s": round(tps, 1), "pass": hit})
        print(f"[{m}] {sec:.0f}s {tps:.1f} tok/s pass={hit}\n  Q: {q}\n  A: {a}\n", flush=True)
pathlib.Path("scripts/compare_models_result.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
