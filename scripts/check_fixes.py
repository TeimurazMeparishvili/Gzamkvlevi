"""Self-check for agent/core.py: routing, the relevance gate, sources, speed. Run from app/: .venv\\Scripts\\python -m scripts.check_fixes"""
import time
from agent.core import route, answer, warmup, NO_INFO

t = time.time(); warmup(); print(f"warmup (load models): {time.time() - t:.1f}s")

ROUTES = [("როგორ დავარეგისტრირო ინდივიდუალური მეწარმე?", "law"),
          ("How do I get a residence permit in Georgia?", "immigration"),
          ("რა გრანტები არსებობს სტარტაპებისთვის?", "grants"),
          ("Can my landlord keep my deposit?", "rental"),
          ("გამქირავებელს შეუძლია ქირის გაზრდა?", "rental"),
          ("I'm a foreigner and want to open a company", None)]  # ambiguous on purpose: any answer ok, just must not crash
ok = 0
for q, want in ROUTES:
    t = time.time(); got = route(q)
    ok += want is None or got == want
    print(f"route {time.time() - t:4.1f}s  {got:12} {'OK' if want in (None, got) else 'WRONG, want ' + want}  {q}")
print(f"routing: {ok}/{len(ROUTES)}")

M = lambda url: {"title": "test", "source": url}
hits = [("ინდივიდუალური მეწარმის რეგისტრაციის საფასური არის 50 ლარი, დაჩქარებული (იმავე დღეს) — 100 ლარი.", M("matsne.gov.ge/test"), 0.8),
        ("უცხოელს ბინადრობის ნებართვა ეძლევა 6 თვემდე.", M("matsne.gov.ge/other"), 0.2)]  # low score: must be dropped

t = time.time(); out = answer("რა ღირს შპს-ს რეგისტრაცია?", [h for h in hits if h[2] < 0.55])
assert out == {"text": NO_INFO["ka"], "sources": [], "verified": []}, out
print(f"gate: no relevant docs -> instant refusal in {time.time() - t:.2f}s, no LLM call")

t = time.time(); out = answer("რა ღირს ინდივიდუალური მეწარმის რეგისტრაცია?", hits)
print(f"answer in {time.time() - t:.1f}s\n  {out['text']}")
assert "50" in out["text"], "answer should use the document"
assert [s["url"] for s in out["sources"]] == ["matsne.gov.ge/test"], "low-score chunk must not be cited"

t = time.time(); en = answer("How much does individual entrepreneur registration cost?", hits)["text"]
print(f"English question -> English answer ({time.time() - t:.1f}s): {en}")
assert not any("Ⴀ" <= c <= "ჿ" for c in en), "should answer in English"
print("ALL CHECKS PASSED")
