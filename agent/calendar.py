"""Turn the navigator's checklist into a calendar file (.ics) for Google Calendar / Outlook / Apple Calendar."""
from datetime import date, datetime, timedelta, timezone

TOPIC_NAME = {"law": ("ბიზნესი და სახელმწიფო სერვისები", "Business & public services"),
              "immigration": ("ბინადრობა და იმიგრაცია", "Residence & immigration"),
              "rental": ("ბინის ქირავნობა", "Renting a home"),
              "grants": ("გრანტები და დაფინანსება", "Grants & funding")}


def _esc(text):
    return text.replace("\\", "\\\\").replace(";", "\\;").replace(",", "\\,").replace("\n", "\\n")


def _fold(line):
    """RFC 5545: lines over 75 bytes continue on the next line after a space (Georgian letters are 3 bytes each)."""
    out, cur = [], ""
    for ch in line:
        if len((cur + ch).encode("utf-8")) > 73:
            out.append(cur); cur = " "
        cur += ch
    return "\r\n".join(out + [cur])


def to_ics(sections, lang="en", start=None):
    """One all-day event per checklist section, on consecutive days from `start` (default: tomorrow)."""
    i, start = (0 if lang == "ka" else 1), start or date.today() + timedelta(days=1)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    lines = ["BEGIN:VCALENDAR", "VERSION:2.0", "PRODID:-//Gzamkvlevi//Navigator//EN", "CALSCALE:GREGORIAN"]
    for n, s in enumerate(sections):
        day = start + timedelta(days=n)
        links = "\n".join(f"[{x['n']}] {x['title']}: {x['url']}" for x in s.get("sources", []))
        lines += ["BEGIN:VEVENT", f"UID:gzamkvlevi-{stamp}-{n}@local", f"DTSTAMP:{stamp}",
                  f"DTSTART;VALUE=DATE:{day:%Y%m%d}", f"DTEND;VALUE=DATE:{day + timedelta(days=1):%Y%m%d}",
                  _fold(f"SUMMARY:{_esc(f'{n + 1}. ' + TOPIC_NAME.get(s['topic'], (s['topic'],) * 2)[i])}"),
                  _fold(f"DESCRIPTION:{_esc(s['text'] + ('\n\n' + links if links else ''))}"), "END:VEVENT"]
    return "\r\n".join(lines + ["END:VCALENDAR"]) + "\r\n"
