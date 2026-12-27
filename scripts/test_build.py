"""Self-check for the streak maths: python scripts/test_build.py"""
import datetime as dt
from build import streaks

today = dt.date(2026, 10, 31)
day = lambda n: today - dt.timedelta(days=n)
assert streaks({}, today) == (0, 0)
assert streaks({day(0): 1, day(1): 2, day(2): 1}, today) == (3, 3)
assert streaks({day(1): 1, day(2): 1}, today) == (2, 2)  # today not committed yet keeps the streak
assert streaks({day(2): 1, day(10): 1, day(11): 1, day(12): 1}, today) == (0, 3)
print("ok")

from build import summarize
s = summarize({"today": "2026-10-31", "counts": {"2026-10-31": 12, "2026-10-30": 4, "2025-01-01": 50}, "stars": 1, "repos": 2})
assert s["first"] == "2025-10-26" and len(s["levels"]) == 371 and s["levels"].endswith("24")  # Sunday, 53 columns back
assert set(s["levels"][:-2]) == {"0"} and s["year"] == 16 and (s["cur"], s["best"]) == (2, 2)
print("ok summarize")

import json
import xml.etree.ElementTree as ET
from pathlib import Path
import blood
s = json.loads((Path(__file__).resolve().parent.parent / "assets" / "training.json").read_text(encoding="utf-8"))
assert blood.years({"today": "2026-10-04", "joined": "2021-10-05"}) == 4 and blood.years({"today": "2026-10-05", "joined": "2021-10-05"}) == 5
for phone in (False, True):
    for t in [blood.trophies(s, phone), blood.calendar(s, phone), blood.calendar(s | {"levels": "0" * 371}, phone), blood.signature("2027", phone), *(blood.foot(n, phone) for n in range(4))]:
        ET.fromstring(t)
print("ok blood")
