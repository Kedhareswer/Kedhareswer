"""Build the animated SVGs behind the profile README ("Kedhar, tokenized").

    python scripts/build.py            hero, wide and phone layouts (needs Pillow, run locally)
    python scripts/build.py training   activity cards (stdlib only; needs GITHUB_TOKEN, run by the daily Action)
    python scripts/build.py training --cached   redraw the activity cards from assets/training.json, no network

Each asset is written as assets/<name>-dark.svg and assets/<name>-light.svg for <picture>.
Animations only use "from" keyframes, so the static style is the final frame and
prefers-reduced-motion just switches them off.
"""
import datetime as dt
import functools
import hashlib
import json
import os
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets"
USER = "Kedhareswer"

THEMES = {
    "light": dict(paper="#f2ede3", ink="#17140f", accent="#e84500", rule="#17140f",
                  chips=["#ffd6c2", "#c9e4ff", "#d9f5c8", "#f6d3f2", "#fff1b8", "#e5e0d6"],
                  ramp="@%#&8BWMhkbdpqwmZO0QLCJUYXzcvunxrjft/|()1{}[]?-_+~<>i!lI;:,^'. "),
    "dark": dict(paper="#12100d", ink="#ece5d6", accent="#ff6a2b", rule="#ece5d6",
                 chips=["#5a2e1f", "#1f3a55", "#2b4a22", "#4d2a49", "#544a1c", "#2f2b25"],
                 ramp=" .'^,:;Il!i><~+_-?][}{1)(|/tfjrxnuvczXYUJCLQ0OZmwqpdbkhMW8B&#%@"),
}
MONO = "ui-monospace,'SF Mono','Cascadia Code',Consolas,Menlo,monospace"
EASE = "cubic-bezier(.2,.8,.2,1)"

# Hand-drawn letters on a 60x100 grid, so the name never depends on the viewer's fonts.
LETTERS = {
    "K": ["M0 0V100", "M58 0L4 54", "M22 36L60 100"],
    "E": ["M60 0H0V100H60", "M0 50H46"],
    "D": ["M0 0V100H28C50 100 60 84 60 64V36C60 16 50 0 28 0Z"],
    "H": ["M0 0V100", "M60 0V100", "M0 50H60"],
    "A": ["M0 100L30 0L60 100", "M11 64H49"],
    "R": ["M0 100V0H36C52 0 60 11 60 25S52 50 36 50H0", "M30 50L60 100"],
}

BIO = ["AI", " engineer", " &", " full", "-stack", " dev", ".", " #1", " on", " 21st", ".dev", ".",
       " builds", " agents", " that", " ship", "."]


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def svg(w, h, title, desc, css, body):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-labelledby="t d"><title id="t">{esc(title)}</title><desc id="d">{esc(desc)}</desc>'
            f'<style>text{{font-family:{MONO}}}{css}'
            f'@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}}}</style>{body}</svg>\n')


def frame(t, w, h, left, right, m=48):
    return (f'<rect width="{w}" height="{h}" rx="6" fill="{t["paper"]}"/>'
            f'<text x="{m}" y="50" font-size="14" fill="{t["ink"]}" fill-opacity=".6">{esc(left)}</text>'
            f'<text x="{w - m}" y="50" text-anchor="end" font-size="14" fill="{t["ink"]}" fill-opacity=".6">{esc(right)}</text>'
            f'<line x1="{m}" y1="66" x2="{w - m}" y2="66" stroke="{t["rule"]}" stroke-opacity=".2"/>')


def token_id(tok):
    # decorative ids, stable per token
    return int(hashlib.md5(tok.encode()).hexdigest(), 16) % 50000


CROP = (130, 280, 590, 730)  # tight head crop of Assests/me.png


@functools.lru_cache(None)
def backdrop():
    """Mask of the red backdrop (255 = backdrop) at full crop resolution.

    The backdrop is red with a little blue (B ~ 7% of R); red-lit skin has almost none. Testing that on a
    blurred copy and keeping only the backdrop that reaches the crop's edge stops the red-lit cheek and jaw
    from being cut out of the face.
    """
    from PIL import Image, ImageFilter
    im = Image.open(ROOT / "Assests" / "me.png").convert("RGB").crop(CROP)
    w, h = im.size
    px = im.filter(ImageFilter.BoxBlur(3)).load()
    cand = [[R > 30 and G < .18 * R + 2 and B >= .055 * R for R, G, B in (px[x, y] for x in range(w))] for y in range(h)]
    mask = Image.new("L", (w, h), 0)
    out = mask.load()
    todo = [(x, y) for x in range(w) for y in (0, h - 1)] + [(x, y) for y in range(h) for x in (0, w - 1)]
    while todo:
        x, y = todo.pop()
        if 0 <= x < w and 0 <= y < h and cand[y][x] and not out[x, y]:
            out[x, y] = 255
            todo += [(x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)]
    return mask


def portrait(t, cols, rows):
    """The ascii portrait as a list of strings, spaces where the backdrop was."""
    from PIL import Image, ImageOps  # only the hero needs Pillow; the Action never builds the hero
    im = Image.open(ROOT / "Assests" / "me.png").convert("RGB").crop(CROP).resize((cols, rows), Image.LANCZOS)
    fg = backdrop().resize((cols, rows), Image.BOX).point(lambda v: 0 if v > 127 else 255)
    # spread the face's own tones across the whole ramp; a plain stretch leaves the face murky on either paper
    gray = ImageOps.equalize(im.convert("L"), mask=fg)
    ramp = t["ramp"].strip()  # no blank step, so highlights and hair never leave holes in the face
    return ["".join(ramp[min(len(ramp) - 1, int(gray.getpixel((c, r)) / 255 * len(ramp)))] if fg.getpixel((c, r)) else " "
                    for c in range(cols)).rstrip() for r in range(rows)]


PORTRAIT_CSS = (
    # noise: three scrambled frames take turns until the scan line reaches their row
    ".nz{opacity:0;animation:nz .36s steps(1) infinite,gone .2s linear forwards}"
    "@keyframes nz{0%{opacity:1}33.3%{opacity:0}}@keyframes gone{to{opacity:0}}"
    # the real row lands as the line crosses it, lit in the accent colour for a moment. Keep these steps
    # visibly long: Chrome skips repainting an SVG <img> for a change that starts and ends between two frames
    ".row{animation:land .25s ease-out both,lit .8s ease-out both}"
    "@keyframes land{from{opacity:0}}@keyframes lit{from{fill:var(--accent)}}"
    ".scan{opacity:0}")


def portrait_svg(t, lines, px, py, cw, chh, fs, start, sweep):
    """Rows of noise that a scan line sweeps once, top to bottom, resolving each row into the face as it passes.

    The resting state is the finished face with no noise and no line, so reduced motion just shows the face.
    """
    ink, accent, junk = t["ink"], t["accent"], "!<>[]{}/\\|=+*^?#_01ksxz"
    top, bottom = py - 6, py + 20 + (len(lines) - 1) * chh + 10  # line travel, past the first and last rows
    width = max(map(len, lines)) * cw
    seed, body = 7, []
    for r, row in enumerate(lines):
        if not row.strip():
            continue
        y = py + 20 + r * chh
        at = start + sweep * (y - fs * .35 - top) / (bottom - top)  # when the line crosses the row's middle
        tl = f'textLength="{len(row) * cw:.1f}" lengthAdjust="spacingAndGlyphs"'
        for f in range(3):
            noise = ""
            for ch in row:
                seed = (seed * 1103515245 + 12345) % 2 ** 31
                noise += " " if ch == " " else junk[(seed >> 8) % len(junk)]
            body.append(f'<text class="nz" x="{px}" y="{y:.1f}" font-size="{fs}" fill="{ink}" fill-opacity=".42" '
                        f'xml:space="preserve" {tl} style="animation-delay:{-.12 * f:.2f}s,{at:.2f}s">{esc(noise)}</text>')
        body.append(f'<text class="row" x="{px}" y="{y:.1f}" font-size="{fs}" fill="{ink}" xml:space="preserve" {tl} '
                    f'style="animation-delay:{at:.2f}s">{esc(row)}</text>')
    trail = f"trail{int(px)}"
    body.append(f'<defs><linearGradient id="{trail}" x1="0" y1="1" x2="0" y2="0">'
                f'<stop offset="0" stop-color="{accent}" stop-opacity=".35"/><stop offset="1" stop-color="{accent}" stop-opacity="0"/></linearGradient>'
                f'<clipPath id="clip{int(px)}"><rect x="{px - 8}" y="{py}" width="{width + 16:.0f}" height="{bottom - py:.0f}"/></clipPath></defs>'
                f'<g clip-path="url(#clip{int(px)})"><g class="scan" style="animation:scan{int(px)} {sweep}s linear {start}s both">'
                f'<rect x="{px - 8}" y="-44" width="{width + 16:.0f}" height="44" fill="url(#{trail})"/>'
                f'<rect x="{px - 8}" y="-1.5" width="{width + 16:.0f}" height="3" fill="{accent}"/></g></g>')
    css = (f"@keyframes scan{int(px)}{{0%{{transform:translateY({top:.0f}px);opacity:1}}"
           f"90%{{opacity:1}}100%{{transform:translateY({bottom:.0f}px);opacity:0}}}}")
    return "".join(body), css


HERO_CSS = (f".chip{{animation:chip .45s {EASE} both}}@keyframes chip{{from{{opacity:0;transform:translateY(14px)}}}}"
            ".ltr{stroke-dasharray:1;animation:draw 1s ease-out both}@keyframes draw{from{stroke-dashoffset:1}}"
            ".blink{animation:blink 1s steps(1) infinite}@keyframes blink{50%{opacity:0}}")


def name_and_bio(t, x0, y0, s, gap, right):
    """KEDHAR drawn stroke by stroke, the tokenize() prompt, then the bio as chips wrapping at `right`."""
    ink, body = t["ink"], []
    for i, ch in enumerate("KEDHAR"):
        x = x0 + i * (60 * s + gap)
        body += [f'<path class="ltr" d="{d}" pathLength="1" fill="none" stroke="{ink}" stroke-width="{9 / s:.2f}" '
                 f'transform="translate({x:.1f} {y0}) scale({s})" style="animation-delay:{i * .1:.1f}s"/>' for d in LETTERS[ch]]
    y = y0 + 100 * s + 62
    body.append(f'<text x="{x0}" y="{y:.0f}" font-size="15" fill="{ink}">&gt; tokenize(<tspan fill="{t["accent"]}">"kedhar"</tspan>)'
                f'<tspan class="blink">▌</tspan></text>')
    x, y, delay = x0, y + 38, .9
    for k, tok in enumerate(BIO):
        w = max(len(tok), 2) * 9.4 + 14
        if x + w > right:
            x, y = x0, y + 62
        body.append(f'<g class="chip" style="animation-delay:{delay:.2f}s">'
                    f'<rect x="{x}" y="{y:.0f}" width="{w:.0f}" height="30" rx="5" fill="{t["chips"][k % 6]}"/>'
                    f'<text x="{x + 7}" y="{y + 20:.0f}" font-size="15" fill="{ink}" xml:space="preserve">{esc(tok)}</text>'
                    f'<text x="{x + 7}" y="{y + 46:.0f}" font-size="11" fill="{ink}" fill-opacity=".5">{token_id(tok)}</text></g>')
        x += w + 6
        delay += .12
    return "".join(body), y + 62


HERO_TITLE = "Kedhar, tokenized"
HERO_DESC = ("An ASCII portrait of Kedhar starts as scrambled characters; a scan line sweeps down once and each row "
             "resolves into his face as it passes. Beside it the name KEDHAR draws itself and his bio appears as "
             "tokenizer chips: " + "".join(BIO))


def hero(t):
    W, H = 1200, 600
    css = f":root{{--accent:{t['accent']}}}" + PORTRAIT_CSS + HERO_CSS
    face, scan_css = portrait_svg(t, portrait(t, 96, 60), 690, 76, 5, 8.2, 8.4, start=.7, sweep=3.4)
    bio, _ = name_and_bio(t, 48, 120, .92, 20, 640)
    foot = (f'<text x="48" y="{H - 44}" font-size="14" fill="{t["ink"]}" fill-opacity=".6">'
            f'{len(BIO)} TOKENS · AI ENGINEER &amp; FULL-STACK DEVELOPER · MADANAPALLI, IN</text>')
    return svg(W, H, HERO_TITLE, HERO_DESC, css + scan_css,
               frame(t, W, H, "FIG. 01 — SELF, TOKENIZED", "kedhar.pages.dev") + face + bio + foot)


def hero_narrow(t):
    """Phone layout: portrait on top, then name and bio, at a width where the text stays readable on a phone."""
    W, m, cols, rows, cw = 440, 24, 72, 45, 5
    css = f":root{{--accent:{t['accent']}}}" + PORTRAIT_CSS + HERO_CSS
    face, scan_css = portrait_svg(t, portrait(t, cols, rows), (W - cols * cw) / 2, 70, cw, 8.2, 8.4, start=.7, sweep=3)
    bio, y = name_and_bio(t, m, 70 + 20 + rows * 8.2 + 28, .8, 14, W - m)
    H = round(y + 84)
    foot = "".join(f'<text x="{m}" y="{H - 58 + 22 * i}" font-size="13" fill="{t["ink"]}" fill-opacity=".6">{s}</text>'
                   for i, s in enumerate([f"{len(BIO)} TOKENS · MADANAPALLI, IN", "AI ENGINEER &amp; FULL-STACK DEVELOPER"]))
    return svg(W, H, HERO_TITLE, HERO_DESC, css + scan_css,
               frame(t, W, H, "FIG. 01 — SELF, TOKENIZED", "kedhar.pages.dev", m) + face + bio + foot)


# ---------------------------------------------------------------- project cards (built with the hero)

# Only facts the README already states publicly; private repos contribute nothing else.
PROJECTS = [
    dict(slug="21st", name="21st.dev catalog", url="https://21st.dev/@kedhareswer", link="21st.dev/@kedhareswer", kind="live",
         pitch="118 free React components, published on 21st.dev.",
         tags=["React", "TypeScript", "Tailwind", "shadcn/ui", "Three.js", "GSAP"], metric=("#1", "of 1,186 authors, Oct 2026")),
    dict(slug="brain", name="Kedhar Brain", url="https://kedhar-brain.vercel.app", link="kedhar-brain.vercel.app", kind="live",
         pitch="My notes as an agentic platform.", tags=["OKF bundle", "MCP tools", "Claude Managed Agents"]),
    dict(slug="thesisflow", name="ThesisFlow-AI", url="https://thesisflow-ai.vercel.app/", link="thesisflow-ai.vercel.app", kind="live",
         pitch="Research workspace for literature, writing and teams.", tags=["cited AI chat", "literature discovery", "team planning"]),
    dict(slug="quantumpdf", name="QuantumPDF", url="https://github.com/Kedhareswer/QuantumPDF_ChatApp_VectorDB",
         link="github.com/Kedhareswer/QuantumPDF…", kind="repo", pitch="Chat with documents, with hybrid search and citations.",
         tags=["TypeScript", "RAG", "vector DB", "hybrid search"], metric=("19+", "LLM providers")),
    dict(slug="chess", name="LLM Agentic Chess", url="https://llm-chess-agentic.vercel.app/", link="llm-chess-agentic.vercel.app",
         kind="live", pitch="LLMs play each other in validated chess matches.", tags=["LLM agents", "move validation", "ELO ratings"]),
    dict(slug="portfolio", name="kedhar.pages.dev", url="https://kedhar.pages.dev", link="kedhar.pages.dev", kind="live",
         pitch="Work reel, case studies and a chatbot that answers as me.", tags=["portfolio", "case studies", "chatbot"]),
]

CARD_CSS = (f".chip{{animation:chip .45s {EASE} both}}@keyframes chip{{from{{opacity:0;transform:translateY(8px)}}}}"
            ".dot{animation:pulse 2.4s ease-in-out infinite}@keyframes pulse{50%{opacity:.25}}")


def wrap(text, width):
    lines, line = [], ""
    for word in text.split():
        if line and len(line) + 1 + len(word) > width:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line]


def project_card(t, i, p, narrow=False):
    """One project as a card: number and status, name, pitch, tags as chips, a headline number, the link."""
    ink, accent = t["ink"], t["accent"]
    W, m = (440, 24) if narrow else (1200, 48)
    head = f"PROJECT {i + 1:02d} / {len(PROJECTS):02d}"
    body = [f'<text x="{m}" y="44" font-size="13" fill="{ink}" fill-opacity=".6">{head}</text>',
            f'<circle class="dot" cx="{W - m - 4}" cy="39.5" r="4" fill="{accent if p["kind"] == "live" else ink}"/>',
            f'<text x="{W - m - 16}" y="44" text-anchor="end" font-size="13" fill="{ink}" fill-opacity=".6">{p["kind"].upper()}</text>',
            f'<line x1="{m}" y1="58" x2="{W - m}" y2="58" stroke="{t["rule"]}" stroke-opacity=".2"/>']
    y = 102 if not narrow else 96
    body.append(f'<text x="{m}" y="{y}" font-size="{26 if narrow else 34}" font-weight="700" fill="{ink}">{esc(p["name"])}</text>')
    for k, line in enumerate(wrap(p["pitch"], 46 if narrow else 120)):
        y += 30 if k == 0 else 22
        body.append(f'<text x="{m}" y="{y}" font-size="{14 if narrow else 16}" fill="{ink}" fill-opacity=".75">{esc(line)}</text>')
    x, y, delay = m, y + 16, .1
    right = W - m if narrow else 820
    for k, tag in enumerate(p["tags"]):
        w = len(tag) * 8.4 + 16
        if x + w > right:
            x, y = m, y + 36
        body.append(f'<g class="chip" style="animation-delay:{delay:.2f}s"><rect x="{x}" y="{y}" width="{w:.0f}" height="28" rx="5" '
                    f'fill="{t["chips"][(k + i) % 6]}"/><text x="{x + 8}" y="{y + 19}" font-size="14" fill="{ink}">{esc(tag)}</text></g>')
        x, delay = x + w + 6, delay + .08
    y += 28
    if narrow:
        if p.get("metric"):
            v, label = p["metric"]
            y += 44
            body.append(f'<text x="{m}" y="{y}" font-size="26" font-weight="700" fill="{accent}">{esc(v)}'
                        f'<tspan font-size="12" font-weight="400" letter-spacing="1" fill="{ink}" fill-opacity=".6" dx="10">{esc(label.upper())}</tspan></text>')
        y += 36
        body.append(f'<text x="{m}" y="{y}" font-size="13" fill="{ink}" fill-opacity=".6">{esc(p["link"])} ↗</text>')
        H = y + 28
    else:
        H = max(y + 34, 214)
        if p.get("metric"):
            v, label = p["metric"]
            body += [f'<text x="{W - m}" y="112" text-anchor="end" font-size="44" font-weight="700" fill="{accent}">{esc(v)}</text>',
                     f'<text x="{W - m}" y="136" text-anchor="end" font-size="12" letter-spacing="1" fill="{ink}" fill-opacity=".6">{esc(label.upper())}</text>']
        body.append(f'<text x="{W - m}" y="{H - 30}" text-anchor="end" font-size="13" fill="{ink}" fill-opacity=".6">{esc(p["link"])} ↗</text>')
    desc = f'{p["name"]}: {p["pitch"]} ' + (f'{p["metric"][0]} {p["metric"][1]}. ' if p.get("metric") else "") + ", ".join(p["tags"]) + "."
    return svg(W, round(H), p["name"], desc, CARD_CSS, f'<rect width="{W}" height="{round(H)}" rx="6" fill="{t["paper"]}"/>' + "".join(body))


def write_projects():
    for i, p in enumerate(PROJECTS):
        write(f"project-{p['slug']}", project_card, i, p)
        write(f"project-{p['slug']}-narrow", lambda t, i, p: project_card(t, i, p, narrow=True), i, p)


# ---------------------------------------------------------------- training log (daily Action)

def api(url, token, data=None):
    req = urllib.request.Request(url, data=json.dumps(data).encode() if data else None,
                                 headers={"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
                                          "User-Agent": USER})
    for attempt in range(6):
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.load(r)
        except urllib.error.HTTPError as e:
            # the Actions token hits the search rate limit quickly; wait it out instead of failing the run
            if e.code not in (403, 429) or attempt == 5:
                raise
            reset = e.headers.get("X-RateLimit-Reset")
            wait = int(e.headers.get("Retry-After") or (int(reset) - time.time() + 2 if reset else 60))
            time.sleep(min(max(wait, 5), 120))


def fetch_training(token, today):
    # The contribution calendar API reports 0 for this account, so count public commits via search instead.
    start = today - dt.timedelta(days=371)
    shas, counts = set(), {}
    m = dt.date(start.year, start.month, 1)
    while m <= today:
        nxt = dt.date(m.year + m.month // 12, m.month % 12 + 1, 1)
        q = f"author:{USER} committer-date:{m}..{nxt - dt.timedelta(days=1)} is:public"  # public only, whatever the token can see
        for page in range(1, 11):  # shortcut: search caps at 1,000 commits per month; split by week if a month ever exceeds it
            res = api("https://api.github.com/search/commits?" + urllib.parse.urlencode(
                {"q": q, "per_page": 100, "page": page}), token)
            for it in res["items"]:
                if it["sha"] not in shas:
                    shas.add(it["sha"])
                    day = dt.date.fromisoformat(it["commit"]["committer"]["date"][:10])
                    counts[day] = counts.get(day, 0) + 1
            time.sleep(6)  # stay under the search rate limit
            if len(res["items"]) < 100:
                break
        m = nxt
    repos = api("https://api.github.com/graphql", token, {"query": f"""{{user(login:"{USER}"){{repositories(
        ownerAffiliations:OWNER,privacy:PUBLIC,first:100,orderBy:{{field:STARGAZERS,direction:DESC}})
        {{totalCount nodes{{stargazerCount}}}}}}}}"""})["data"]["user"]["repositories"]
    return {"counts": {d.isoformat(): n for d, n in sorted(counts.items())}, "repos": repos["totalCount"],
            "stars": sum(n["stargazerCount"] for n in repos["nodes"]), "today": today.isoformat()}


def streaks(counts, today):
    cur = 0
    d = today if counts.get(today) else today - dt.timedelta(days=1)  # today may still be empty
    while counts.get(d):
        cur, d = cur + 1, d - dt.timedelta(days=1)
    best = run = 0
    for i in range(365, -1, -1):
        run = run + 1 if counts.get(today - dt.timedelta(days=i)) else 0
        best = max(best, run)
    return cur, best


GLYPHS = [(0, "·", .18), (1, ":", .5), (3, "+", .75), (6, "x", 1), (10, "#", 1)]  # (min commits, glyph, opacity)


def summarize(data):
    """Everything the activity cards draw: one glyph level per day for 53 weeks, plus the totals."""
    today = dt.date.fromisoformat(data["today"])
    counts = {dt.date.fromisoformat(k): v for k, v in data["counts"].items()}
    first = today - dt.timedelta(days=today.isoweekday() % 7 + 52 * 7)  # Sunday, 53 columns ago
    days = [first + dt.timedelta(days=i) for i in range((today - first).days + 1)]
    cur, best = streaks(counts, today)
    return {"today": today.isoformat(), "first": first.isoformat(),
            "levels": "".join(str(max(i for i, (lo, _, _) in enumerate(GLYPHS) if counts.get(d, 0) >= lo)) for d in days),
            "year": sum(n for d, n in counts.items() if d >= first), "cur": cur, "best": best,
            "stars": data["stars"], "repos": data["repos"]}


def training(t, s, narrow=False):
    """The year as a grid of characters. Wide: 53 weeks with the totals beside it. Narrow (phones): the last 26 weeks, totals below."""
    today, first = dt.date.fromisoformat(s["today"]), dt.date.fromisoformat(s["first"])
    W, m, weeks, H = (440, 24, 26, 500) if narrow else (1200, 48, 53, 330)
    cw, ch, gx, gy = 14.6, 22, m, 118
    skip = 53 - weeks  # narrow drops the oldest columns
    css = (".c{animation:fade .4s ease-out both}@keyframes fade{from{opacity:0}}"
           f".scan{{animation:scan 9s linear 2s infinite both}}@keyframes scan{{from{{transform:translateX(0)}}to{{transform:translateX({weeks * cw:.0f}px)}}}}")
    title = "ACTIVITY · LAST 6 MONTHS" if narrow else "ACTIVITY · PUBLIC COMMITS, LAST 12 MONTHS"
    body = [frame(t, W, H, title, f"updated {today}", m)]
    for col in range(weeks):
        cells = []
        for row in range(7):
            i = (col + skip) * 7 + row
            if i >= len(s["levels"]):
                break
            _, g, o = GLYPHS[int(s["levels"][i])]
            fill = t["accent"] if g == "#" else t["ink"]
            cells.append(f'<text x="{gx + col * cw:.1f}" y="{gy + row * ch}" font-size="15" fill="{fill}" fill-opacity="{o}">{g}</text>')
        start = first + dt.timedelta(days=(col + skip) * 7)
        if start.day <= 7:
            cells.append(f'<text x="{gx + col * cw:.1f}" y="{gy - 26}" font-size="12" fill="{t["ink"]}" fill-opacity=".5">{start.strftime("%b").upper()}</text>')
        body.append(f'<g class="c" style="animation-delay:{col * .025:.3f}s">{"".join(cells)}</g>')
    body.append(f'<rect class="scan" x="{gx - 3}" y="{gy - 16}" width="{cw:.0f}" height="{7 * ch}" fill="{t["accent"]}" fill-opacity=".12"/>')
    cur, best = s["cur"], s["best"]
    stats = [(f"{s['year']:,}", "commits, 12 mo" if narrow else "commits"), (f"{cur} day{'s' * (cur != 1)}", "current streak"),
             (f"{best} days", "longest streak"), (f"{s['stars']}", "stars")]
    for k, (v, label) in enumerate(stats):
        # 26px keeps "168 days" (~125px wide in mono) clear of the next column even at 3-digit streaks
        x, y = (m + (k % 2) * 200, 300 + (k // 2) * 82) if narrow else (868 + (k % 2) * 150, 128 + (k // 2) * 82)
        body += [f'<text x="{x}" y="{y}" font-size="26" font-weight="700" fill="{t["accent"] if k == 0 else t["ink"]}">{v}</text>',
                 f'<text x="{x}" y="{y + 22}" font-size="12" letter-spacing="1" fill="{t["ink"]}" fill-opacity=".6">{label.upper()}</text>']
    key = "· 0   : 1-2   + 3-5   x 6-9   # 10+"
    lines = ([f"One character per day · {s['repos']} public repos", key] if narrow else
             [f"One character per day, denser = more commits:  {key}   · {s['repos']} public repos"])
    for i, line in enumerate(reversed(lines)):
        body.append(f'<text x="{gx}" y="{H - 40 - 22 * i}" font-size="13" fill="{t["ink"]}" fill-opacity=".6">{line}</text>')
    span = "6 months" if narrow else "12 months"
    return svg(W, H, "Activity", f"Public commits over the last {span} drawn as a grid of characters: {s['year']} commits in 12 months, "
               f"current streak {cur} day{'s' * (cur != 1)}, longest streak {best} day{'s' * (best != 1)}, {s['stars']} stars, {s['repos']} public repos.",
               css, "".join(body))


def write(name, fn, *args):
    OUT.mkdir(exist_ok=True)
    for theme, t in THEMES.items():
        (OUT / f"{name}-{theme}.svg").write_text(fn(t, *args), encoding="utf-8")


def write_training(s):
    write("training", training, s)
    write("training-narrow", lambda t, s: training(t, s, narrow=True), s)
    (OUT / "training.json").write_text(json.dumps(s, indent=1) + "\n", encoding="utf-8")  # lets the cards be redrawn offline


if __name__ == "__main__":
    if sys.argv[1:] == ["training"]:
        write_training(summarize(fetch_training(os.environ["GITHUB_TOKEN"], dt.datetime.now(dt.timezone.utc).date())))
    elif sys.argv[1:] == ["training", "--cached"]:
        write_training(json.loads((OUT / "training.json").read_text(encoding="utf-8")))
    else:
        write("hero", hero)
        write("hero-narrow", hero_narrow)
        write_projects()
    print("done")
