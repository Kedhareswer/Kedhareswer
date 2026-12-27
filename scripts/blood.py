"""Draws the profile README in the look of kedhar-brain.pages.dev.

    python scripts/build.py                     every image and README.md (needs Pillow, numpy, fonttools, brotli)
    python scripts/build.py training --cached   only the images with live numbers, from assets/training.json

Everything is 846 wide, the width of GitHub's README column, so one dot of the dot screen is one pixel.
The vessels run from image to image: align="top" in the README removes the gaps GitHub would leave between rows."""
import base64, io, json, math, random
import re
from pathlib import Path
import numpy as np
from PIL import Image, ImageFilter
from fontTools.ttLib import TTFont
from fontTools import subset
from fontTools.pens.svgPathPen import SVGPathPen
from fontTools.pens.boundsPen import BoundsPen
from fontTools.pens.transformPen import TransformPen

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "assets" / "blood"
SRC = FONTS = OUT / "src"
W, M = 846, 28
GROUND, GHOST, RED, HOT, BONE, DIM, RULE = "#0a0a0a", "#1c1a19", "#dc1f3a", "#ff4258", "#e3e1dd", "#a2a2a2", "#333130"
T = 431  # where the artery leaves the portrait and runs down the page
EASE = "cubic-bezier(.22,1,.36,1)"
esc = lambda s: s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
f1 = lambda v: f"{v:.1f}".rstrip("0").rstrip(".")


def font_css(text):
    o = subset.Options(); o.flavor = "woff2"; o.layout_features = ["*"]
    f = subset.load_font(str(FONTS / "openmono-kinky-400.woff2"), o)
    s = subset.Subsetter(o); s.populate(text="".join(sorted(set(text)))); s.subset(f)
    f.recalcTimestamp = False  # same text, same file: the daily job only commits real changes
    b = io.BytesIO(); f.flavor = "woff2"; f.save(b)
    return ("@font-face{font-family:OM;src:url(data:font/woff2;base64," + base64.b64encode(b.getvalue()).decode() + ")}"
            "text{font-family:OM,'Courier New',monospace;white-space:pre}")


def svg(w, h, title, css, body, text="", x0=0):
    return (f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="{f1(x0)} 0 {f1(w)} {h}" width="{f1(w)}" height="{h}" role="img" aria-label="{esc(title)}">'
            f'<style>{font_css(text) if text else ""}{css}@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.pulse{{opacity:0}}}}</style>'
            f'<rect x="{f1(x0)}" width="{f1(w)}" height="{h}" fill="{GROUND}"/>{body}</svg>\n')


def png(im, colors=24):
    a = im.getchannel("A"); g = im.getchannel("L") if "L" in im.getbands() else im.convert("L")
    q = g.point(lambda v: round(v / 255 * (colors - 1)) * 255 // (colors - 1))
    b = io.BytesIO(); Image.merge("LA", (q, a)).save(b, "PNG", optimize=True)
    return "data:image/png;base64," + base64.b64encode(b.getvalue()).decode()


def screen(v, alpha, seed=3, spark=.62):
    """Print tones (0..1, one value per 2x2 block) through the brain's one-pixel dot screen."""
    r = np.random.default_rng(seed)
    v = np.clip(v * (.78 + .44 * r.random(v.shape)), 0, 1)
    white = v > spark + .4 * r.random(v.shape)
    t = np.minimum(1, 1.12 * v ** .78)
    dot, gap = 10 + 225 * t, 9 + 110 * t * t
    h, w = v.shape; o = np.zeros((h * 2, w * 2))
    o[::2, ::2] = o[1::2, 1::2] = np.where(white, 245, dot); o[::2, 1::2] = o[1::2, ::2] = np.where(white, 245, gap)
    a = np.repeat(np.repeat(alpha, 2, 0), 2, 1)
    return Image.merge("LA", (Image.fromarray(o.astype("uint8")), Image.fromarray((a * 255).astype("uint8"))))


# ---------------------------------------------------------------- vessels
def smooth(pts):
    d = f"M{f1(pts[0][0])} {f1(pts[0][1])}"
    for i in range(len(pts) - 1):
        a, b, c, e = pts[max(0, i - 1)], pts[i], pts[i + 1], pts[min(len(pts) - 1, i + 2)]
        d += "C" + " ".join(f1(v) for v in (b[0] + (c[0] - a[0]) / 6, b[1] + (c[1] - a[1]) / 6, c[0] - (e[0] - b[0]) / 6, c[1] - (e[1] - b[1]) / 6, *c))
    return d


def colonize(root, points, blocked, step=5, near=9, far=70, limit=900):
    """Space colonisation: vessels grow towards points that still need blood."""
    nodes, parent, left = [np.array(root, float)], [-1], np.array(points, float)
    for _ in range(limit):
        if not len(left): break
        N = np.array(nodes); d = np.linalg.norm(left[:, None] - N[None], axis=2); who = d.argmin(1); dist = d.min(1)
        grew = False
        for i in np.unique(who[dist < far]):
            v = left[(who == i) & (dist < far)] - N[i]; v = (v / np.linalg.norm(v, axis=1)[:, None]).sum(0); l = np.linalg.norm(v)
            if l < 1e-6: continue
            base = math.atan2(v[1], v[0])
            for turn in (0, .5, -.5, 1, -1, 1.5, -1.5):
                p = N[i] + step * np.array([math.cos(base + turn), math.sin(base + turn)])
                if not blocked(p) and np.linalg.norm(N - p, axis=1).min() > step * .55:
                    nodes.append(p); parent.append(int(i)); grew = True; break
        N = np.array(nodes); left = left[np.linalg.norm(left[:, None] - N[None], axis=2).min(1) > near]
        if not grew: break
    return nodes, parent


def vessels(nodes, parent, cap=4.2, tip=.55, power=2.35, start=0., speed=170., skip=lambda p: False):
    """Outlines first, then the red, each piece growing out of the one before it."""
    n = len(nodes); kids = [[] for _ in range(n)]
    for i in range(1, n): kids[parent[i]].append(i)
    r = [0.] * n; far = [0.] * n
    for i in reversed(range(n)): r[i] = sum(r[k] ** power for k in kids[i]) ** (1 / power) if kids[i] else tip
    top = max(r); r = [min(cap, x * max(1, .62 * cap / top) if x > tip * 1.5 else x) for x in r]
    for i in range(1, n): far[i] = far[parent[i]] + float(np.linalg.norm(nodes[i] - nodes[parent[i]]))
    pieces, todo = [], [(0, None)]
    while todo:
        i, before = todo.pop(); chain = [before, i] if before is not None else [i]
        while kids[i]:
            ks = sorted(kids[i], key=lambda k: -r[k]); todo += [(k, i) for k in ks[1:]]; i = ks[0]; chain.append(i)
        if len(chain) < 3 and before is not None: continue
        for a in range(0, len(chain) - 1, 10):
            c = chain[a:a + 11]
            if len(c) > 1: pieces.append((smooth([nodes[k] for k in c]), 2 * sum(r[k] for k in c[1:]) / len(c[1:]), start + far[c[0]] / speed, max(.28, (far[c[-1]] - far[c[0]]) / speed)))
    line = lambda d, w, at, t, c, o: f'<path class="v" pathLength="1" d="{d}" stroke="{c}" stroke-width="{w:.2f}"{o} style="animation-delay:{at:.2f}s;animation-duration:{t:.2f}s"/>'
    body = "".join(line(d, w + 2.6, at, t, GROUND, "") for d, w, at, t in pieces if w > 1.3)
    body += "".join(line(d, w, at, t, RED, "" if w > 1.6 else ' stroke-opacity=".72"') for d, w, at, t in pieces)
    return f'<g fill="none" stroke-linecap="round">{body}</g>', far, r


VCSS = ".v{stroke-dasharray:1 2;animation:grow .4s linear both}@keyframes grow{0%{stroke-dashoffset:1;opacity:0}4%{opacity:1}100%{stroke-dashoffset:0;opacity:1}}"


def twig(rng, x, y, ang, length, w):
    pts = [(x, y)]
    for _ in range(int(length / 7)): ang += rng.uniform(-.42, .42); x += 7 * math.cos(ang); y += 7 * math.sin(ang); pts.append((x, y))
    return f'<path d="{smooth(pts)}" stroke-width="{w}"/>', pts, ang


def sight(x, y, r=11):
    t = "".join(f'M{f1(x + (r - 4) * a)} {f1(y + (r - 4) * b)}L{f1(x + (r + 5) * a)} {f1(y + (r + 5) * b)}' for a, b in ((1, 0), (0, 1), (-1, 0), (0, -1)))
    ring = f'M{f1(x - r)} {f1(y)}a{r} {r} 0 1 0 {2 * r} 0a{r} {r} 0 1 0 {-2 * r} 0'
    return "".join(f'<path d="{ring}{t}" fill="none" stroke="{c}" stroke-width="{w}"/>' for c, w in ((GROUND, 6), (RED, 2.2))) + f'<circle cx="{f1(x)}" cy="{f1(y)}" r="3.6" fill="{HOT}"/>'


# ---------------------------------------------------------------- hero
HERO_H = 590
SCALE, HEAD_X, TOP_Y = .57, 362, 142   # photo pixels to page pixels, the head's middle in the photo, where the photo's row 282 lands
PX0, PY0, PX1, PY1 = 104, 282, 672, 1068


def portrait():
    im = Image.open(ROOT / "Assests" / "me.png").convert("RGB").crop((PX0, PY0, PX1, PY1)); w, h = im.size
    a = np.asarray(im.filter(ImageFilter.BoxBlur(3)), float); R, G, B = a[..., 0], a[..., 1], a[..., 2]
    cand = (R > 30) & (G < .18 * R + 2) & (B >= .055 * R)
    Y, X = np.mgrid[0:h, 0:w]; Y += PY0; X += PX0
    cand[(Y > 905) & (X > np.interp(Y, [905, 960, 1010, 1068], [262, 206, 164, 148]))] = False   # the shirt picks up red light too
    # only the backdrop that touches the edge
    from PIL import ImageDraw
    m = Image.fromarray((cand * 255).astype("uint8")).copy(); pad = Image.new("L", (w + 2, h + 2), 255); pad.paste(m, (1, 1))
    pad.paste(0, (1, h + 1, w + 2, h + 2))
    ImageDraw.floodfill(pad, (0, 0), 128); bg = np.asarray(pad)[1:-1, 1:-1] == 128
    fg = Image.fromarray(((~bg) * 255).astype("uint8")).filter(ImageFilter.MedianFilter(7))
    cw, ch = round(w * SCALE / 2), round(h * SCALE / 2)
    rgb = np.asarray(im.resize((cw, ch), Image.LANCZOS), float) / 255
    al = np.asarray(fg.resize((cw, ch), Image.BOX)) > 127
    g = .42 * rgb[..., 0] + .5 * rgb[..., 1] + .08 * rgb[..., 2]
    yy, xx = np.mgrid[0:ch, 0:cw]; sy, sx = yy * 2 / SCALE + PY0, xx * 2 / SCALE + PX0
    collar = 905 - .5 * np.clip(sx - 250, 0, 240)       # the shirt starts under this line
    head = al & (sy < collar)
    lo, hi = np.percentile(g[head], [2, 98.5]); v = np.clip((g - lo) / (hi - lo), 0, 1) ** .82
    soft = np.asarray(Image.fromarray((v * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(1.6)), float) / 255
    v = np.clip(v + .9 * (v - soft), 0, 1) * .9 + .015
    sh = np.clip((g - .01) / .16, 0, 1) ** .8 * .42 + .03
    v = np.where(sy < collar, v, sh)
    fade = np.clip((PX1 - 6 - sx) / 120, 0, 1) * np.clip((PY1 - sy) / 150, 0, 1)
    v = np.where(sy < 760, v, v * fade)
    r = np.random.default_rng(5).random(al.shape); al2 = al & ((sy < 760) | (r < fade * 1.6))
    return screen(v, al2.astype(float), spark=.74), al, head


def glyphs(text, size):
    f = TTFont(FONTS / "anton.woff2"); gs, cm, k = f.getGlyphSet(), f.getBestCmap(), size / f["head"].unitsPerEm
    x, out = 0, []
    bp = BoundsPen(gs)
    for c in text:
        p = SVGPathPen(gs, lambda v: f1(v)); g = gs[cm[ord(c)]]
        g.draw(TransformPen(p, (k, 0, 0, -k, x, 0))); g.draw(TransformPen(bp, (k, 0, 0, -k, x, 0))); out.append(p.getCommands()); x += g.width * k
    return out, bp.bounds


def hero():
    im, al, head = portrait(); ph, pw = al.shape
    px, py = round(W / 2 - (HEAD_X - PX0) * SCALE), TOP_Y
    base = Image.fromarray((head * 255).astype("uint8")); grown = np.asarray(base.filter(ImageFilter.MaxFilter(5))) > 0
    body = al
    def cellof(p): return int((p[1] - py) / 2), int((p[0] - px) / 2)
    def at(mask, p):
        j, i = cellof(p); return 0 <= j < ph and 0 <= i < pw and mask[j, i]
    blocked = lambda p: at(grown, p) or p[0] < 14 or p[0] > W - 14 or p[1] < 10 or p[1] > HERO_H - 8 or (p[0] < 262 and p[1] > 318) or (p[0] > 640 and p[1] > 318)
    rng = random.Random(11); pts = []
    dist = {}
    hx, hy = W / 2, py + 130
    while len(pts) < 520:
        p = (rng.uniform(120, W - 120), rng.uniform(40, HERO_H - 30))
        if blocked(p): continue
        e = math.hypot((p[0] - hx) / 1.12, p[1] - hy); on = at(body, p)
        keep = .5 if on else math.exp(-max(0, e - 128) / 62)
        if rng.random() < keep: pts.append(p)
    root = (T, HERO_H - 78)
    nodes, parent = colonize(root, pts, blocked)
    veins, far, r = vessels(nodes, parent, cap=4.4, start=1.4, speed=180)
    # the artery out of the heart, down the page
    down = [(T, HERO_H - 78), (T - 5, HERO_H - 56), (T + 4, HERO_H - 32), (T, HERO_H - 12), (T, HERO_H + 6)]
    art = "".join(f'<path class="v" pathLength="1" d="{smooth(down)}" stroke="{c}" stroke-width="{w}" fill="none" style="animation-delay:1.2s;animation-duration:.4s"/>' for c, w in ((GROUND, 11), (RED, 7.6)))
    # name
    _, b = glyphs("KEDHAR", 100); size = 100 * (W - 2 * M) / (b[2] - b[0]); gl, b = glyphs("KEDHAR", size); cap = b[3] - b[1]
    ty = M - b[1]; tx = M - b[0]; d = "".join(gl)
    wave = "M0 0" + "".join(f"Q{x + 26} {-9 if k % 2 else 9} {x + 52} 0" for k, x in enumerate(range(0, W, 52))) + f"V{cap + 60:.0f}H0Z"
    name = (f'<defs><filter id="ink" x="-2%" y="-4%" width="104%" height="108%" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency=".045 .08" numOctaves="3" seed="4"/><feDisplacementMap in="SourceGraphic" scale="5" xChannelSelector="R" yChannelSelector="G"/></filter>'
            f'<filter id="ink2" x="-6%" y="-20%" width="112%" height="140%" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency=".07 .16" numOctaves="2" seed="9"/><feDisplacementMap in="SourceGraphic" scale="4" xChannelSelector="R" yChannelSelector="G"/></filter>'
            f'<radialGradient id="st"><stop stop-color="#6e0a1c" stop-opacity=".3"/><stop offset="1" stop-color="#6e0a1c" stop-opacity="0"/></radialGradient>'
            f'<clipPath id="lv"><path class="lv" d="{wave}" transform="translate(0 {M - 14})"/></clipPath></defs>'
            f'<ellipse cx="60" cy="400" rx="240" ry="190" fill="url(#st)"/><ellipse cx="800" cy="330" rx="200" ry="200" fill="url(#st)" opacity=".7"/>'
            f'<g filter="url(#ink)"><path class="gh" transform="translate({tx:.1f} {ty:.1f})" d="{d}" fill="{GHOST}"/></g>'
            f'<g clip-path="url(#lv)"><g filter="url(#ink)"><path transform="translate({tx:.1f} {ty:.1f})" d="{d}" fill="{RED}"/></g></g>')
    # callouts: what I build, each on a vessel's end
    labels = ["LLM apps", "RAG pipelines", "Computer vision", "Full-stack"]
    lx, ys, cs, used = 676, [352, 396, 440, 484], "", []
    kids = set(parent); tips = [i for i in range(len(nodes)) if i not in kids and 580 < nodes[i][0] < 652]
    for k, (s, y) in enumerate(zip(labels, ys)):
        ok = [i for i in tips if all(np.linalg.norm(nodes[i] - nodes[j]) > 34 for j in used)] or tips
        i = min(ok, key=lambda i: abs(nodes[i][1] - y) + .25 * abs(nodes[i][0] - 600)); used.append(i); x, yy = nodes[i]
        run = min(abs(y - yy), lx - 8 - x - 12); bend = x + max(0, run)
        p = f"M{f1(x)} {f1(yy)}L{f1(bend)} {y}H{lx - 8}"
        cs += (f'<g class="co" style="animation-delay:{4.2 + k * .16:.2f}s"><path d="{p}" fill="none" stroke="{GROUND}" stroke-width="5"/><path d="{p}" fill="none" stroke="{BONE}" stroke-width="1.5"/>'
               f'<circle cx="{f1(x)}" cy="{f1(yy)}" r="7" fill="{GROUND}"/><circle cx="{f1(x)}" cy="{f1(yy)}" r="4" fill="{BONE}"/><text x="{lx}" y="{y + 5}" font-size="15" fill="{BONE}">{s}</text></g>')
    # lede
    lede = ["AI engineer and full-stack", "developer in India.", None, "authors on 21st.dev.", "I build agents that ship."]
    ly = 402; body_t = ""
    for k, s in enumerate(lede):
        y = ly + k * 25
        if s is None:
            body_t += f'<rect x="{M}" y="{y - 16}" width="98" height="22" rx="2" fill="{RED}" filter="url(#ink2)"/><text x="{M + 7}" y="{y}" font-size="15" fill="{GROUND}" stroke="{GROUND}" stroke-width=".5">RANKED #1</text><text x="{M + 107}" y="{y}" font-size="15" fill="{BONE}">of 1,186</text>'
        else: body_t += f'<text x="{M}" y="{y}" font-size="15" fill="{BONE}">{s}</text>'
    # a heartbeat that keeps travelling once everything has grown
    chain = lambda i: (chain(parent[i]) if parent[i] >= 0 else []) + [i]
    ends = sorted((i for i in range(len(nodes)) if i not in kids), key=lambda i: -far[i]); pick = []
    for i in ends:
        if all(np.linalg.norm(nodes[i] - nodes[j]) > 90 for j in pick): pick.append(i)
        if len(pick) == 9: break
    beat = "".join(f'<path class="pulse" pathLength="1" d="{smooth([nodes[k] for k in chain(i)][::2] + [nodes[i]])}" style="animation-delay:{5 + (k % 3) * .12:.2f}s"/>' for k, i in enumerate(pick))
    beat += f'<path class="pulse" pathLength="1" d="{smooth(down)}" style="animation-delay:5s"/>'
    css = (VCSS + f".lv{{animation:lv 1.9s cubic-bezier(.45,.05,.3,1) .6s both}}@keyframes lv{{from{{transform:translateY({cap + M + 30:.0f}px)}}}}"
           f".po{{animation:po .5s ease-out .1s both}}@keyframes po{{from{{opacity:0}}}}.co{{animation:po .5s ease-out both}}.le{{animation:po .6s ease-out .9s both}}"
           f".pulse{{fill:none;stroke:{HOT};stroke-width:2.4;stroke-linecap:round;stroke-dasharray:.05 2;stroke-dashoffset:.06;animation:pulse 3.6s cubic-bezier(.3,.1,.5,1) infinite both}}"
           "@keyframes pulse{0%{stroke-dashoffset:.06;opacity:0}6%{opacity:1}48%{opacity:.9}62%{opacity:0}72%,100%{stroke-dashoffset:-1.02;opacity:0}}")
    pic = f'<image class="po" x="{px}" y="{py}" width="{pw * 2}" height="{ph * 2}" href="{png(im)}" style="image-rendering:pixelated"/>'
    txt = "".join(labels) + "".join(s or "RANKED #1 of 1,186" for s in lede)
    print("hero: nodes", len(nodes), "name", round(cap), "tall, portrait", px, py, pw * 2, ph * 2)
    return svg(W, HERO_H, "Kedhar. AI engineer and full-stack developer in India, ranked #1 of 1,186 authors on 21st.dev. I build LLM apps, RAG pipelines, computer vision and full-stack agents that ship.",
               css, name + pic + art + veins + beat + f'<g class="le">{body_t}</g>' + cs, txt)


# ---------------------------------------------------------------- projects
CARDS = [dict(slug="21st", name="21st.dev catalog", url="https://21st.dev/@kedhareswer", text=["361 React components and", "80 full-page templates."]),
         dict(slug="agentdesk", name="Agent Desk", url="https://github.com/Kedhareswer/Agent-desk", text=["Hold Ctrl+Alt, speak, let go.", "A voice AI for Windows."]),
         dict(slug="chess", name="LLM Agentic Chess", url="https://llm-chess-agentic.vercel.app/", text=["Language models play chess,", "rated by ELO."]),
         dict(slug="thesisflow", name="ThesisFlow-AI", url="https://thesisflow-ai.vercel.app/", text=["Cited AI chat, literature", "search and team planning."]),
         dict(slug="brain", name="Blood Brain", url="https://kedhar-brain.pages.dev", text=["My second brain, rewritten", "in Blood. Ask it anything."]),
         dict(slug="quantumpdf", name="QuantumPDF", url="https://github.com/Kedhareswer/QuantumPDF_ChatApp_VectorDB", text=["Chat with your documents,", "with hybrid search."])]
CW, CARD_H, BUS, OBJ, FOOT = 282, 330, 22, 176, 236
PERIOD = 15


def thing(slug, hmax, wmax=214):
    if slug == "brain": im = Image.open(SRC / "brain.png").convert("RGBA"); im = im.crop(im.getbbox()); return Image.merge("LA", (im.convert("L").point(lambda v: round(255 * (v / 255) ** .68)), im.getchannel("A")))
    im = Image.open(ROOT / "assets" / "cards" / f"obj-{slug}.png").convert("RGBA"); im = im.crop(im.getchannel("A").point(lambda v: 255 * (v > 90)).getbbox())
    k = min(hmax / im.height, wmax / im.width); cw, ch = max(1, round(im.width * k / 2)), max(1, round(im.height * k / 2))
    s = im.resize((cw, ch), Image.LANCZOS); a = np.asarray(s.getchannel("A")) > 120; g = np.asarray(s.convert("L"), float) / 255
    lo, hi = np.percentile(g[a], [3, 97]); v = np.clip((g - lo) / max(.05, hi - lo), 0, 1) ** 1.05
    yy, xx = np.mgrid[0:ch, 0:cw]; v = v * (1.02 - .3 * xx / cw - .22 * yy / ch) + .03
    return screen(v, a.astype(float), 7)


def row(r):
    """The whole row's vessels, drawn once; every card shows its own third."""
    rng = random.Random(21 + r); feed = T if r == 0 else 274; seg = []; tw = ""
    mids = [CW * c + CW / 2 for c in range(3)]
    ends = []
    for c in range(3):
        im = ITEMS[r * 3 + c]; top = FOOT - im.height; dy = int(min(26, im.height * .16)); xs = np.flatnonzero(np.asarray(im.getchannel("A"))[dy] > 0)
        ends.append((mids[c] - im.width / 2 + (float(xs.min() + xs.max()) / 2 if len(xs) else im.width / 2), top + dy))   # the middle of the object where the vessel meets it
    wob = lambda x: BUS + 3.5 * math.sin(x / 31 + r)
    lo, hi = min(feed, mids[0]), max(feed, mids[2])
    paths = []
    for c, (ex, ey) in enumerate(ends):
        x0 = feed; sgn = 1 if ex > x0 else -1; pts = [(feed, -6), (feed, 2)]
        if abs(ex - x0) > 24:
            xs = np.arange(x0 + sgn * 14, ex - sgn * 40, sgn * 20); pts += [(float(x), wob(x)) for x in xs] + [(ex - sgn * 14, BUS + 11)]
        pts += [(ex - sgn * 1, max(BUS + 26, ey - 14)), (ex, ey)]
        paths.append(pts)
    if r == 0: thru = [(feed, 2), (feed - 16, wob(feed - 16))] + [(float(x), wob(x)) for x in np.arange(feed - 36, 286, -20)] + [(276, BUS + 12), (272, 70), (276, 140), (271, 210), (275, 280), (274, CARD_H), (274, CARD_H + 6)]
    base = [(p, 4.2) for p in paths] + ([(thru, 6)] if r == 0 else [])
    for x in np.arange(lo + 30, hi - 20, 33):
        if abs(x - feed) < 26 or min(abs(x - m) for m in mids) < 30: continue
        up = rng.random() < .35; a = (-1 if up else 1) * rng.uniform(.6, 1.5) * 1.0
        t, tp, ang = twig(rng, float(x), wob(x), a, 16 if up else rng.uniform(26, 54), 1.5); tw += t
        q = tp[len(tp) // 2]; tw += twig(rng, *q, ang + rng.choice((-.9, .9)), rng.uniform(12, 24), .9)[0]
    if r == 0:
        for y in range(60, 316, 26):
            s = rng.choice((-1, 1)); a = (0 if s > 0 else math.pi) + rng.uniform(-.2, .8) * s
            t, tp, ang = twig(rng, 273, y, a, rng.uniform(14, 26), 1.3); tw += t
    g = f'<g fill="none" stroke="{RED}" stroke-linecap="round" stroke-linejoin="round"><g class="tw" style="animation-delay:{2.6 + r * 1.1:.1f}s">{tw}</g>' + "".join(f'<path class="v" pathLength="1" d="{smooth(p)}" stroke-width="{w}" style="animation-delay:{1.95 + r * 1.1:.2f}s;animation-duration:1.1s"/>' for p, w in base) + "</g>"
    return g, paths, ends


def project(i):
    r, c = divmod(i, 3); p = CARDS[i]; g, paths, ends = row(r); x0 = c * CW; cx = x0 + CW / 2; im = ITEMS[i]
    at = 4.4 + i * 2.1
    pic = f'<image x="{round(cx - im.width / 2)}" y="{FOOT - im.height}" width="{im.width}" height="{im.height}" href="{png(im)}" style="image-rendering:pixelated"/>'
    ln = "".join(f'<text x="{cx}" y="{FOOT + 54 + k * 19}" text-anchor="middle" font-size="13" fill="{DIM}">{esc(s)}</text>' for k, s in enumerate(p["text"]))
    beats = "".join(f'<path class="pulse" pathLength="1" d="{smooth(q)}" style="animation-delay:{3.3 + (r * 3 + k) * 2.1:.2f}s"/>' for k, q in enumerate(paths))
    css = (VCSS + f".tw{{animation:tw .6s ease-out both}}@keyframes tw{{from{{opacity:0}}}}.ob{{animation:ob {PERIOD}s ease-in-out {at:.2f}s infinite both}}@keyframes ob{{0%{{opacity:.5}}4%,40%{{opacity:1}}58%,100%{{opacity:.5}}}}"
           f".si{{transform-origin:{f1(ends[c][0])}px {f1(ends[c][1])}px;animation:si {PERIOD}s {EASE} {at:.2f}s infinite both}}@keyframes si{{0%{{transform:scale(1.9) rotate(60deg);opacity:0}}4%,40%{{transform:none;opacity:1}}50%,100%{{transform:none;opacity:0}}}}"
           f".hn{{animation:hn {PERIOD}s ease-in-out {at:.2f}s infinite both}}@keyframes hn{{0%{{opacity:0}}4%,40%{{opacity:1}}58%,100%{{opacity:0}}}}"
           f".pulse{{fill:none;stroke:{HOT};stroke-width:2.6;stroke-linecap:round;stroke-dasharray:.1 2;animation:pulse {PERIOD}s linear infinite both}}@keyframes pulse{{0%{{stroke-dashoffset:.11;opacity:0}}1%{{opacity:1}}7.5%{{stroke-dashoffset:-.9;opacity:1}}8.5%,100%{{stroke-dashoffset:-1.02;opacity:0}}}}")
    name = "".join(f'<text{k} x="{cx}" y="{FOOT + 30}" text-anchor="middle" font-size="17" fill="{f}">{esc(p["name"])}</text>' for k, f in (("", BONE), (' class="hn"', HOT)))
    body = f'<g class="ob">{pic}</g>{g}{beats}<g class="si">{sight(*ends[c])}</g>{name}{ln}'
    return svg(CW, CARD_H, f'{p["name"]}: {" ".join(p["text"])}', css, body, p["name"] + "".join(p["text"]), x0)


# ---------------------------------------------------------------- trophies and calendar
TROPHIES = [("commits", "commits", (2000, 1000, 300, 50), ("Ultra Committer", "Hyper Committer", "High Committer", "Committer")),
            ("prs", "pull requests", (500, 200, 50, 5), ("Ultra Puller", "Hyper Puller", "High Puller", "Puller")),
            ("repos", "public repos", (100, 50, 20, 5), ("Repo Creator", "Repo Creator", "Repo Creator", "First Repo")),
            ("stars", "stars", (200, 50, 10, 1), ("Super Stargazer", "High Stargazer", "Stargazer", "First Star")),
            ("followers", "followers", (200, 50, 10, 1), ("Super Celebrity", "Famous User", "Known User", "First Friend")),
            ("years", "years on GitHub", (10, 5, 2, 1), ("Ancient User", "Village Elder", "Regular", "Newcomer"))]


def years(s):
    today, joined = s["today"], s["joined"]
    return int(today[:4]) - int(joined[:4]) - (today[5:] < joined[5:])


def trophies(s):
    H, base, cw = 246, 146, (W - 2 * M) / 6; v = {**s, "years": years(s)}; body = f'<path d="M{M} {base + 1}H{W - M}" stroke="{RULE}"/>'; txt = ""
    ranks = [next((k for k, c in enumerate(cuts) if v[key] >= c), 3) for key, _, cuts, _ in TROPHIES]; best = ranks.index(min(ranks))
    cache = {k: thing("rank-" + "sabc"[k], 112, 122) for k in set(ranks)}; css = ""
    defs = "".join(f'<image id="k{k}" width="{i.width}" height="{i.height}" href="{png(i, 16)}" style="image-rendering:pixelated"/>' for k, i in cache.items())
    for i, (key, label, cuts, titles) in enumerate(TROPHIES):
        k = ranks[i]; im = cache[k]; cx = M + cw * (i + .5); n = f"{v[key]:,}"; hot = i == best
        body += (f'<use href="#k{k}" x="{round(cx - im.width / 2)}" y="{base - im.height}"/>'
                 f'<text x="{f1(cx)}" y="{base + 34}" text-anchor="middle" font-size="24" fill="{HOT if hot else "#fff"}">{n}</text>'
                 f'<text x="{f1(cx)}" y="{base + 56}" text-anchor="middle" font-size="13" fill="{BONE}">{titles[k]}</text>'
                 f'<text x="{f1(cx)}" y="{base + 74}" text-anchor="middle" font-size="12" fill="{DIM}">{label}</text>'); txt += n + label + titles[k]
        if hot: body += f'<g class="hb">{sight(cx, base - im.height * .62, 10)}</g>'; css = f".hb{{transform-origin:{f1(cx)}px {f1(base - im.height * .62)}px;animation:hb 1.8s ease-in-out infinite}}@keyframes hb{{0%,40%,100%{{transform:none}}12%{{transform:scale(1.14)}}24%{{transform:scale(1.02)}}}}"
    return svg(W, H, "Trophies: " + ", ".join(f"{v[k]:,} {l}" for k, l, _, _ in TROPHIES), css, f"<defs>{defs}</defs>{body}", txt)


def calendar(s):
    import datetime as dt
    H, gx, gy, cw, ch, w, h = 236, M, 54, 10.7, 19, 8.2, 15; first = dt.date.fromisoformat(s["first"]); body, txt, clip = "", "Lessmore0123456789", ""
    n = -(-len(s["levels"]) // 7)
    for c in range(n):
        x = gx + c * cw; wk = s["levels"][c * 7:c * 7 + 7]; d = first + dt.timedelta(days=c * 7)
        body += "".join(f'<rect x="{x:.1f}" y="{gy + k * ch}" width="{w}" height="{h}" fill="{GHOST}"/>' for k in range(len(wk)))
        fill = "".join(f'<rect class="b" x="{x:.1f}" y="{gy + k * ch + h * (1 - int(l) / 4):.2f}" width="{w}" height="{h * int(l) / 4:.2f}" fill="{HOT if l == "4" else RED}"/>' for k, l in enumerate(wk) if l != "0")
        if fill: body += f'<g class="w" style="animation-delay:{.4 + c * .055:.2f}s">{fill}</g>'
        if d.day <= 7 and c < n - 2: m = d.strftime("%b"); txt += m; body += f'<text x="{x:.1f}" y="{gy - 14}" font-size="12" fill="{DIM}">{m}</text>'
    ky = gy + 7 * ch + 22
    body += f'<text x="{gx}" y="{ky}" font-size="12" fill="{DIM}">Less</text>'
    for k in range(5): x = gx + 38 + k * cw; body += f'<rect x="{x:.1f}" y="{ky - 12}" width="{w}" height="{h}" fill="{GHOST}"/><rect x="{x:.1f}" y="{ky - 12 + h * (1 - k / 4):.2f}" width="{w}" height="{h * k / 4:.2f}" fill="{HOT if k == 4 else RED}"/>'
    body += f'<text x="{gx + 38 + 5 * cw + 5:.1f}" y="{ky}" font-size="12" fill="{DIM}">more</text>'
    day = lambda n: f"{n} day" + "s" * (n != 1)
    for k, (v, l) in enumerate([(f"{s['year']:,}", "contributions"), (str(s["active"]), "active days"), (day(s["cur"]), "streak now"), (day(s["best"]), "best streak")]):
        x, y = 622 + (k % 2) * 112, gy + 22 + (k // 2) * 78; txt += v + l
        body += f'<text x="{x}" y="{y}" font-size="20" fill="{HOT if k == 0 else "#fff"}">{v}</text><text x="{x}" y="{y + 20}" font-size="12" fill="{DIM}">{l}</text>'
    css = f".b{{transform-box:fill-box;transform-origin:50% 100%}}.w{{animation:w 16s ease-in-out infinite both}}@keyframes w{{0%{{opacity:0;transform:translateY(5px)}}4%,92%{{opacity:1;transform:none}}98%,100%{{opacity:0;transform:none}}}}"
    return svg(W, H, f"{s['year']:,} GitHub contributions in 12 months on {s['active']} days; current streak {day(s['cur'])}, longest {day(s['best'])}", css, body, txt)


# ---------------------------------------------------------------- footer
FEET = [("portfolio", "Portfolio", "https://kedhar.pages.dev"), ("21st", "21st.dev", "https://21st.dev/@kedhareswer"),
        ("linkedin", "LinkedIn", "https://linkedin.com/in/kedhareswernaidu"), ("kaggle", "Kaggle", "https://www.kaggle.com/kedhareswernaidu")]
FOOT_H = 60


def signature():
    d = re.search(r' d="([^"]+)"', (SRC / "signature.svg").read_text()).group(1); H, w = 136, 168; k = w / 3783; h = 1311 * k; x, y = (W - w) / 2, H - h - 8
    css = (f".wr{{animation:wr 1.5s cubic-bezier(.5,.1,.3,1) .3s both}}@keyframes wr{{from{{transform:translateX(-{w + 20}px)}}}}"
           ".be{animation:be 3.6s ease-in-out 2s infinite both}@keyframes be{0%,45%,100%{opacity:.8}12%{opacity:1}}")
    body = (f'<clipPath id="c"><rect class="wr" x="{x - 10:.1f}" y="{y - 10:.1f}" width="{w + 20}" height="{h + 20:.1f}"/></clipPath>'
            f'<g clip-path="url(#c)"><g transform="translate({x:.1f} {y:.1f}) scale({k:.5f})"><path class="be" transform="translate(-45 1169) scale(1 -1)" d="{d}" fill="{RED}" opacity=".9"/></g></g>')
    return svg(W, H, "Kedhar, signed", css, body)


def feet(year):
    """The closing line, cut between its words so each one can be its own link. Returns [(x, width, svg)]."""
    cw, gap, c = 9, 40, f"©{year}"; words = [w for _, w, _ in FEET]
    x = (W - (len(c) + sum(map(len, words))) * cw - gap * len(words)) / 2; at, cuts, xs = x + len(c) * cw + gap, [0], []
    for w in words: xs.append(at); at += len(w) * cw + gap; cuts.append(round(at - gap / 2))
    cuts[-1] = W; out = []
    for i, w in enumerate(words):
        t = f'<text x="{xs[i]:.1f}" y="26" font-size="15" fill="{BONE}">{w}</text>' + (f'<text x="{x:.1f}" y="26" font-size="15" fill="{DIM}">{c}</text>' if i == 0 else "")
        out.append((cuts[i], cuts[i + 1] - cuts[i], svg(cuts[i + 1] - cuts[i], FOOT_H, w, "", t, w + c, cuts[i])))
    return out


# ---------------------------------------------------------------- writing
def save(name, text):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.svg").write_text(text, encoding="utf-8", newline="\n")


def daily(s):
    """The images whose numbers change; the Action runs this every day."""
    save("trophies", trophies(s)); save("calendar", calendar(s))
    for (key, _, _), (_, _, t) in zip(FEET, feet(s["today"][:4])): save("foot-" + key, t)


def everything(s):
    global ITEMS
    ITEMS = [thing(c["slug"], OBJ) for c in CARDS]
    save("hero", hero()); save("signature", signature())
    for i, c in enumerate(CARDS): save("project-" + c["slug"], project(i))
    daily(s)
    pc = lambda v: f"{math.floor(v / W * 100000) / 1000:g}%"
    img = lambda n, alt, w: f'<img align="top" alt="{esc(alt)}" src="./assets/blood/{n}.svg" width="{w}">'
    a = lambda u, i: f'<a href="{u}">{i}</a>'
    rows = [img("hero", "Kedhar. AI engineer and full-stack developer in India, ranked #1 of 1,186 authors on 21st.dev. I build LLM apps, RAG pipelines, computer vision and full-stack agents that ship.", "100%")]
    rows += ["".join(a(c["url"], img("project-" + c["slug"], c["name"] + ": " + " ".join(c["text"]), pc(CW))) for c in CARDS[r * 3:r * 3 + 3]) for r in range(2)]
    rows += [img("trophies", "GitHub trophies: commits, pull requests, public repos, stars, followers and years on GitHub.", "100%"),
             img("calendar", "GitHub contributions over the last year. Each day is a block that fills with blood, fuller on busier days.", "100%"),
             a(FEET[0][2], img("signature", "Kedhar, signed", "100%")),
             "".join(a(u, img("foot-" + k, l, pc(w))) for (k, l, u), (_, w, _) in zip(FEET, feet(s["today"][:4])))]
    note = "<!-- drawn by scripts/blood.py: run python scripts/build.py instead of editing this file.\n     Each row must fill the column and have no spaces between its images, or the vessels break. -->\n"
    (ROOT / "README.md").write_text(note + '<p align="center">\n' + "<br>\n".join(rows) + "\n</p>\n", encoding="utf-8", newline="\n")
