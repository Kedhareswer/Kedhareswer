"""Draws the profile README in the look of kedhar-brain.pages.dev.

    python scripts/build.py                     every image and README.md (needs Pillow, numpy, fonttools, brotli)
    python scripts/build.py training --cached   only the images with live numbers, from assets/training.json

Everything is 846 wide, the width of GitHub's README column, so one dot of the dot screen is one pixel.
Phones get their own images (the -phone files), 308 wide, with less in them and text at a readable size.
Two drips run from image to image: align="top" in the README removes the gaps GitHub would leave between rows."""
import base64, io, json, math, random
import re
from pathlib import Path
from types import SimpleNamespace as Box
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


# The opening, as on kedhar.pages.dev: vessels grow in the dark while a count runs to 100, then swell until they
# are the name. GROW and SWELL are its two halves in seconds; everything else waits for OPEN.
GROW, SWELL = 2.6, .85
OPEN = .15 + GROW + SWELL
LATE = OPEN - 2.1   # what the page did before it had an opening, moved back by this much


def opening(l, y):
    """The count that runs from 0 to 100 under the name while the vessels grow."""
    unit = lambda c: glyphs(c, 100)[1]; size = 100 * 62 * (l.k if l is WIDE else .62) / (unit("0")[3] - unit("0")[1])
    digit = {c: glyphs(c, size) for c in "0123456789"}; gap = size * .05; out = ""
    for n in range(101):
        x = l.m; one = ""
        for c in str(n):
            b = digit[c][1]; one += f'<use href="#n{c}" x="{f1(x - b[0])}"/>'; x += b[2] - b[0] + gap
        at = .15 + GROW * n / 101; out += f'<g class="c{" last" if n == 100 else ""}" style="animation-delay:{at:.3f}s">{one}</g>'
    defs = "".join(f'<path id="n{c}" d="{d[0][0]}"/>' for c, d in digit.items())
    css = (f".c{{visibility:hidden;animation:c {GROW / 101:.4f}s step-end}}@keyframes c{{from,to{{visibility:visible}}}}"
           f".last{{animation:last {SWELL + .15:.2f}s linear}}@keyframes last{{from,80%{{visibility:visible;opacity:1}}to{{visibility:visible;opacity:0}}}}")
    return defs, css, f'<g fill="{BONE}" transform="translate(0 {y - digit["0"][1][1]:.1f})">{out}</g>'


VCSS = ".v{stroke-dasharray:1 2;animation:grow .4s linear both}@keyframes grow{0%{stroke-dashoffset:1;opacity:0}4%{opacity:1}100%{stroke-dashoffset:0;opacity:1}}"


# ---------------------------------------------------------------- hero
HEAD_X = 362   # the head's middle in the photo
# scale: photo pixels to page pixels; top: where the photo's row 282 lands; k: size against the wide image
# runs: blood off the letters (x, lowest point, width). long: the same, in page coordinates, drawn over the photo;
# on the wide page these run on through the project images, just inside the second and third columns.
WIDE = Box(w=W, m=M, h=590, scale=.57, top=142, k=1, points=620,
           runs=[(62, 338, 11), (118, 318, 7), (186, 352, 9), (646, 344, 9), (712, 372, 12), (790, 324, 8)], long=[(291, 1182, 15), (573, 1196, 15)])
PHONE = Box(w=308, m=14, h=474, scale=.36, top=60, k=.45, points=300,
            runs=[(27, 306, 6.5), (47, 128, 4), (73, 160, 5), (233, 146, 4.5), (285, 134, 4.5)], long=[(259, 452, 7.5)])
PX0, PY0, PX1, PY1 = 104, 282, 672, 1068


def portrait(SCALE):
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


def drip(x, y0, y1, w, k=1, flare=2.6):
    """A run of blood: wide where it leaves the letter, thin on the way, a drop at the end."""
    a = w / 2; n = a * .62; R = a * 1.15; p = lambda *v: " ".join(f1(c) for c in v)
    return (f'M{p(x - a * flare, y0)}C{p(x - a, y0, x - a, y0 + 10 * k, x - a, y0 + 22 * k, x - n, y0 + 50 * k, x - n, y1 - 46 * k, x - n, y1 - 34 * k, x - n, y1 - 24 * k, x - R, y1 - 16 * k, x - R, y1 - R)}'
            f'A{p(R, R)} 0 0 0 {p(x + R, y1 - R)}C{p(x + R, y1 - 16 * k, x + n, y1 - 24 * k, x + n, y1 - 34 * k, x + n, y1 - 46 * k, x + n, y0 + 50 * k, x + a, y0 + 22 * k, x + a, y0 + 10 * k, x + a, y0, x + a * flare, y0)}Z')


# The long drips are one picture cut up by the images, so every image moves them on the same clock.
RUN = 3.6
def long_css(l, y0):
    return "".join(f".d{n}{{animation:d{n} {RUN if l is WIDE else 2.6}s cubic-bezier(.45,.05,.35,1) {2.3 + LATE + n * .35:.2f}s both}}@keyframes d{n}{{from{{transform:translateY({y0 - y1 - 4:.0f}px)}}}}"
                   f".b{n}{{animation:b{n} 7s cubic-bezier(.5,.1,.6,1) {7.5 + LATE + n * 2.6:.1f}s infinite both}}@keyframes b{n}{{0%{{transform:translateY(0);opacity:0}}4%{{opacity:1}}52%{{opacity:1}}58%,100%{{transform:translateY({y1 - y0 - 16 * l.k:.0f}px);opacity:0}}}}"
                   for n, (x, y1, w) in enumerate(l.long))


def long_drips(l, y0):
    return "".join(f'<path class="d{n}" d="{drip(x, y0, y1, w, l.k, 1)}" fill="{RED}"/><ellipse class="b{n} pulse" cx="{x}" cy="{y0:.1f}" rx="{w * .5:.1f}" ry="{w * 1.15:.1f}" fill="{RED}"/>' for n, (x, y1, w) in enumerate(l.long))


def letters(l):
    _, b = glyphs("KEDHAR", 100); gl, b = glyphs("KEDHAR", 100 * (l.w - 2 * l.m) / (b[2] - b[0])); return "".join(gl), b


def bottom(l):
    b = letters(l)[1]; return l.m + b[3] - b[1] - 6 * l.k   # drips start inside the letters


def hero(l=WIDE):
    W, M, H, wide = l.w, l.m, l.h, l is WIDE
    cell = 2 if wide else 1; im, al, _ = portrait(l.scale * 2 / cell); ph, pw = al.shape   # phones: dots twice as tight
    px, py = round(W / 2 - (HEAD_X - PX0) * l.scale), l.top
    d, b = letters(l); cap = b[3] - b[1]; at = f'translate({M - b[0]:.1f} {M - b[1]:.1f})'; y0 = bottom(l)
    # vessels cut out of the letters
    rng = random.Random(8); pts = [(rng.uniform(M - 8 * l.k, W - M + 8 * l.k), rng.uniform(M - 6 * l.k, M + cap + 4 * l.k)) for _ in range(l.points)]
    nodes, parent = colonize((W / 2, M + cap + 8 * l.k), pts, lambda p: False, 5 * l.k ** .8, 9 * l.k ** .8, 70 * l.k ** .5)
    look = dict(cap=4.6 * l.k ** .8, tip=.6 if wide else .38); far = max(vessels(nodes, parent, **look)[1])
    behind = 100 * l.scale / WIDE.scale; speed = (far - behind) / (GROW - .3)   # they start behind the head, so that first stretch is already grown
    veins, _, _ = vessels(nodes, parent, start=.15 - behind / speed, speed=speed, **look)
    veins = re.sub(r'<path[^>]*stroke="' + GROUND + r'"[^>]*/>', "", veins).replace(f' stroke="{RED}"', "").replace(' stroke-opacity=".72"', "")
    swell = "".join(re.findall(r' d="([^"]+)"', veins)); full = 44 * l.k   # wide enough that the vessels meet and fill the letters
    steps = "".join(f"{t * 10}%{{stroke-width:{full * (t / 10) ** 2.2:.2f}px}}" for t in range(11))
    digits, count_css, count = opening(l, M + cap + 22 * (l.k if wide else .7))
    glow = lambda x, y, r, o: f'<ellipse cx="{W * x:.0f}" cy="{H * y:.0f}" rx="{r[0] * (l.k if wide else .62):.0f}" ry="{r[1] * (l.k if wide else .62):.0f}" fill="url(#st)" opacity="{o}"/>'
    defs = (f'<defs><filter id="ink" x="-2%" y="-4%" width="104%" height="108%" color-interpolation-filters="sRGB"><feTurbulence type="fractalNoise" baseFrequency=".045 .08" numOctaves="3" seed="4"/><feDisplacementMap in="SourceGraphic" scale="{5 if wide else 2.6}" xChannelSelector="R" yChannelSelector="G"/></filter>'
            f'<filter id="dk" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feFlood flood-color="{GROUND}"/><feComposite in2="SourceAlpha" operator="in"/></filter>'
            f'<radialGradient id="st"><stop stop-color="#6e0a1c" stop-opacity=".3"/><stop offset="1" stop-color="#6e0a1c" stop-opacity="0"/></radialGradient>'
            f'{digits}<mask id="sw" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{H}"><path class="sw" d="{swell}" fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round"/></mask><clipPath id="kc"><path transform="{at}" d="{d}"/></clipPath>'
            f'<clipPath id="dr"><path d="M0 {y0:.1f}H{W}V{H}H0Z"/></clipPath></defs>')
    red = f'<g filter="url(#ink)"><path transform="{at}" d="{d}" fill="{RED}"/></g>'
    name = f'<g class="op" mask="url(#sw)">{red}</g><g class="nm">{red}</g><g class="vs" clip-path="url(#kc)">{veins}</g>'
    runs = "".join(f'<path class="s" d="{drip(x, y0, y1, w, l.k)}" fill="{RED}" style="--l:{y0 - y1 - 4:.0f}px;animation-delay:{2.2 + LATE + (n * 7 % 5) * .22:.2f}s;animation-duration:{1.1 + (y1 - y0) / 130:.2f}s"/>' for n, (x, y1, w) in enumerate(l.runs))
    # words
    lede = (["AI engineer and full-stack", "developer in India.", None, "authors on 21st.dev.", "I build agents that ship."] if wide else
            ["AI engineer and full-stack", "developer in India.", None, "on 21st.dev. I build agents", "that ship."])
    skills = ["LLM apps", "RAG pipelines", "Computer vision", "Full-stack"] if wide else []   # phones have no room for them
    of = "of 1,186" if wide else "of 1,186 authors"; fs, ly, lh = (15, 402, 25) if wide else (13, 374, 21); q = fs / 15; words = ""
    for k, s in enumerate(lede):
        y = ly + k * lh
        if s: words += f'<text x="{M}" y="{y}" font-size="{fs}" fill="{BONE}">{s}</text>'
        else: words += (f'<rect x="{M}" y="{y - 16 * q:.1f}" width="{98 * q:.0f}" height="{22 * q:.0f}" rx="2" fill="{RED}"/><text x="{M + 7 * q:.1f}" y="{y}" font-size="{fs}" fill="{GROUND}" stroke="{GROUND}" stroke-width=".5">RANKED #1</text>'
                        f'<text x="{M + 107 * q:.1f}" y="{y}" font-size="{fs}" fill="{BONE}">{of}</text>')
    words += "".join(f'<text x="{W - M}" y="{ly + k * lh}" font-size="{fs}" text-anchor="end" fill="{BONE}">{s}</text>' for k, s in enumerate(skills))
    css = (VCSS + long_css(l, y0) + count_css + f".sw{{stroke-width:{full:.1f}px;animation:sw {SWELL}s linear {.15 + GROW:.2f}s both}}@keyframes sw{{{steps}}}"
           f".op{{visibility:hidden;animation:op {OPEN + .1:.2f}s step-end}}@keyframes op{{from,to{{visibility:visible}}}}.nm{{animation:nm {OPEN:.2f}s step-end}}@keyframes nm{{from,to{{visibility:hidden}}}}"
           f".vs{{stroke:{GROUND};animation:vs 1.6s ease-in-out {OPEN + .25:.2f}s both}}@keyframes vs{{from{{stroke:{RED}}}}}"
           f".po{{animation:po .6s ease-out {OPEN - .1:.2f}s both}}.ph{{animation:nm {OPEN - .1:.2f}s step-end}}.sh{{opacity:0;animation:sh .7s ease-out {OPEN - .1:.2f}s both}}@keyframes sh{{from{{opacity:1}}}}@keyframes po{{from{{opacity:0}}}}.le{{animation:po .6s ease-out {OPEN + .15:.2f}s both}}"
           ".s{animation:s 1.5s cubic-bezier(.3,.1,.25,1) both}@keyframes s{from{transform:translateY(var(--l))}}")
    # the photo stands in front from the start as a dark shape, and the light comes up on it: fading it in would show the letters through it
    pic = f'<defs><image id="ph" x="{px}" y="{py}" width="{pw * cell}" height="{ph * cell}" href="{png(im)}"/></defs><use class="ph" href="#ph"/><use class="sh" href="#ph" filter="url(#dk)"/>'
    return svg(W, H, "Kedhar. AI engineer and full-stack developer in India, ranked #1 of 1,186 authors on 21st.dev. I build LLM apps, RAG pipelines, computer vision and full-stack agents that ship.",
               css, defs + f'<g class="po">{glow(.07, .68, (240, 190), 1)}{glow(.95, .56, (200, 200), .7)}</g>{count}' + f'<g clip-path="url(#dr)">{runs}</g>' + name + pic + f'<g clip-path="url(#dr)">{long_drips(l, y0)}</g><g class="le">{words}</g>',
               "".join(skills) + "".join(s or "RANKED #1 " + of for s in lede))


# ---------------------------------------------------------------- projects
CARDS = [dict(slug="21st", name="21st.dev catalog", url="https://21st.dev/@kedhareswer", text=["361 React components and", "80 full-page templates."]),
         dict(slug="agentdesk", name="Agent Desk", url="https://github.com/Kedhareswer/Agent-desk", text=["Hold Ctrl+Alt, speak, let go.", "A voice AI for Windows."]),
         dict(slug="chess", name="LLM Agentic Chess", url="https://llm-chess-agentic.vercel.app/", text=["Language models play chess,", "rated by ELO."]),
         dict(slug="thesisflow", name="ThesisFlow-AI", url="https://thesisflow-ai.vercel.app/", text=["Cited AI chat, literature", "search and team planning."]),
         dict(slug="brain", name="Blood Brain", url="https://kedhar-brain.pages.dev", text=["My second brain, rewritten", "in Blood. Ask it anything."]),
         dict(slug="quantumpdf", name="QuantumPDF", url="https://github.com/Kedhareswer/QuantumPDF_ChatApp_VectorDB", text=["Chat with your documents,", "with hybrid search."])]
# foot: where the objects stand; look: how big each one looks (see even)
ROW = Box(cw=282, h=330, foot=236, look=140)
ROWP = Box(cw=308 / 3, h=152, foot=106, look=60)
SHORT = {"21st": ["21st.dev", "catalog"], "agentdesk": ["Agent", "Desk"], "chess": ["LLM", "Chess"],
         "thesisflow": ["ThesisFlow", "AI"], "brain": ["Blood", "Brain"], "quantumpdf": ["Quantum", "PDF"]}
PERIOD = 15


class Pic:
    """A printed object at its size on the page. Phone screens are sharp, so there fine=2 packs the dots twice as tight."""
    def __init__(self, im, fine=1): self.im, self.fine, self.width, self.height = im, fine, im.width // fine, im.height // fine
    def tag(self, x="", y="", colors=24, more=""): return f'<image{more} x="{x}" y="{y}" width="{self.width}" height="{self.height}" href="{png(self.im, colors)}"/>'


def thing(slug, hmax, wmax=214, fine=1):
    if slug == "brain":
        im = Image.open(SRC / "brain.png").convert("RGBA"); im = im.crop(im.getbbox()); lift = lambda v: round(255 * (v / 255) ** .68)
        k = min(hmax / im.height, wmax / im.width) * fine / 2; size = (round(im.width * k), round(im.height * k)); s = im.resize(size, Image.BOX)
        return Pic(screen(np.asarray(s.convert("L").point(lift), float) / 255 * 1.25, (np.asarray(s.getchannel("A")) > 120).astype(float), 7), fine)
    im = Image.open(ROOT / "assets" / "cards" / f"obj-{slug}.png").convert("RGBA"); im = im.crop(im.getchannel("A").point(lambda v: 255 * (v > 90)).getbbox())
    k = min(hmax / im.height, wmax / im.width) * fine; cw, ch = max(1, round(im.width * k / 2)), max(1, round(im.height * k / 2))
    s = im.resize((cw, ch), Image.LANCZOS); a = np.asarray(s.getchannel("A")) > 120; g = np.asarray(s.convert("L"), float) / 255
    lo, hi = np.percentile(g[a], [3, 97]); v = np.clip((g - lo) / max(.05, hi - lo), 0, 1) ** 1.05
    yy, xx = np.mgrid[0:ch, 0:cw]; v = v * (1.02 - .3 * xx / cw - .22 * yy / ch) + .03
    return Pic(screen(v, a.astype(float), 7), fine)


def even(slug, look, fine=1):
    """An object scaled to look as big as the others: halfway between its longest side and the area it fills.
    At equal heights the wide ones (book, brain) looked far bigger than the thin ones."""
    first = thing(slug, 176, 999); a = np.asarray(first.im.getchannel("A")) > 90
    return thing(slug, round(first.height * look / math.sqrt(math.sqrt(a.sum()) * max(first.width, first.height))), 999, fine)


def project(i, l=ROW):
    r, c = divmod(i, 3); p = CARDS[i]; wide = l is ROW; x0 = c * l.cw; cx = x0 + l.cw / 2; im = l.items[i]; at = 4.4 + LATE + i * 2.1
    mid = lambda y, s, fs, f, cls="": f'<text{cls} x="{f1(cx)}" y="{y}" text-anchor="middle" font-size="{fs}" fill="{f}">{esc(s)}</text>'
    title = [(l.foot + 30, p["name"], 17)] if wide else [(l.foot + 16 + 15 * n, s, 13) for n, s in enumerate(SHORT[p["slug"]])]
    names = "".join(mid(*t, BONE) for t in title) + "".join(mid(*t, HOT, ' class="hn"') for t in title)
    more = "".join(mid(l.foot + 54 + n * 19, s, 13, DIM) for n, s in enumerate(p["text"])) if wide else ""   # phones: the name says enough
    css = (f".ob{{animation:ob .7s ease-out {.5 + i * .12:.2f}s both}}@keyframes ob{{from{{opacity:0;transform:translateY(8px)}}}}"
           f".hn{{animation:hn {PERIOD}s ease-in-out {at:.2f}s infinite both}}@keyframes hn{{0%{{opacity:0}}4%,14%{{opacity:1}}24%,100%{{opacity:0}}}}@media (prefers-reduced-motion:reduce){{.hn{{opacity:0}}}}")
    blood = ""
    if wide and c:   # this image's piece of the long drip that started in the name
        y0 = bottom(WIDE); css += long_css(WIDE, y0); blood = f'<g transform="translate(0 {-WIDE.h - r * l.h})">{long_drips(WIDE, y0)}</g>'
    body = f'{blood}<g class="ob">{im.tag(round(cx - im.width / 2), l.foot - im.height)}</g>{names}{more}'
    return svg(l.cw, l.h, f'{p["name"]}: {" ".join(p["text"])}', css, body, p["name"] + "".join(p["text"]) + "".join(SHORT[p["slug"]]), x0)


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


def trophies(s, phone=False):
    W, M, H, cols, art, wmax = (308, 14, 292, 3, 78, 84) if phone else (846, 28, 246, 6, 112, 122)
    base, cw, rh = (94, (W - 2 * M) / 3, 142) if phone else (146, (W - 2 * M) / 6, 0); v = {**s, "years": years(s)}; body = "".join(f'<path d="M{M} {base + 1 + rh * j}H{W - M}" stroke="{RULE}"/>' for j in range(2 if phone else 1)); txt = ""; line = base
    ranks = [next((k for k, c in enumerate(cuts) if v[key] >= c), 3) for key, _, cuts, _ in TROPHIES]; best = ranks.index(min(ranks))
    cache = {k: thing("rank-" + "sabc"[k], art, wmax, 2 if phone else 1) for k in set(ranks)}; css = ""
    defs = "".join(i.tag(0, 0, 16, f' id="k{k}"') for k, i in cache.items())
    for i, (key, label, cuts, titles) in enumerate(TROPHIES):
        k = ranks[i]; im = cache[k]; cx = M + cw * (i % cols + .5); base = line + i // cols * rh; label = {"years": "years"}.get(key, label) if phone else label; n = f"{v[key]:,}"; hot = i == best
        body += (f'<use href="#k{k}" x="{round(cx - im.width / 2)}" y="{base - im.height}"/>'
                 f'<text x="{f1(cx)}" y="{base + (26 if phone else 34)}" text-anchor="middle" font-size="{19 if phone else 24}" fill="{HOT if hot else "#fff"}">{n}</text>'
                 + ("" if phone else f'<text x="{f1(cx)}" y="{base + 56}" text-anchor="middle" font-size="13" fill="{BONE}">{titles[k]}</text>')
                 + f'<text x="{f1(cx)}" y="{base + (42 if phone else 74)}" text-anchor="middle" font-size="{11 if phone else 12}" fill="{DIM}">{label}</text>'); txt += n + label + titles[k]
    return svg(W, H, "Trophies: " + ", ".join(f"{v[k]:,} {l}" for k, l, _, _ in TROPHIES), css, f"<defs>{defs}</defs>{body}", txt)


def calendar(s, phone=False):
    import datetime as dt
    W, H, gx, gy, cw, ch, w, h = (308, 330, 14, 46, 10.86, 19, 8.4, 15) if phone else (846, 236, 28, 54, 10.7, 19, 8.2, 15); first = dt.date.fromisoformat(s["first"]); body, txt, clip = "", "Lessmore0123456789", ""
    n = -(-len(s["levels"]) // 7); skip = n - 26 if phone else 0   # phones show the last half year
    for c in range(skip, n):
        x = gx + (c - skip) * cw; wk = s["levels"][c * 7:c * 7 + 7]; d = first + dt.timedelta(days=c * 7)
        body += "".join(f'<rect x="{x:.1f}" y="{gy + k * ch}" width="{w}" height="{h}" fill="{GHOST}"/>' for k in range(len(wk)))
        fill = "".join(f'<rect class="b" x="{x:.1f}" y="{gy + k * ch + h * (1 - int(l) / 4):.2f}" width="{w}" height="{h * int(l) / 4:.2f}" fill="{HOT if l == "4" else RED}"/>' for k, l in enumerate(wk) if l != "0")
        if fill: body += f'<g class="w" style="animation-delay:{.3 + (c - skip) * .055:.2f}s">{fill}</g>'
        if d.day <= 7 and c < n - 2: m = d.strftime("%b"); txt += m; body += f'<text x="{x:.1f}" y="{gy - 14}" font-size="12" fill="{DIM}">{m}</text>'
    ky = gy + 7 * ch + 22
    body += f'<text x="{gx}" y="{ky}" font-size="12" fill="{DIM}">Less</text>'
    for k in range(5): x = gx + 38 + k * cw; body += f'<rect x="{x:.1f}" y="{ky - 12}" width="{w}" height="{h}" fill="{GHOST}"/><rect x="{x:.1f}" y="{ky - 12 + h * (1 - k / 4):.2f}" width="{w}" height="{h * k / 4:.2f}" fill="{HOT if k == 4 else RED}"/>'
    body += f'<text x="{gx + 38 + 5 * cw + 5:.1f}" y="{ky}" font-size="12" fill="{DIM}">more</text>'
    day = lambda n: f"{n} day" + "s" * (n != 1)
    for k, (v, l) in enumerate([(f"{s['year']:,}", "contributions"), (str(s["active"]), "active days"), (day(s["cur"]), "streak now"), (day(s["best"]), "best streak")]):
        x, y = (gx + (k % 2) * 146, 242 + (k // 2) * 48) if phone else (622 + (k % 2) * 112, gy + 22 + (k // 2) * 78); txt += v + l
        body += f'<text x="{x}" y="{y}" font-size="20" fill="{HOT if k == 0 else "#fff"}">{v}</text><text x="{x}" y="{y + (17 if phone else 20)}" font-size="12" fill="{DIM}">{l}</text>'
    css = f".b{{transform-box:fill-box;transform-origin:50% 100%}}.w{{animation:w 16s ease-in-out infinite both}}@keyframes w{{0%{{opacity:0;transform:translateY(5px)}}4%,92%{{opacity:1;transform:none}}98%,100%{{opacity:0;transform:none}}}}"
    return svg(W, H, f"{s['year']:,} GitHub contributions in 12 months on {s['active']} days; current streak {day(s['cur'])}, longest {day(s['best'])}", css, body, txt)


# ---------------------------------------------------------------- footer
FEET = [("portfolio", "Portfolio", "https://kedhar.pages.dev"), ("21st", "21st.dev", "https://21st.dev/@kedhareswer"),
        ("linkedin", "LinkedIn", "https://linkedin.com/in/kedhareswernaidu"), ("kaggle", "Kaggle", "https://www.kaggle.com/kedhareswernaidu")]


def signature(year, phone=False):
    d = re.search(r' d="([^"]+)"', (SRC / "signature.svg").read_text()).group(1); W, H, w = (308, 126, 138) if phone else (846, 160, 168)
    k = w / 3783; h = 1311 * k; x, y = (W - w) / 2, H - h - 36; c = f"©{year}"
    css = (f".wr{{animation:wr 1.5s cubic-bezier(.5,.1,.3,1) .3s both}}@keyframes wr{{from{{transform:translateX(-{w + 20}px)}}}}"
           ".be{animation:be 3.6s ease-in-out 2s infinite both}@keyframes be{0%,45%,100%{opacity:.8}12%{opacity:1}}")
    body = (f'<clipPath id="c"><rect class="wr" x="{x - 10:.1f}" y="{y - 10:.1f}" width="{w + 20}" height="{h + 20:.1f}"/></clipPath>'
            f'<g clip-path="url(#c)"><g transform="translate({x:.1f} {y:.1f}) scale({k:.5f})"><path class="be" transform="translate(-45 1169) scale(1 -1)" d="{d}" fill="{RED}" opacity=".9"/></g></g>'
            f'<text x="{W / 2:.0f}" y="{H - 10}" text-anchor="middle" font-size="12" fill="{DIM}">{c}</text>')
    return svg(W, H, "Kedhar, signed", css, body, c)


FCUT = (0, .26, .5, .74, 1)   # the same shares of the row on phones, so one width in the README fits both


def foot(n, phone=False):
    """One link of the closing row, each its own image so it can have its own address."""
    W, H, step, fs = (308, 48, 72, 12) if phone else (846, 60, 190, 15); cut = [round(W * v) if not phone else W * v for v in FCUT]
    t = f'<text x="{W / 2 + (n - 1.5) * step:.1f}" y="{24 if phone else 26}" text-anchor="middle" font-size="{fs}" fill="{BONE}">{FEET[n][1]}</text>'
    return svg(cut[n + 1] - cut[n], H, FEET[n][1], "", t, FEET[n][1], cut[n])


# ---------------------------------------------------------------- writing
def save(name, text):
    OUT.mkdir(parents=True, exist_ok=True); (OUT / f"{name}.svg").write_text(text, encoding="utf-8", newline="\n")


def daily(s):
    """The images whose numbers change; the Action runs this every day."""
    for end, phone in (("", False), ("-phone", True)):
        save("trophies" + end, trophies(s, phone)); save("calendar" + end, calendar(s, phone)); save("signature" + end, signature(s["today"][:4], phone))


def everything(s):
    ROW.items = [even(c["slug"], ROW.look) for c in CARDS]; ROWP.items = [even(c["slug"], ROWP.look, 2) for c in CARDS]
    save("hero", hero()); save("hero-phone", hero(PHONE)); daily(s)
    for i, c in enumerate(CARDS): save("project-" + c["slug"], project(i)); save(f'project-{c["slug"]}-phone', project(i, ROWP))
    for n, f in enumerate(FEET): save("foot-" + f[0], foot(n)); save(f"foot-{f[0]}-phone", foot(n, True))
    pc = lambda v: f"{math.floor(v * 100000) / 1000:g}%"
    img = lambda n, alt, w="100%": (f'<picture><source media="(max-width: 600px)" srcset="./assets/blood/{n}-phone.svg">'
                                    f'<img align="top" alt="{esc(alt)}" src="./assets/blood/{n}.svg" width="{w}"></picture>')
    a = lambda u, i: f'<a href="{u}">{i}</a>'
    rows = [img("hero", "Kedhar. AI engineer and full-stack developer in India, ranked #1 of 1,186 authors on 21st.dev. I build LLM apps, RAG pipelines, computer vision and full-stack agents that ship.")]
    rows += ["".join(a(c["url"], img("project-" + c["slug"], c["name"] + ": " + " ".join(c["text"]), pc(1 / 3))) for c in CARDS[r * 3:r * 3 + 3]) for r in range(2)]
    rows += [img("trophies", "GitHub trophies: commits, pull requests, public repos, stars, followers and years on GitHub."),
             img("calendar", "GitHub contributions over the last year. Each day is a block that fills with blood, fuller on busier days."),
             a(FEET[0][2], img("signature", "Kedhar, signed")),
             "".join(a(u, img("foot-" + k, l, pc(FCUT[n + 1] - FCUT[n]))) for n, (k, l, u) in enumerate(FEET))]
    note = "<!-- drawn by scripts/blood.py: run python scripts/build.py instead of editing this file.\n     Each row must fill the column and have no spaces between its images, or the drips break. -->\n"
    (ROOT / "README.md").write_text(note + '<p align="center">\n' + "<br>\n".join(rows) + "\n</p>\n", encoding="utf-8", newline="\n")
