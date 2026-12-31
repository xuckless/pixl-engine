"""The README's pictures, all one scene: hero.svg (it begins as coarse pixels and resolves
into the picture), stages.svg (it runs through the engine, a stage a panel), receipt.svg (a
request, the engine for a sun, its report), pipeline.svg (rounded at every step, or once) and
social.svg (the repository's social card; social.png is it, rendered).

The scene is data (SKY, WATER, GLOWS, RIDGES). It is drawn as vectors and sampled per cell
for the pixels, so the two always agree.

usage: gen_hero.py DOCS_README_DIR
"""
import math, pathlib, random, re, sys

OUT = pathlib.Path(sys.argv[1])
W, PAD = 1280, 320                               # the scene is PAD wider on each side
SKY = [(0, '#080612'), (.28, '#150e35'), (.55, '#40318c'), (.78, '#8f74d3'), (.92, '#e6a6cb'), (1, '#ffd0ac')]
WATER = [(0, '#d596c0'), (.12, '#8f70c8'), (.45, '#3d2f82'), (1, '#0a0819')]
SUN, SUN_R, SUN_UP = 905, 27, 112
GLOWS = [(470, '#ee86c0', .5), (210, '#ffdcb8', .85)]    # radius, colour, strength at the centre
MIST = '#efb4d2'
# height above the horizon, waves (amplitude, wavelength, phase), colour, mist at its foot, pines: far to near
RIDGES = [(108, [(30, 560, 1.3), (14, 187, 2.4), (6, 71, .7), (2, 23, 1)], '#7d68cb', .55, 0),
          (62, [(28, 470, 3.3), (12, 149, .3), (5, 53, 1.9), (2, 19, 0)], '#5744a8', .4, 0),
          (32, [(22, 680, .5), (9, 163, 1.2), (4, 47, .2)], '#33267a', .22, 0),
          (6, [(15, 830, 1.9), (6, 211, 4.1)], '#150f3a', 0, 15)]
CELL, SPLITS = 40, [(40, 60, 420), (20, 200, 620), (10, 430, 800)]   # a cell of this size gives way between these x
MONO = "font-family:'JetBrains Mono',ui-monospace,SFMono-Regular,Menlo,Consolas,'DejaVu Sans Mono',monospace"
FONT = "font-family:'Space Grotesk',-apple-system,'Segoe UI',Inter,Roboto,'Helvetica Neue',Arial,sans-serif"


def rgb(h):
    return [int(h[i:i + 2], 16) for i in (1, 3, 5)]


def mix(a, b, t):
    return [x + (y - x) * t for x, y in zip(a, b)]


def mixed(a, b, t):
    return '#%02x%02x%02x' % tuple(round(v) for v in mix(rgb(a), rgb(b), t))


def ramp(stops, t):
    for (p, a), (q, b) in zip(stops, stops[1:]):
        if t <= q:
            return mix(rgb(a), rgb(b), max(0, t - p) / (q - p))
    return rgb(stops[-1][1])


def ridge(row, x):
    base, waves = row[0], row[1]
    return max(0, base + sum(a * math.sin(2 * math.pi * x / w + p) for a, w, p in waves))


def pine_line(row, seed):
    """The ridge's skyline with pines standing on it, as points above the horizon."""
    rnd, x, line = random.Random(seed), -PAD, []
    while x <= W + PAD + 20:
        tall = row[4] * rnd.uniform(.35, 1.5) * (.55 + .45 * math.sin(x / 97 + 1))
        half = 2.2 + tall * .17
        foot = ridge(row, x)
        line += [(x - half, foot + 1), (x - half * .45, foot + tall * .45), (x - half * .6, foot + tall * .42), (x, foot + max(tall, 2)),
                 (x + half * .6, foot + tall * .42), (x + half * .45, foot + tall * .45), (x + half, foot + 1)]
        x += half * 2 * rnd.uniform(.75, 1.7)
    return line


def sample(x, y, horizon, height):
    up = horizon - y
    if up <= 0:
        t = -up / (height - horizon)
        c = ramp(WATER, t)
        for row in RIDGES:                       # the hills, mirrored
            if -up < ridge(row, x) * .8:
                c = mix(c, rgb(row[2]), .5 * (1 - t))
        return mix(c, rgb('#ffd9b8'), .6 * math.exp(-((x - SUN) / 60) ** 2) * (1 - t))
    c = ramp(SKY, y / horizon)
    for radius, colour, strength in GLOWS:
        c = mix(c, rgb(colour), strength * max(0, 1 - math.hypot(x - SUN, up - 60) / radius) ** 1.8)
    for row in RIDGES:
        top = ridge(row, x) + row[4] * .4
        if up <= top:
            c = mix(rgb(row[2]), rgb(MIST), row[3] * (1 - up / max(top, 1)) ** 1.5)
    return c


def stops(rows):
    return ''.join(f'<stop offset="{o}" stop-color="{c}"/>' for o, c in rows)


def scene(height, horizon, sun=True):
    """The defs and the art of the whole landscape, from -PAD to W + PAD."""
    full = f'x="{-PAD}" width="{W + 2 * PAD}"'
    defs = [f'<linearGradient id="sky" x2="0" y2="1">{stops(SKY)}</linearGradient>',
            f'<linearGradient id="water" x2="0" y2="1">{stops(WATER)}</linearGradient>',
            f'<linearGradient id="sink" x2="0" y2="1"><stop stop-color="#fff" stop-opacity=".55"/><stop offset="1" stop-color="#fff" stop-opacity="0"/></linearGradient>',
            f'<mask id="mirror"><rect {full} y="{horizon}" height="{height - horizon}" fill="url(#sink)"/></mask>',
            '<filter id="soft" x="-1" y="-1" width="3" height="3"><feGaussianBlur stdDeviation="9"/></filter>',
            '<filter id="ripple" x="0" y="0" width="1" height="1"><feGaussianBlur stdDeviation="5 1.2"/></filter>']
    for i, (r, c, s) in enumerate(GLOWS):
        defs.append(f'<radialGradient id="g{i}" gradientUnits="userSpaceOnUse" cx="{SUN}" cy="{horizon - 60}" r="{r}">'
                    + ''.join(f'<stop offset="{t / 8}" stop-color="{c}" stop-opacity="{s * (1 - t / 8) ** 1.8:.3f}"/>' for t in range(9)) + '</radialGradient>')
    art = [f'<rect {full} height="{horizon}" fill="url(#sky)"/>']
    rnd = random.Random(11)
    for i in range(110):                         # square stars, denser and brighter higher up
        y = horizon * .62 * rnd.random() ** 1.5
        s = rnd.choice([1.2, 1.2, 1.6, 2.2])
        art.append(f'<rect class="s s{i % 4}" x="{rnd.uniform(-PAD, W):.0f}" y="{y:.0f}" width="{s}" height="{s}" fill="#e6dfff" opacity="{rnd.uniform(.25, .95) * (1 - y / horizon / .7):.2f}"/>')
    art += [f'<rect {full} height="{horizon}" fill="url(#g{i})"/>' for i in range(len(GLOWS))]
    if sun:
        art += [f'<circle cx="{SUN}" cy="{horizon - SUN_UP}" r="{SUN_R * 1.5}" fill="#ffe9d0" opacity=".55" filter="url(#soft)"/>',
                f'<circle cx="{SUN}" cy="{horizon - SUN_UP}" r="{SUN_R}" fill="#fff5e8"/>']
    hills = []
    for i, row in enumerate(RIDGES):
        crest = max(ridge(row, x) for x in range(-PAD, W + 1, 8))
        defs.append(f'<linearGradient id="h{i}" gradientUnits="userSpaceOnUse" x1="0" x2="0" y1="{horizon - crest:.0f}" y2="{horizon}">'
                    + ''.join('<stop offset="%s" stop-color="#%02x%02x%02x"/>' % (t, *(round(v) for v in mix(rgb(row[2]), rgb(MIST), row[3] * t ** 1.5)))
                              for t in (0, .5, .75, 1)) + '</linearGradient>')
        line = pine_line(row, 5) if row[4] else [(x, ridge(row, x)) for x in range(-PAD, W + PAD + 7, 6)]
        points = ' '.join(f'{x:.0f},{horizon - up:.1f}' for x, up in line)
        hills.append(f'<polygon points="{-PAD},{horizon} {points} {W + PAD},{horizon}" fill="url(#h{i})"/>')
    art.append(f'<g id="hills">{"".join(hills)}</g>')
    art.append(f'<rect {full} y="{horizon}" height="{height - horizon}" fill="url(#water)"/>')
    art.append(f'<g mask="url(#mirror)"><use href="#hills" transform="translate(0 {horizon * 1.8:.1f}) scale(1 -.8)" filter="url(#ripple)"/></g>')
    depth = height - horizon
    for i in range(34):                          # the sun's path on the water
        t = ((i + .5) / 34) ** 1.15
        half = (12 + 84 * t) * rnd.uniform(.3, 1)
        art.append(f'<rect class="r r{i % 3}" x="{SUN - half + rnd.uniform(-16, 16) * (.4 + t):.0f}" y="{horizon + 2 + t * depth * .95:.1f}" '
                   f'width="{2 * half:.0f}" height="{1.2 + 2.2 * t:.1f}" rx="1" fill="#ffe4ca" opacity="{.85 * (1 - t) ** 1.1 + .05:.2f}"/>')
    return ''.join(defs), ''.join(art)


def pixels(height, horizon):
    """Cells that split, and at last vanish, at random the further right they are."""
    rnd, out = random.Random(4), []

    def cell(x, y, level):
        size, x0, x1 = SPLITS[level]
        if rnd.random() < ((x + size / 2 - x0) / (x1 - x0)) ** 1.25 if x + size / 2 > x0 else False:
            if level + 1 < len(SPLITS):
                for dx in (0, size // 2):
                    for dy in (0, size // 2):
                        cell(x + dx, y + dy, level + 1)
            return
        noise = 1 + rnd.uniform(-.1, .1) * (size / 40) ** .5
        spots = [sample(x + size * i / 8, y + size * j / 8, horizon, height) for i in (1, 3, 5, 7) for j in (1, 3, 5, 7)]
        c = [min(255, max(0, round(sum(v) / 16 * noise))) for v in zip(*spots)]
        out.append('<path fill="#%02x%02x%02x" d="M%d %dh%dv%dh-%dz"/>' % (*c, x, y, size, size, size))

    for y in range(0, height, CELL):
        for x in range(0, 800, CELL):
            cell(x, y, 0)
    return f'<g shape-rendering="crispEdges">{"".join(out)}</g>'


def lockup(x, y, width):
    svg = (OUT / 'logo-dark.svg').read_text()
    _, _, vw, vh = map(float, re.search(r'viewBox="([^"]+)"', svg).group(1).split())
    head = f'<svg x="{x}" y="{y}" width="{width}" height="{width * vh / vw:.1f}" viewBox="0 0 {vw:g} {vh:g}">'
    return head + svg[svg.index('>') + 1:].rstrip()


CSS = ('@keyframes gl{0%,100%{transform:translateX(0)}50%{transform:translateX(10px)}}@keyframes tw{0%,100%{fill-opacity:1}50%{fill-opacity:.25}}'
       '@keyframes ants{to{stroke-dashoffset:-28}}'
       '.r{animation:gl 7s ease-in-out infinite}.r1{animation-duration:9s;animation-direction:reverse}.r2{animation-duration:11s}'
       '.s{animation:tw 5s ease-in-out infinite}.s1{animation-duration:7s}.s2{animation-duration:9s;animation-delay:-3s}.s3{animation:none}'
       '.ants{animation:ants 2.4s linear infinite}'
       '@keyframes beat{0%,100%{transform:scaleY(1)}50%{transform:scaleY(.72)}}.b,.d{transform-box:fill-box;transform-origin:50% 100%;animation:beat 1.9s ease-in-out infinite}.d{transform-origin:50% 0}'
       '.b1{animation-duration:2.3s}.b2{animation-duration:2.9s}.b3{animation-duration:3.4s}.b4{animation-duration:2.6s}'
       '@keyframes flow{from{stroke-dashoffset:61}to{stroke-dashoffset:0}}.flow{animation:flow 3s linear infinite}.f1{animation-duration:4s}.f2{animation-duration:5s}'
       f'text{{{FONT}}}.m{{{MONO}}}@media (prefers-reduced-motion:reduce){{.r,.s,.ants,.b,.d,.flow{{animation:none}}}}')


def save(name, height, label, defs, body, radius):
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{height}" viewBox="0 0 {W} {height}" role="img" aria-label="{label}">'
           f'<title>{label}</title><style>{CSS}</style><defs>{defs}<clipPath id="card"><rect width="{W}" height="{height}" rx="{radius}"/></clipPath></defs>'
           f'<g clip-path="url(#card)">{body}</g></svg>\n')
    (OUT / name).write_text(svg)
    print(name, len(svg))


def hero(name, height, horizon, logo_y, logo_w, radius):
    defs, art = scene(height, horizon)
    defs += ('<radialGradient id="calm"><stop stop-color="#0b0816" stop-opacity=".62"/><stop offset=".55" stop-color="#0b0816" stop-opacity=".34"/>'
             '<stop offset="1" stop-color="#0b0816" stop-opacity="0"/></radialGradient>')
    middle = logo_y + logo_w * 240 / 1114 / 2
    calm = f'<ellipse cx="{W / 2}" cy="{middle:.0f}" rx="{logo_w * .72:.0f}" ry="{logo_w * .2:.0f}" fill="url(#calm)"/>'
    save(name, height, 'PIXL Engine: a mountain lake at dusk that begins as coarse pixels and resolves into a clean picture',
         defs, art + pixels(height, horizon) + calm + lockup((W - logo_w) / 2, logo_y, logo_w), radius)


# a stage: its name, what it covers, the filter its panel is seen through
STAGES = [('Read', 'RAW · DNG · HEIC · JXL', 'mosaic'), ('Develop', 'demosaic · camera colour', 'flat'),
          ('Grade', 'layers · curves · looks', 'none'), ('Select', 'masks · by box · by model', 'dim'),
          ('Write', 'AVIF · JXL · TIFF · JPEG', 'none')]
FILTERS = {'mosaic': '<feColorMatrix type="saturate" values="0"/><feComponentTransfer>' + ''.join(f'<feFunc{c} type="linear" slope="1.5" intercept=".12"/>' for c in 'RGB') + '</feComponentTransfer>',
           'flat': '<feColorMatrix type="saturate" values=".38"/><feComponentTransfer>' + ''.join(f'<feFunc{c} type="linear" slope=".62" intercept=".2"/>' for c in 'RGB') + '</feComponentTransfer>',
           'dim': '<feColorMatrix type="saturate" values=".25"/><feComponentTransfer>' + ''.join(f'<feFunc{c} type="linear" slope=".5"/>' for c in 'RGB') + '</feComponentTransfer>'}


def stages(height, horizon):
    defs, art = scene(height, horizon)
    wide, shift = W // len(STAGES), 1152 - SUN   # the sun sets in the last panel
    defs += ''.join(f'<filter id="{k}" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB">{v}</filter>' for k, v in FILTERS.items())
    defs += ('<pattern id="cfa" width="12" height="12" patternUnits="userSpaceOnUse"><rect width="12" height="12" fill="#3ddc84"/>'
             '<rect width="6" height="6" fill="#ff5a5f"/><rect x="6" y="6" width="6" height="6" fill="#4f7dff"/></pattern>'
             '<linearGradient id="foot" x2="0" y2="1"><stop stop-color="#080612" stop-opacity="0"/><stop offset=".45" stop-color="#080612" stop-opacity=".72"/><stop offset="1" stop-color="#080612" stop-opacity=".95"/></linearGradient>'
             + ''.join(f'<clipPath id="p{i}"><rect x="{i * wide}" width="{wide}" height="{height}"/></clipPath>' for i in range(len(STAGES)))
             + f'<g id="scene"><g transform="translate({shift} 0)">{art}</g></g>')
    body = []
    for i, (name, _, look) in enumerate(STAGES):
        seen = '' if look == 'none' else f' filter="url(#{look})"'
        body.append(f'<g clip-path="url(#p{i})"><g{seen}><use href="#scene" clip-path="url(#p{i})"/></g>')
        if name == 'Read':
            body.append(f'<rect x="{i * wide}" width="{wide}" height="{height}" fill="url(#cfa)" style="mix-blend-mode:multiply"/>')
        if name == 'Select':                     # all but the far ridge, selected: its own colour back, an outline that marches
            line = ' '.join(f'{x},{horizon - max(ridge(row, x - shift) for row in RIDGES[1:]):.1f}' for x in range(i * wide - 12, (i + 1) * wide + 13, 6))
            shape = f'{i * wide - 12},{horizon} {line} {(i + 1) * wide + 12},{horizon}'
            body.append(f'<polygon points="{shape}" fill="#9d8bea" fill-opacity=".62"/>'
                        f'<polygon class="ants" points="{shape}" fill="none" stroke="#fff" stroke-width="2" stroke-dasharray="8 6"/>')
        body.append('</g>')
    body.append(f'<rect y="{height - 150}" width="{W}" height="150" fill="url(#foot)"/>')
    for i, (name, what, _) in enumerate(STAGES):
        x = i * wide
        if i:
            body.append(f'<rect x="{x - 1}" width="2" height="{height}" fill="#080612" opacity=".75"/>')
        body.append(f'<text x="{x + 22}" y="{height - 50}" font-size="25" font-weight="600" fill="#fff">{name}</text>'
                    f'<text x="{x + 22}" y="{height - 23}" font-size="17" fill="#c9c2e6">{what}</text>')
    save('stages.svg', height, 'An illustration: one landscape across five panels, as a sensor mosaic, developed, graded, with a mountain selected, and finished',
         defs, ''.join(body), 18)



def mark(cx, cy, size):
    """The engine's mark alone, cut from the lockup."""
    svg = (OUT / 'logo-dark.svg').read_text()
    return (f'<svg x="{cx - size / 2}" y="{cy - size / 2}" width="{size}" height="{size}" viewBox="0 0 240 240">'
            + svg[svg.index('>') + 1:].rstrip())


# JPEG to AVIF on the 24 MP fixture, as docs/guide/measured.md has it
REQUEST = [('source', 'lake.jpg'), ('input', 'Jpeg'), ('encode', 'Avif'), ('quality', '60'), ('speed', '6'), ('sink', 'lake.avif')]
REPORT = [('Read', 'JPEG, 8.04 MB'), ('Wrote', 'AVIF, 2.58 MB'), ('Took', '1.28 s')]


def receipt(height, horizon):
    defs, art = scene(height, horizon, sun=False)
    defs += ('<filter id="drop" x="-.3" y="-.3" width="1.6" height="1.6"><feDropShadow dx="0" dy="14" stdDeviation="16" flood-color="#05030d" flood-opacity=".6"/></filter>'
             '<linearGradient id="paper" x2=".25" y2="1"><stop stop-color="#fffaf4"/><stop offset="1" stop-color="#ecdff0"/></linearGradient>'
             '<radialGradient id="halo"><stop stop-color="#cdbcff" stop-opacity=".75"/><stop offset=".45" stop-color="#b48ae0" stop-opacity=".28"/><stop offset="1" stop-color="#b48ae0" stop-opacity="0"/></radialGradient>')
    mid, cy = W // 2, horizon - 158
    body = [f'<g transform="translate({mid - SUN} 0)">{art}</g><rect width="{W}" height="{height}" fill="#080612" opacity=".2"/>',
            f'<circle cx="{mid}" cy="{cy}" r="210" fill="url(#halo)"/>']
    # pixels in as they come, out in order
    rnd = random.Random(9)
    for i in range(30):
        t = i / 29
        x, y = 452 + t * 84, cy + rnd.uniform(-1, 1) * (62 * (1 - t) + 5)
        s = round(13 - 8 * t)
        body.append(f'<rect class="s s{i % 3}" x="{x:.0f}" y="{y - s / 2:.0f}" width="{s}" height="{s}" fill="{rnd.choice(["#9d8bea", "#e6a6cb", "#ffd0ac", "#7b68d8", "#e6dfff"])}" opacity="{.35 + .6 * t:.2f}"/>')
    for i in range(6):
        for j in (-1, 0, 1):
            body.append(f'<rect x="{mid + 118 + i * 19}" y="{cy + j * 19 - 5.5}" width="11" height="11" fill="{mixed("#cfc3ff", "#ffe4ca", i / 5)}" opacity="{.45 + .1 * i:.2f}"/>')
    body.append(mark(mid, cy, 214))
    # what was asked
    x, y, w, h = 76, cy - 158, 368, 316
    body.append(f'<g filter="url(#drop)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="16" fill="#0e0a20" fill-opacity=".86" stroke="#cfc3ff" stroke-opacity=".28"/></g>'
                f'<text x="{x + 30}" y="{y + 50}" font-size="25" font-weight="600" fill="#fff">You ask</text>')
    for i, (key, value) in enumerate(REQUEST):
        body.append(f'<text class="m" x="{x + 30}" y="{y + 98 + i * 36}" font-size="19" fill="#9a90c4">{key}</text>'
                    f'<text class="m" x="{x + 150}" y="{y + 98 + i * 36}" font-size="19" fill="#f3efff">{value}</text>')
    # what was done, on paper
    x, y, w, h, tooth = 866, cy - 176, 336, 340, 14
    teeth = ' '.join(f'{x + w - i * tooth},{y + h + (tooth * .7 if i % 2 else 0):.1f}' for i in range(w // tooth + 1))
    ink, soft = '#241a4d', '#8b7fae'
    body.append(f'<g transform="rotate(2.2 {x + w / 2} {cy})"><polygon points="{x},{y} {x + w},{y} {teeth}" fill="url(#paper)" filter="url(#drop)"/>'
                f'<text x="{x + 30}" y="{y + 54}" font-size="25" font-weight="600" fill="{ink}">Your receipt</text>'
                f'<path d="M{x + 30} {y + 78}H{x + w - 30}" stroke="{soft}" stroke-width="1.5" stroke-dasharray="4 5"/>')
    for i, (key, value) in enumerate(REPORT):
        body.append(f'<text x="{x + 30}" y="{y + 116 + i * 36}" font-size="19" fill="{soft}">{key}</text>'
                    f'<text x="{x + w - 30}" y="{y + 116 + i * 36}" font-size="19" font-weight="500" text-anchor="end" fill="{ink}">{value}</text>')
    body.append(f'<path d="M{x + 30} {y + 214}H{x + w - 30}" stroke="{soft}" stroke-width="1.5" stroke-dasharray="4 5"/>'
                f'<text x="{x + 30}" y="{y + 278}" font-size="20" fill="{ink}">Saved</text>'
                f'<text x="{x + w - 30}" y="{y + 284}" font-size="46" font-weight="700" text-anchor="end" fill="#6a4fd0">68%</text></g>')
    # and when it cannot be done
    y = height - 92
    body.append(f'<rect x="76" y="{y}" width="{W - 152}" height="60" rx="16" fill="#0e0a20" fill-opacity=".95" stroke="#ffc48a" stroke-opacity=".5"/>'
                f'<circle cx="108" cy="{y + 30}" r="6" fill="#ffc48a"/>'
                f'<text x="130" y="{y + 37}" font-size="20" fill="#d8d0ee"><tspan font-weight="600" fill="#ffc48a">Refused:</tspan> you said PNG, the file is a JPEG.</text>'
                f'<text x="{W - 106}" y="{y + 37}" font-size="20" text-anchor="end" fill="#d8d0ee">Change <tspan class="m" font-size="18" fill="#fff">request.input</tspan>. Nothing was written.</text>')
    save('receipt.svg', height, 'You ask for a JPEG to become an AVIF at quality 60; the engine does it and hands back a receipt: 8.04 MB read, 2.58 MB written, 1.28 seconds, 68% saved. A request that disagrees with the file is refused, naming the field to change, and nothing is written.',
         defs, ''.join(body), 18)


# a step, and the levels a channel has left once each step before it has rounded (none lost yet: 0)
STEPS = [('Decode', 0), ('Lens', 24), ('Colour', 17), ('Grade', 13), ('Resize', 10), ('Write', 8)]


def pipeline(row, gutter):
    defs, art = scene(400, 262)
    height, wide, top = 2 * row + gutter, W / len(STEPS), 262 - row + 30
    defs += f'<g id="scene">{art}</g><clipPath id="strip"><rect y="{top}" width="{W}" height="{row}"/></clipPath>'
    defs += '<linearGradient id="shade" x2="0" y2="1"><stop stop-color="#080612" stop-opacity=".6"/><stop offset="1" stop-color="#080612" stop-opacity="0"/></linearGradient>'
    defs += ''.join(f'<filter id="n{n}" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feComponentTransfer>'
                    + ''.join(f'<feFunc{c} type="discrete" tableValues="{" ".join(f"{i / (n - 1):.3f}" for i in range(n))}"/>' for c in 'RGB')
                    + '</feComponentTransfer></filter>' for _, n in STEPS if n)
    defs += ''.join(f'<clipPath id="c{i}"><rect x="{i * wide:.2f}" y="{top}" width="{wide + .5:.2f}" height="{row}"/></clipPath>' for i in range(len(STEPS)))
    low = row + gutter
    body = [f'<rect width="{W}" height="{height}" fill="#0b0816"/>', f'<g transform="translate(0 {-top})">']
    for i, (_, n) in enumerate(STEPS):
        seen = f' filter="url(#n{n})"' if n else ''
        body.append(f'<g{seen}><use href="#scene" clip-path="url(#c{i})"/></g>')
    body.append(f'</g><g transform="translate(0 {low - top})"><use href="#scene" clip-path="url(#strip)"/></g>')
    for y, title, note in ((0, 'Rounded at every step', 'the sky breaks into bands'), (low, 'Rounded once', 'PIXL: the sky stays a sky')):
        body.append(f'<rect y="{y}" width="{W}" height="70" fill="url(#shade)"/>'
                    f'<text x="28" y="{y + 44}" font-size="25" font-weight="600" fill="#fff">{title}</text>'
                    f'<text x="{W - 28}" y="{y + 44}" font-size="19" text-anchor="end" fill="#d8d0ee">{note}</text>')
    y = row + gutter / 2
    first, last = wide / 2, W - wide / 2
    body.append(f'<path d="M{first} {y - 12}H{last}" stroke="#9d8bea" stroke-opacity=".45" stroke-width="2"/>')
    for i, (name, n) in enumerate(STEPS):
        x = (i + .5) * wide
        end = i == len(STEPS) - 1
        body.append((f'<circle cx="{x:.0f}" cy="{y - 12}" r="13" fill="none" stroke="#ffd0ac" stroke-width="2"/>' if end else '')
                    + f'<circle cx="{x:.0f}" cy="{y - 12}" r="6" fill="{"#ffd0ac" if end else "#cfc3ff"}"/>'
                    f'<text x="{x:.0f}" y="{y + 25}" font-size="19" font-weight="500" text-anchor="middle" fill="{"#ffd0ac" if end else "#e6dfff"}">{name}</text>')
    save('pipeline.svg', height, 'The same sunset twice, crossing decode, lens, colour, grade, resize and write. Rounded at every step, its sky breaks into coarser and coarser bands; rounded once at the end, as PIXL does, it stays smooth. The banding is exaggerated.',
         defs, ''.join(body), 18)


if __name__ == '__main__':
    hero('hero.svg', 520, 400, 96, 560, 18)
    hero('social.svg', 640, 494, 140, 680, 0)
    stages(400, 262)
    receipt(600, 444)
    pipeline(236, 84)
