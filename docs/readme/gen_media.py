"""One scene, every medium: the lake of gen_hero.py as film, sound, vectors, 3D and a graph.

media.svg (six panels), motion.svg, sound.svg, design.svg, space.svg, graph.svg, and dusk.svg,
the scene alone (the website's hero).

usage: gen_media.py DOCS_README_DIR
"""
import math, random

from gen_hero import (MIST, RIDGES, SKY, SUN, W, mix, mixed, ramp, rgb, ridge, save, scene, stops)

INK, LAV, PEACH, NIGHT = '#fff', '#cfc3ff', '#ffd0ac', '#0b0816'
# the light of an hour: channel slopes and lifts over the dusk the scene is drawn in
HOURS = {'night': ((.34, .42, .72), (0, .01, .05)), 'dawn': ((1.12, .92, .86), (.1, .05, .06)),
         'day': ((.72, 1.12, 1.12), (.12, .22, .28)), 'dusk': ((1, 1, 1), (0, 0, 0)), 'ember': ((1.25, .74, .62), (.05, 0, 0))}


def hour_filters():
    return ''.join(f'<filter id="{name}" x="0" y="0" width="1" height="1" color-interpolation-filters="sRGB"><feComponentTransfer>'
                   + ''.join(f'<feFunc{c} type="linear" slope="{s}" intercept="{i}"/>' for c, s, i in zip('RGB', *light))
                   + '</feComponentTransfer></filter>' for name, light in HOURS.items())


def text(x, y, size, words, fill=INK, weight=600, anchor='start', mono=False):
    return (f'<text{" class=\"m\"" if mono else ""} x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" text-anchor="{anchor}" fill="{fill}">{words}</text>')


def skyline(row, x0, x1, horizon, shift=0, step=6):
    return ' '.join(f'{x},{horizon - ridge(row, x - shift):.1f}' for x in range(int(x0) - step, int(x1) + 2 * step, step))


def bars(x0, x1, horizon, shift, scale=1.0, step=8, thick=4.5, seed=2):
    """The mountains as a waveform, mirrored in the lake."""
    rnd, out, x = random.Random(seed), [], x0 + step / 2
    while x < x1:
        swell = .5 + .5 * abs(math.sin(x / 23) * math.sin(x / 71 + 1))
        up = max(5, max(ridge(r, x - shift) for r in RIDGES) * (.5 + .75 * swell) * rnd.uniform(.72, 1.12) * scale)
        colour = mixed(PEACH, '#7b68d8', min(1, abs(x - SUN - shift) / 420))
        n = rnd.randrange(5)
        out.append(f'<rect class="b b{n}" x="{x - thick / 2:.1f}" y="{horizon - up - 2:.1f}" width="{thick}" height="{up:.1f}" rx="{thick / 2}" fill="{colour}"/>'
                   f'<rect class="d b{n}" x="{x - thick / 2:.1f}" y="{horizon + 3}" width="{thick}" height="{up * .62:.1f}" rx="{thick / 2}" fill="{colour}" opacity=".3"/>')
        x += step
    return ''.join(out)


def handles(x, y, dx, dy):
    return (f'<path d="M{x - dx:.1f} {y - dy:.1f}L{x + dx:.1f} {y + dy:.1f}" stroke="{PEACH}" stroke-width="1.6"/>'
            + ''.join(f'<circle cx="{x + s * dx:.1f}" cy="{y + s * dy:.1f}" r="4" fill="{NIGHT}" stroke="{PEACH}" stroke-width="1.8"/>' for s in (-1, 1)))


def outlines(x0, x1, horizon, shift, active, every=58):
    """The hills as paths, their finest waves left out: strokes, anchors, and one path's handles."""
    out, hills = [], [(row[0], row[1][:2]) for row in RIDGES]
    for i, row in enumerate(hills):
        lit = i == active
        out.append(f'<polyline points="{skyline(row, x0, x1, horizon, shift)}" fill="none" stroke="{PEACH if lit else "#9d8bea"}" '
                   f'stroke-opacity="{1 if lit else .75}" stroke-width="{2.4 if lit else 1.6}"/>')
    for i, row in enumerate(hills[:3]):
        for k, x in enumerate(range(int(x0) + 18 + 13 * i, int(x1), every)):
            y = horizon - ridge(row, x - shift)
            if i == active and k % 2:
                slope = (ridge(row, x + 4 - shift) - ridge(row, x - 4 - shift)) / 8
                out.append(handles(x, y, 30, -30 * slope))
            out.append(f'<rect x="{x - 4:.1f}" y="{y - 4:.1f}" width="8" height="8" fill="{PEACH if i == active else NIGHT}" stroke="{PEACH if i == active else LAV}" stroke-width="1.6"/>')
    return ''.join(out)


def chosen(x, y, w, h):
    """A selection: a box and its eight handles."""
    grips = ''.join(f'<rect x="{x + w * i / 2 - 4:.1f}" y="{y + h * j / 2 - 4:.1f}" width="8" height="8" fill="#fff" stroke="#7b68d8" stroke-width="1.5"/>'
                    for i in range(3) for j in range(3) if (i, j) != (1, 1))
    return f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="none" stroke="#cfc3ff" stroke-width="1.6"/>{grips}'


def land(x, z):
    """The terrain's height."""
    rise = min(1, max(0, (z - 1.7) / 3.2)) ** 1.25
    h = .5 + .5 * math.sin(x * 1.35 + 1.7) * math.cos(z * .8 + .6)
    h += .3 * math.sin(x * 2.3 + z * 1.3) + .13 * math.sin(x * 4.3 - z * 2.2) + .05 * math.sin(x * 8.7 + z * 4)
    return max(-.02, rise * max(0, h) * 1.75)


def terrain(cx, x0, x1, horizon, bottom, cols, rows, wire):
    """The terrain as a lit mesh, far to near. wire(sx) in 0..1: 1 is lines alone."""
    near, far, eye = 1.0, 6.4, 1.0
    focal, out = (bottom - horizon) * near / eye, []
    lamp = (-.35, .62, -.7)
    zs = [far * (near / far) ** (j / rows) for j in range(rows + 1)]

    def at(i, z):
        x = (i / cols - .5) * 2 * ((x1 - x0) / 2 / focal) * z * 1.06
        h = land(x, z)
        return (x, h, z), (cx + x * focal / z, horizon + (eye - h) * focal / z)

    for j in range(rows):
        for i in range(cols):
            quad = [at(i, zs[j]), at(i + 1, zs[j]), at(i + 1, zs[j + 1]), at(i, zs[j + 1])]
            flat = [p[1] for p in quad]
            if max(p[0] for p in flat) < x0 or min(p[0] for p in flat) > x1:
                continue
            (a, _), (b, _), _, (d, _) = quad
            u, v = [b[k] - a[k] for k in range(3)], [d[k] - a[k] for k in range(3)]
            n = [u[1] * v[2] - u[2] * v[1], u[2] * v[0] - u[0] * v[2], u[0] * v[1] - u[1] * v[0]]
            size = math.sqrt(sum(c * c for c in n)) or 1
            light = abs(sum(c / size * l for c, l in zip(n, lamp)))
            height = sum(p[0][1] for p in quad) / 4
            base = mix(rgb('#1c1450'), rgb('#8f74d3'), min(1, height / 1.5))
            colour = mix(mix(rgb('#0d0a24'), base, .35 + .8 * light), rgb('#ffc9b0'), max(0, light - .72) * 1.5)
            colour = mix(colour, rgb(MIST), .38 * ((zs[j] - near) / (far - near)) ** 1.6)
            lines = wire(sum(p[0] for p in flat) / 4)
            solid = min(1, 1.35 - 1.25 * lines)
            out.append('<path d="M%sz" fill="#%02x%02x%02x"%s stroke-opacity="%.2f"/>'
                       % ('L'.join(f'{x:.0f} {y:.0f}' for x, y in flat), *(min(255, max(0, round(c))) for c in colour),
                          f' fill-opacity="{solid:.2f}"' if solid < 1 else '', .08 + .55 * lines))
    return f'<g stroke="{LAV}" stroke-width=".9">{"".join(out)}</g>'


def sky(horizon, sun=SUN, up=112, r=27):
    """A sky of its own, its sun wherever it is wanted."""
    defs = (f'<linearGradient id="sk" x2="0" y2="1">{stops(SKY)}</linearGradient>'
            f'<radialGradient id="gl"><stop stop-color="#ffdcb8" stop-opacity=".9"/><stop offset=".22" stop-color="#f3a6c4" stop-opacity=".5"/>'
            f'<stop offset=".6" stop-color="#ee86c0" stop-opacity=".16"/><stop offset="1" stop-color="#ee86c0" stop-opacity="0"/></radialGradient>')
    rnd = random.Random(21)
    stars = ''.join(f'<rect class="s s{i % 4}" x="{rnd.uniform(0, W):.0f}" y="{rnd.uniform(0, horizon * .6):.0f}" width="{(s := rnd.choice([1.2, 1.6, 2.2]))}" height="{s}" '
                    f'fill="#e6dfff" opacity="{rnd.uniform(.2, .8):.2f}"/>' for i in range(90))
    art = (f'<rect width="{W}" height="{horizon}" fill="url(#sk)"/>{stars}<circle cx="{sun}" cy="{horizon - up + 20}" r="380" fill="url(#gl)"/>'
           f'<circle cx="{sun}" cy="{horizon - up}" r="{r}" fill="#fff5e8"/>')
    return defs, art


def feet(height, names, wide):
    out = [f'<rect y="{height - 150}" width="{W}" height="150" fill="url(#foot)"/>']
    for i, (name, what) in enumerate(names):
        x = i * wide
        if i:
            out.append(f'<rect x="{x - 1:.1f}" width="2" height="{height}" fill="#080612"/>')
        out.append(text(f'{x + 18:.0f}', height - 48, 24, name) + text(f'{x + 18:.0f}', height - 22, 15.5, what, '#c9c2e6', 400))
    return ''.join(out)


FOOT = ('<linearGradient id="foot" x2="0" y2="1"><stop stop-color="#080612" stop-opacity="0"/><stop offset=".45" stop-color="#080612" stop-opacity=".74"/>'
        '<stop offset="1" stop-color="#080612" stop-opacity=".96"/></linearGradient>')


def clip(name, x, y, w, h, r=0):
    return f'<clipPath id="{name}"><rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{r}"/></clipPath>'


def media(height=440, horizon=292):
    defs, art = scene(height, horizon)
    names = [('Photo', 'RAW to HDR'), ('Video', 'cut, grade, retime'), ('Sound', 'mix, play, master'),
             ('Vector', 'paths, type, print'), ('3D', 'scenes, simulation'), ('Design', 'layout, components')]
    wide = W / 6
    shift = round(wide / 2) - SUN
    defs += hour_filters() + FOOT + f'<g id="scene">{art}</g>' + ''.join(clip(f'p{i}', i * wide, 0, wide, height) for i in range(6))
    box = [i * wide for i in range(7)]
    body = [f'<rect width="{W}" height="{height}" fill="{NIGHT}"/>',
            f'<g clip-path="url(#p0)"><use href="#scene" x="{shift}"/></g>']
    # film: one view, three hours
    x, tall = box[1], 128
    body.append(f'<g clip-path="url(#p1)"><rect x="{x}" width="{wide}" height="{height}" fill="#07050f"/>')
    for k, light in enumerate(('dawn', 'day', 'ember', 'night')):
        y = -26 + k * (tall + 10)
        defs += clip(f'f{k}', x + 26, y, wide - 52, tall, 4)
        body.append(f'<g clip-path="url(#f{k})"><g filter="url(#{light})"><use href="#scene" transform="translate({x + wide / 2 - SUN * .62:.1f} {y + tall - horizon * .62 - 18:.1f}) scale(.62)"/></g></g>')
    for side in (x + 8, x + wide - 18):
        body += [f'<rect x="{side:.1f}" y="{y}" width="10" height="13" rx="2.5" fill="#cfc3ff" opacity=".34"/>' for y in range(6, height, 25)]
    body.append('</g>')
    # sound: the hills, played
    body.append(f'<g clip-path="url(#p2)"><rect x="{box[2]}" width="{wide}" height="{height}" fill="url(#sky)" opacity=".5"/>{bars(box[2], box[3], horizon, SUN * -1 + box[2] + 150, 1.15)}</g>')
    # vector: the hills, drawn
    body.append(f'<g clip-path="url(#p3)">' + ''.join(f'<path d="M{v:.0f} 0V{height}" stroke="#cfc3ff" stroke-opacity=".07"/>' for v in range(int(box[3]) + 12, int(box[4]), 24))
                + ''.join(f'<path d="M{box[3]:.0f} {v}H{box[4]:.0f}" stroke="#cfc3ff" stroke-opacity=".07"/>' for v in range(4, height, 24))
                + f'<circle cx="{box[3] + 118:.0f}" cy="{horizon - 178}" r="34" fill="{PEACH}" fill-opacity=".14" stroke="{PEACH}" stroke-width="2"/>'
                + chosen(box[3] + 84, horizon - 212, 68, 68) + outlines(box[3], box[4], horizon, 90, 1, 46) + '</g>')
    # 3D: the hills, built
    body.append(f'<g clip-path="url(#p4)"><rect x="{box[4]}" width="{wide}" height="{horizon}" fill="url(#sky)"/><circle cx="{box[4] + 150:.0f}" cy="{horizon - 190}" r="22" fill="#fff5e8"/>'
                f'<circle cx="{box[4] + 150:.0f}" cy="{horizon - 190}" r="40" fill="#ffe9d0" opacity=".5" filter="url(#soft)"/>'
                + terrain(box[4] + wide / 2, box[4], box[5], horizon - 34, height + 20, 26, 22, lambda sx: .42) + '</g>')
    # design: the hills, in a product
    x, y, w, h = box[5] + 42, 38, wide - 84, 262
    defs += clip('ph', x, y, w, h, 18)
    body.append(f'<g clip-path="url(#p5)"><rect x="{box[5]}" width="{wide}" height="{height}" fill="#171130"/>'
                + ''.join(f'<circle cx="{u}" cy="{v}" r="1.2" fill="#cfc3ff" opacity=".22"/>' for u in range(int(box[5]) + 14, W, 20) for v in range(14, height, 20))
                + f'<g clip-path="url(#ph)"><rect x="{x}" y="{y}" width="{w}" height="{h}" fill="#f6f1ff"/><use href="#scene" transform="translate({x + w / 2 - SUN * .5:.1f} {y + 128 - horizon * .5:.1f}) scale(.5)" clip-path="url(#pic)"/>'
                f'<rect x="{x}" y="{y + 150}" width="{w}" height="{h - 150}" fill="#f6f1ff"/>'
                f'<rect x="{x + 14}" y="{y + 168}" width="{w * .62:.0f}" height="11" rx="5.5" fill="#241a4d"/><rect x="{x + 14}" y="{y + 188}" width="{w * .8:.0f}" height="7" rx="3.5" fill="#b9acd8"/>'
                f'<rect x="{x + 14}" y="{y + 202}" width="{w * .5:.0f}" height="7" rx="3.5" fill="#b9acd8"/><rect x="{x + 14}" y="{y + 222}" width="{w - 28:.0f}" height="26" rx="13" fill="#6a4fd0"/></g>'
                + chosen(x + 6, y + 216, w - 12, 38) + '</g>')
    defs += clip('pic', 0, 0, W + 320, 420)
    save('media.svg', height, 'An illustration: one mountain lake in six panels, as a photograph, as frames of film from dawn to night, as a waveform mirrored in the water, as vector paths with their handles, as a lit 3D mesh, and inside a phone design',
         defs, ''.join(body) + feet(height, names, wide), 18)


def motion(height=560, horizon=262):
    """A day in one panorama, and the timeline that made it."""
    view = 330
    defs, art = scene(400, horizon)
    hours = ['night', 'night', 'dawn', 'dawn', 'day', 'day', 'dusk', 'dusk', 'ember', 'night']
    defs += hour_filters() + f'<g id="scene">{art}</g>'
    wide, body = W / len(hours), [f'<rect width="{W}" height="{height}" fill="#0a0716"/>']
    for i, light in enumerate(hours):            # each hour fades into the next
        x = i * wide
        defs += (f'<linearGradient id="m{i}g" gradientUnits="userSpaceOnUse" x1="{x - wide * .5:.1f}" x2="{x + wide * .5:.1f}"><stop stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>'
                 f'<mask id="m{i}" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{view}"><rect x="{x - wide * .5:.1f}" width="{W}" height="{view}" fill="{"#fff" if not i else f"url(#m{i}g)"}"/></mask>'
                 + clip(f'v{i}', max(0, x - wide * .5), 0, W, view))
        body.append(f'<g mask="url(#m{i})"><g clip-path="url(#v{i})"><g filter="url(#{light})"><use href="#scene"/></g></g></g>')
    # tracking marks on the sun, and light rays from it
    y = horizon - 112
    defs += '<radialGradient id="ray"><stop stop-color="#fff1dc" stop-opacity=".5"/><stop offset="1" stop-color="#fff1dc" stop-opacity="0"/></radialGradient>' + clip('view', 0, 0, W, view)
    rays = ''.join(f'<polygon points="{SUN},{y} {SUN + 460 * math.cos(a):.0f},{y + 460 * math.sin(a):.0f} {SUN + 460 * math.cos(a + .07):.0f},{y + 460 * math.sin(a + .07):.0f}" fill="url(#rayu)"/>'
                   for a in [k * .449 + .13 * math.sin(k * 5) for k in range(14)])
    defs += f'<radialGradient id="rayu" gradientUnits="userSpaceOnUse" cx="{SUN}" cy="{y}" r="430"><stop stop-color="#fff1dc" stop-opacity=".42"/><stop offset="1" stop-color="#fff1dc" stop-opacity="0"/></radialGradient>'
    body.append(f'<g clip-path="url(#view)">{rays}</g>')
    for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        body.append(f'<path d="M{SUN + sx * 46} {y + sy * 28}V{y + sy * 46}H{SUN + sx * 28}" fill="none" stroke="#fff" stroke-width="2.4"/>')
    body.append(f'<path d="M{SUN - 300} {y + 74}Q{SUN - 130} {y - 58} {SUN - 52} {y}" fill="none" stroke="#fff" stroke-opacity=".75" stroke-width="2" stroke-dasharray="2 8" stroke-linecap="round"/>')
    # the timeline
    top = view + 26
    left, right = 120, W - 28
    for name, dy in (('V2', 24), ('V1', 84), ('A1', 158)):
        body.append(text(34, top + dy + 24, 17, name, '#9a90c4', 500, mono=True))
    body += [f'<path d="M{left + k * 46} {top - 12}v{12 if k % 5 == 0 else 6}" stroke="#cfc3ff" stroke-opacity=".5" stroke-width="1.5"/>' for k in range(25)]
    # V2: a title and an effect; V1: the clips, a dissolve, a speed ramp
    for x, w, words, fill in ((left + 90, 230, 'Title', '#4c3d9e'), (left + 640, 300, 'Light rays', '#8a4f8c')):
        body.append(f'<rect x="{x}" y="{top + 18}" width="{w}" height="40" rx="7" fill="{fill}" stroke="#fff" stroke-opacity=".25"/>' + text(x + 16, top + 44, 17, words, INK, 500))
    shots = [(left, 300, 'night'), (left + 304, 262, 'dawn'), (left + 570, 330, 'day'), (left + 904, right - left - 904, 'ember')]
    for i, (x, w, light) in enumerate(shots):
        defs += clip(f't{i}', x, top + 70, w, 62, 7)
        cells = ''.join(f'<use href="#scene" transform="translate({x + k * 92 - 700 * .3 + 20:.1f} {top + 70 - 32:.1f}) scale(.3)" clip-path="url(#cell)"/>' for k in range(int(w // 92) + 1))
        body.append(f'<g clip-path="url(#t{i})"><g filter="url(#{light})">{cells}</g></g><rect x="{x}" y="{top + 70}" width="{w}" height="62" rx="7" fill="none" stroke="#fff" stroke-opacity=".35"/>')
    defs += clip('cell', 640, 0, 304, 400)
    x, w = shots[2][0], shots[2][1]
    body.append(f'<path d="M{x} {top + 120}C{x + w * .35:.0f} {top + 120} {x + w * .3:.0f} {top + 82} {x + w * .52:.0f} {top + 82}S{x + w * .72:.0f} {top + 120} {x + w} {top + 120}" fill="none" stroke="{PEACH}" stroke-width="3"/>'
                + ''.join(f'<circle cx="{cx:.0f}" cy="{cy}" r="5" fill="{NIGHT}" stroke="{PEACH}" stroke-width="2.4"/>' for cx, cy in ((x + 3, top + 120), (x + w * .52, top + 82), (x + w - 3, top + 120))))
    x = shots[1][0]
    body.append(f'<path d="M{x - 26} {top + 131}L{x + 24} {top + 71}M{x - 26} {top + 71}L{x + 24} {top + 131}" stroke="#fff" stroke-width="2" opacity=".85"/>')
    rnd = random.Random(5)
    body.append(f'<rect x="{left}" y="{top + 146}" width="{right - left}" height="44" rx="7" fill="#241a55"/>')
    for x in range(left + 8, right - 4, 7):
        h = 4 + 30 * abs(math.sin(x / 61) * math.sin(x / 17 + 1)) * rnd.uniform(.5, 1)
        body.append(f'<rect x="{x}" y="{top + 168 - h / 2:.1f}" width="3.6" height="{h:.1f}" rx="1.8" fill="#bba9ff"/>')
    body.append(f'<path d="M{SUN} {view - 14}V{height - 12}" stroke="#fff" stroke-width="2.4"/><path d="M{SUN - 11} {view - 2}h22v12l-11 11l-11 -11z" fill="#fff"/>')
    save('motion.svg', height, 'An illustration: a whole day passing across one mountain lake, night to dawn to noon to dusk, with the sun tracked and throwing rays; under it a timeline of titles, clips, a dissolve, a speed ramp and a waveform',
         defs, ''.join(body), 18)


def sound(height=520, horizon=340):
    """The hills are the waveform, the lake its mirror, the stars the notes."""
    defs, art = sky(height, SUN, height - horizon + 118)
    body = [f'<rect width="{W}" height="{height}" fill="{NIGHT}"/>{art}<rect y="{horizon}" width="{W}" height="{height - horizon}" fill="#0a0819" opacity=".86"/>']
    rnd, lanes = random.Random(12), 9
    for j in range(lanes):
        body.append(f'<path d="M0 {40 + j * 17}H{W}" stroke="#cfc3ff" stroke-opacity=".07"/>')
    x, lane = 40, 5
    while x < W - 60:                            # a tune: steps, a few leaps, some chords
        step = rnd.choice([-2, -1, -1, 1, 1, 2, 3, -3])
        lane += step if 0 <= lane + step < lanes else -step
        long = rnd.choice([26, 26, 40, 58])
        for extra in ((0, 2) if rnd.random() < .26 else (0,)):
            row = (lane + extra) % lanes
            body.append(f'<rect class="s s{rnd.randrange(3)}" x="{x}" y="{35 + row * 17}" width="{long}" height="10" rx="5" fill="{mixed(PEACH, "#a48fff", row / (lanes - 1))}" opacity="{rnd.uniform(.62, 1):.2f}"/>')
        x += long + rnd.choice([8, 8, 20, 34])
    body.append(bars(0, W, horizon, 0, 1.28, 9, 5.4))
    body.append(f'<path d="M0 {horizon}H{W}" stroke="#ffd9b8" stroke-opacity=".55" stroke-width="1.5"/>')
    save('sound.svg', height, 'An illustration: the mountain range as a waveform, mirrored in the lake below it, under a sky of notes laid out like a piano roll',
         defs, ''.join(body), 18)


def design(height=560, horizon=404):
    """Drawn on the left, painted in the middle, a product on the right."""
    defs, art = scene(height, horizon)
    defs += (f'<linearGradient id="show" gradientUnits="userSpaceOnUse" x1="250" x2="560"><stop stop-color="#000"/><stop offset="1" stop-color="#fff"/></linearGradient>'
             f'<mask id="reveal" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{height}"><rect width="{W}" height="{height}" fill="url(#show)"/></mask>'
             f'<linearGradient id="hide" gradientUnits="userSpaceOnUse" x1="380" x2="640"><stop stop-color="#fff"/><stop offset="1" stop-color="#000"/></linearGradient>'
             f'<mask id="lines" maskUnits="userSpaceOnUse" x="0" y="0" width="{W}" height="{height}"><rect width="{W}" height="{height}" fill="url(#hide)"/></mask>'
             '<filter id="drop" x="-.3" y="-.3" width="1.6" height="1.6"><feDropShadow dx="0" dy="16" stdDeviation="18" flood-color="#05030d" flood-opacity=".7"/></filter>'
             f'<g id="scene">{art}</g>')
    grid = ''.join(f'<path d="M{v} 0V{height}" stroke="#cfc3ff" stroke-opacity=".06"/>' for v in range(0, 700, 28)) + ''.join(f'<path d="M0 {v}H700" stroke="#cfc3ff" stroke-opacity=".06"/>' for v in range(0, height, 28))
    body = [f'<rect width="{W}" height="{height}" fill="{NIGHT}"/>{grid}<g mask="url(#reveal)"><use href="#scene"/></g>',
            f'<g mask="url(#lines)">{outlines(0, 640, horizon, 0, 1, 64)}<path d="M0 {horizon}H640" stroke="#9d8bea" stroke-width="1.6"/></g>']
    # a brush stroke across the sky: dabs whose size is the pen's pressure
    rnd = random.Random(8)
    for i in range(210):
        t = i / 209
        x = 316 + 470 * t
        y = 262 - 118 * math.sin(t * 2.6 + .1) - 42 * math.sin(t * 6.2)
        r = 3 + 27 * math.sin(math.pi * min(1, t * 1.06)) ** .8 * (.8 + .2 * math.sin(t * 17))
        body.append(f'<ellipse cx="{x:.1f}" cy="{y:.1f}" rx="{r:.1f}" ry="{r * .5:.1f}" transform="rotate({-38 + 24 * t:.0f} {x:.1f} {y:.1f})" fill="{mixed("#ff9fb8", "#ffe0b8", t) if rnd.random() < .82 else mixed("#e27fb4", "#ffc48a", t)}" opacity="{rnd.uniform(.5, .82):.2f}"/>')
    # type, on its lines
    body.append(f'<path d="M36 82H330M36 160H330" stroke="{PEACH}" stroke-opacity=".55" stroke-dasharray="4 5"/>'
                f'<text x="40" y="160" font-size="112" font-weight="700" letter-spacing="-4" fill="#cfc3ff" fill-opacity=".1" stroke="#e6dfff" stroke-width="2">Dusk</text>')
    # two artboards of one component
    for i, (x, y, w, h, pic) in enumerate(((812, 74, 226, 412, 214), (1072, 120, 172, 320, 160))):
        defs += clip(f'a{i}', x, y, w, h, 26) + clip(f'i{i}', x, y, w, pic)
        k = pic / horizon * 1.02
        rows = ''.join(f'<rect x="{x + 20}" y="{y + pic + 72 + j * 13}" width="{(w - 40) * s:.0f}" height="6" rx="3" fill="#b9acd8"/>' for j, s in enumerate((1, .86, .55)[:3 - i]))
        body.append(f'<g filter="url(#drop)"><rect x="{x}" y="{y}" width="{w}" height="{h}" rx="26" fill="#f8f4ff"/></g><g clip-path="url(#a{i})">'
                    f'<g clip-path="url(#i{i})"><use href="#scene" transform="translate({x + w * .52 - SUN * k:.1f} {y - 26 * k:.1f}) scale({k:.3f})"/></g>'
                    + text(x + 20, y + pic + 46, 24 if not i else 20, 'Blue hour', '#241a4d', 700) + rows
                    + f'<rect x="{x + 20}" y="{y + h - 62}" width="{w - 40}" height="40" rx="20" fill="#6a4fd0"/>' + text(x + w / 2, y + h - 36, 16, 'Open', INK, 600, 'middle') + '</g>')
    body.append(chosen(822, 416, 206, 56) + f'<path d="M1038 280H1072" stroke="{PEACH}" stroke-width="2"/><path d="M1038 272v16M1072 272v16" stroke="{PEACH}" stroke-width="2"/>'
                f'<rect x="1035" y="244" width="40" height="22" rx="5" fill="{PEACH}"/>' + text(1055, 260, 14, '34', '#241a4d', 700, 'middle'))
    save('design.svg', height, 'An illustration: a mountain lake drawn as vector paths on the left, painted with a brush stroke in the middle, and set in two sizes of one app design on the right, with type on its baseline',
         defs, ''.join(body), 18)


def space(height=560, horizon=236):
    """The hills as a lit mesh, and particles in a wind above them."""
    sun = 880
    defs, art = sky(horizon + 60, sun, 150, 30)
    defs += '<linearGradient id="haze" x2="0" y2="1"><stop stop-color="#ffd0ac"/><stop offset=".16" stop-color="#a97cc4"/><stop offset=".5" stop-color="#2f2370"/><stop offset="1" stop-color="#0d0a24"/></linearGradient>'
    body = [f'<rect width="{W}" height="{height}" fill="{NIGHT}"/>', art, f'<rect y="{horizon + 60}" width="{W}" height="{height - horizon - 60}" fill="url(#haze)"/>',
            terrain(W / 2, 0, W, horizon, height + 40, 76, 40, lambda sx: min(1, max(0, 1.12 - sx / 560)))]
    rnd = random.Random(17)
    for i in range(520):                         # a ribbon of particles, spreading as it goes
        t = rnd.random() ** .8
        wide = 26 + 74 * t
        off = rnd.gauss(0, .42)
        x = 40 + 1080 * t + 30 * off
        y = 250 - 150 * math.sin(t * 2.7) + 46 * math.sin(t * 8 + off * 1.4) + off * wide
        s = rnd.choice([1.6, 2.2, 3, 4]) * (1.15 - .5 * t)
        body.append(f'<circle class="s s{i % 3}" cx="{x:.0f}" cy="{y:.0f}" r="{s:.1f}" fill="{mixed("#a48fff", PEACH, min(1, t * 1.15))}" opacity="{rnd.uniform(.35, .95):.2f}"/>')
    # the light, and the axes it is placed by
    body.append(f'<g transform="translate(92 {height - 74})" stroke-width="3" stroke-linecap="round" fill="none"><path d="M0 0H52" stroke="#ff8fa8"/><path d="M0 0V-52" stroke="#9fe6b8"/><path d="M0 0L-26 22" stroke="#8fb4ff"/></g>'
                + text(152, height - 68, 17, 'x', '#ff8fa8', 600) + text(86, height - 134, 17, 'y', '#9fe6b8', 600) + text(46, height - 44, 17, 'z', '#8fb4ff', 600))
    save('space.svg', height, 'An illustration: the mountains as a 3D mesh, bare wireframe on the left and lit by a low sun on the right, with a ribbon of particles blowing across them',
         defs, ''.join(body), 18)


# the graph: a node's place, name, size; an edge by its ends
NODES = {'photo': (120, 150, 'Photo', 7), 'clip': (96, 262, 'Clip', 7), 'type': (486, 78, 'Type', 7), 'mesh': (232, 330, 'Scene', 6), 'grade': (356, 172, 'Grade', 9),
         'mask': (232, 66, 'Mask', 6), 'time': (404, 286, 'Retime', 7), 'comp': (640, 196, 'Composite', 13), 'fx': (560, 330, 'Effects', 7),
         'synth': (736, 356, 'Synth', 7), 'mix': (902, 318, 'Mix', 9), 'view': (846, 72, 'Screen', 9), 'file': (1078, 92, 'File', 9), 'play': (1130, 262, 'Speakers', 9), 'print': (1000, 196, 'Print', 7)}
EDGES = ['photo grade', 'clip time', 'type comp', 'mesh fx', 'grade comp', 'mask grade', 'time comp', 'fx comp', 'comp view', 'comp file', 'comp print', 'synth mix', 'mix play']


def graph(height=560, horizon=470):
    """The engine's graph, as a constellation."""
    defs, art = scene(height, horizon, sun=False)
    defs += '<radialGradient id="star"><stop stop-color="#fff" stop-opacity=".95"/><stop offset=".3" stop-color="#cdbcff" stop-opacity=".5"/><stop offset="1" stop-color="#9d8bea" stop-opacity="0"/></radialGradient>'
    body = [art, f'<rect width="{W}" height="{height}" fill="#080612" opacity=".28"/>']
    for i, (a, b) in enumerate(e.split() for e in EDGES):
        (x1, y1, *_), (x2, y2, *_) = NODES[a], NODES[b]
        body.append(f'<path d="M{x1} {y1}L{x2} {y2}" stroke="#cfc3ff" stroke-opacity=".5" stroke-width="1.8"/>'
                    f'<path class="flow f{i % 3}" d="M{x1} {y1}L{x2} {y2}" stroke="{PEACH}" stroke-width="2.6" stroke-linecap="round" stroke-dasharray="1 60"/>')
    for x, y, name, r in NODES.values():
        body.append(f'<circle cx="{x}" cy="{y}" r="{r * 4.4:.0f}" fill="url(#star)" opacity=".75"/><circle cx="{x}" cy="{y}" r="{r}" fill="#fff"/>'
                    + (text(x, y - r - 15, 21, name, INK, 600 if r > 8 else 500, 'middle') if r < 13 else text(x + 22, y + 44, 26, name)))
    save('graph.svg', height, 'An illustration: the engine as a constellation over the lake. Photo, clip, type, scene and synth join through grade, mask, retime and effects into one composite and one mix, which go to the screen, a file, print and the speakers',
         defs, ''.join(body), 18)


def dusk(height=720, horizon=560):
    """The scene alone, for a page to stand on."""
    defs, art = scene(height, horizon)
    save('dusk.svg', height, 'A mountain lake at dusk', defs, art, 0)


dusk()
media()
motion()
sound()
design()
space()
graph()
