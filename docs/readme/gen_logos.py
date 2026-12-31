"""Animated README logos from the PIXL brand lockups (Playroom's build/brand/lockups).

The mark plays the brand kit's reveal once (ring or orbit or blades, then the sphere,
then the pixels, then the wordmark), and keeps one quiet ambient loop after it.
Base styles are the final frame, so reduced motion shows the finished logo.
"""
import re, sys, pathlib

LOCKUPS = pathlib.Path(sys.argv[1])
OUT = {k: pathlib.Path(v) for k, v in (a.split('=') for a in sys.argv[2:])}

SPRING = 'cubic-bezier(.22,1.25,.36,1)'
EASE = 'cubic-bezier(.2,.8,.2,1)'

BASE_CSS = f"""
@keyframes pop{{0%{{transform:scale(0)}}70%{{transform:scale(1.4)}}100%{{transform:scale(1)}}}}
@keyframes sphere{{0%{{transform:scale(0);opacity:0}}60%{{transform:scale(1.12);opacity:1}}100%{{transform:scale(1);opacity:1}}}}
@keyframes flash{{0%{{opacity:0;transform:scale(.4)}}30%{{opacity:.9}}100%{{opacity:0;transform:scale(2.2)}}}}
@keyframes letter{{from{{opacity:0;transform:translateX(-18px)}}to{{opacity:1;transform:none}}}}
@keyframes breathe{{0%,100%{{transform:scale(1)}}50%{{transform:scale(1.035)}}}}
@keyframes drift{{0%,100%{{transform:translate(0,0)}}50%{{transform:translate(5px,-7px)}}}}
.c{{transform-box:view-box;transform-origin:120px 120px}}
.px{{transform-box:fill-box;transform-origin:center}}
.sph{{animation:sphere .9s {SPRING} .85s both,breathe 4.2s ease-in-out 2.6s infinite}}
.fl{{opacity:0;animation:flash 1.1s {EASE} .9s both}}
.hl{{animation:pop .5s {SPRING} 1.45s both}}
.w{{animation:letter .7s {EASE} both}}
@media (prefers-reduced-motion:reduce){{*{{animation:none!important}}.fl{{opacity:0}}}}
"""

FLASH = ('<radialGradient id="fl" cx="50%" cy="50%" r="50%"><stop offset="0" stop-color="#fff" stop-opacity=".9"/>'
         '<stop offset=".4" stop-color="{mid}" stop-opacity=".5"/><stop offset="1" stop-color="{end}" stop-opacity="0"/></radialGradient>')


def split(svg):
    head_end = svg.index('>') + 1
    mark_end = svg.index('</g><path') + 4
    return svg[:head_end], svg[head_end:mark_end], svg[mark_end:-len('</svg>')]


def letters(words, first_delay):
    out, n = [], 0
    for m in re.finditer(r'<path [^>]*/>', words):
        out.append(m.group(0).replace('<path ', f'<path class="w" style="animation-delay:{first_delay + n * 0.06:.2f}s" ', 1))
        n += 1
    return ''.join(out)


def engine(mark):
    mark = mark.replace('<circle cx="120" cy="120" r="110"', '<circle class="ring" pathLength="1000" cx="120" cy="120" r="110"')
    mark = mark.replace('stroke-dasharray="576 700"', 'stroke-dasharray="833.6 1000"')
    mark = mark.replace('<rect x="19.7" y="60"', '<rect class="px head" x="19.7" y="60"')
    # sphere + rim into one breathing group, flash behind it
    mark = re.sub(r'(<circle cx="120" cy="120" r="86" fill="url\(#enginesp\)"/><circle cx="120" cy="120" r="86" fill="url\(#enginerim\)"/>)',
                  r'<circle class="c fl" cx="120" cy="120" r="70" fill="url(#fl)"/><g class="c sph">\1</g>', mark)
    mark = mark.replace('<rect x="73.56"', '<rect class="px hl" x="73.56"')
    # a glint that runs the ring, start to end, every six seconds
    glint = ('<circle class="glint" pathLength="1000" cx="120" cy="120" r="110" fill="none" stroke="#fff" stroke-width="3.6" '
             'stroke-linecap="round" stroke-dasharray="10 990" transform="rotate(-90 120 120)"/>')
    mark = mark.replace('<rect class="px head"', glint + '<rect class="px head"')
    mark = mark.replace('</defs>', FLASH.format(mid='#bba9ff', end='#7b68d8') + '</defs>', 1)
    css = f"""
@keyframes draw{{from{{stroke-dashoffset:833.6}}to{{stroke-dashoffset:0}}}}
@keyframes run{{0%{{stroke-dashoffset:0;opacity:0}}6%{{opacity:.85}}40%{{opacity:.85}}46%,100%{{stroke-dashoffset:-824;opacity:0}}}}
.ring{{animation:draw 1.1s {EASE} .1s both}}
.glint{{opacity:0;animation:run 6s linear 3s infinite}}
.head{{animation:pop .5s {SPRING} 1.15s both,drift 6s ease-in-out 2.6s infinite}}
"""
    return mark, css


def playroom(mark):
    # the six blades, their seams and the outline turn in together
    start = mark.index('<g mask="url(#playrorm)">')
    end = mark.index('<circle cx="120" cy="120" r="38"')
    blades = mark[start:end]
    mark = mark[:start] + '<g class="c blades">' + blades + '</g>' + mark[end:]
    mark = re.sub(r'(<circle cx="120" cy="120" r="38" fill="url\(#playrosp\)"/><circle cx="120" cy="120" r="38" fill="url\(#playrorim\)"/>)',
                  r'<circle class="c fl" cx="120" cy="120" r="44" fill="url(#fl)"/><g class="c sph">\1</g>', mark)
    mark = mark.replace('<rect x="99.48"', '<rect class="px hl" x="99.48"')
    trail = ''.join(f'<rect class="px t" style="animation-delay:{1.55 + i * .12:.2f}s,{2.8 + i * .4:.1f}s" x="{x}" y="{y}" width="{s}" height="{s}" fill="#9d8bea" opacity="{o}"/>'
                    for i, (x, y, s, o) in enumerate([(200, 24, 12, 1), (218, 10, 8, .6), (230, 2, 5, .3)]))
    mark = mark[:-len('</g>')] + trail + '</g>'
    mark = mark.replace('</defs>', FLASH.format(mid='#bba9ff', end='#7b68d8') + '</defs>', 1)
    css = f"""
@keyframes blades{{0%{{transform:rotate(-75deg) scale(.82);opacity:0}}100%{{transform:none;opacity:1}}}}
.blades{{animation:blades 1.1s {SPRING} .05s both}}
.t{{animation:pop .5s {SPRING} both,drift 6s ease-in-out infinite}}
"""
    return mark, css


def space(mark):
    mark = mark.replace('stroke-width="3.2" mask="url(#spacepob)"/>', 'stroke-width="3.2" mask="url(#spacepob)" class="orb" pathLength="500" stroke-dasharray="500"/>')
    mark = mark.replace('stroke="url(#spacepor)" stroke-width="3.2"/></g>', 'stroke="url(#spacepor)" stroke-width="3.2" class="orb" pathLength="500" stroke-dasharray="500"/></g>')
    mark = mark.replace('<rect x="12.6"', '<rect class="px back" x="12.6"')
    mark = re.sub(r'(<g mask="url\(#spacepsm\)">.*?</g>)', r'<circle class="c fl" cx="120" cy="120" r="60" fill="url(#fl)"/><g class="c sph">\1</g>', mark, count=1)
    mark = mark.replace('<rect x="83.28"', '<rect class="px hl" x="83.28"')
    for i, x in enumerate(['176.5', '153.4', '134.1']):
        mark = mark.replace(f'<rect x="{x}"', f'<rect class="px ride" style="animation-delay:{1.5 + i * .12:.2f}s,{2.8 + i * .35:.2f}s" x="{x}"')
    mark = mark.replace('</defs>', FLASH.format(mid='#c4cdff', end='#7486f0') + '</defs>', 1)
    css = f"""
@keyframes orbit{{from{{stroke-dashoffset:500}}to{{stroke-dashoffset:0}}}}
@keyframes bob{{0%,100%{{transform:translate(0,0)}}50%{{transform:translate(-3px,-4px)}}}}
.orb{{animation:orbit 1.3s {EASE} .1s both}}
.back{{animation:pop .5s {SPRING} 1.35s both}}
.ride{{animation:pop .5s {SPRING} both,bob 4.2s ease-in-out infinite}}
"""
    return mark, css


BRANDS = {'engine': engine, 'playroom': playroom, 'spacepixl': space}

for brand, fn in BRANDS.items():
    for theme in ('dark', 'light'):
        key = f'{brand}-{theme}'
        if key not in OUT:
            continue
        svg = (LOCKUPS / f'{brand}-lockup-horizontal-{theme}.svg').read_text()
        head, mark, words = split(svg)
        mark, css = fn(mark)
        label = {'engine': 'PIXL Engine', 'playroom': 'Pixl Playroom', 'spacepixl': 'Space Pixl'}[brand]
        head = head.replace('<svg ', f'<svg role="img" aria-label="{label}" ', 1)
        out = head + '<style>' + BASE_CSS + css + '</style>' + mark + letters(words, 1.25) + '</svg>\n'
        OUT[key].parent.mkdir(parents=True, exist_ok=True)
        OUT[key].write_text(out)
        print(key, len(out))
