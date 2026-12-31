"""device-compare.py <out dir>/.device: Apple's renders against PIXL's.

Reads what device-render.sh wrote and prints three tables (README.md, "What
the devices showed"):
- the SDR files: each channel's mean in Display P3 codes, Apple's less
  PIXL's, over the opaque pixels (Core Image's Lanczos leaves the last rows
  part-transparent, and a shift of a fraction of a pixel moves a detailed
  photograph's samples, never its means), and the mean alpha;
- the HDR files: how far apart in luminance (stops) and in chromaticity
  (u'v') the two readings are, pixel by pixel, in linear Rec.2020 with 1.0 at
  SDR white (203 cd/m² for PQ and HLG);
- the gain-map files: how colourful each rendition is (the mean distance
  from D65 white in u'v', over the frame and over its top quarter, the sky)
  against the master 14 and 15 were written from, and the iPhone's own base.
Plain Python: no numpy.
"""
import math, os, struct, sys

D = sys.argv[1]
sizes = {}
for line in open(os.path.join(D, "sizes")):
    kind, name, w, h = line.split()
    sizes[(kind, name)] = (int(w), int(h))

def floats(name):
    b = open(os.path.join(D, name), "rb").read()
    return struct.unpack("<%df" % (len(b) // 4), b)

def pixels(name, w, h, decode):
    v = floats(name); ch = len(v) // (w * h)
    return [decode(v[i * ch:i * ch + 3]) + ((v[i * ch + 3],) if ch == 4 else (1.0,)) for i in range(w * h)]

def pq(e):
    m1, m2, c1, c2, c3 = 0.1593017578125, 78.84375, 0.8359375, 18.8515625, 18.6875
    p = max(e, 0.0) ** (1 / m2)
    return 10000.0 * (max(p - c1, 0.0) / (c2 - c3 * p)) ** (1 / m1)

def srgb_curve(e):
    e = min(max(e, 0.0), 1.0)
    return e / 12.92 if e <= 0.04045 else ((e + 0.055) / 1.055) ** 2.4

P3_XYZ = ((0.4865709, 0.2656677, 0.1982173), (0.2289746, 0.6917385, 0.0792869), (0.0, 0.0451134, 1.0439444))
R2020_XYZ = ((0.636958, 0.144617, 0.168881), (0.262700, 0.677998, 0.059302), (0.0, 0.028073, 1.060985))

def xyz(m, rgb):
    return tuple(sum(m[r][c] * max(rgb[c], 0.0) for c in range(3)) for r in range(3))

as_is = lambda v: tuple(v)
from_pq = lambda v: tuple(pq(x) / 203.0 for x in v)
WHITE = (0.1978, 0.4683)

def uv(X, Y, Z):
    d = X + 15 * Y + 3 * Z
    return (4 * X / d, 9 * Y / d) if d > 1e-9 else WHITE

def light(p, space):
    if space == "p3":
        return xyz(P3_XYZ, tuple(srgb_curve(x) for x in p[:3]))
    return xyz(R2020_XYZ, p[:3])

print("SDR files: channel means in Display P3 codes (8-bit), Apple less PIXL")
for (kind, name), (w, h) in sizes.items():
    if kind != "sdr" or "gainmap" in name:
        continue
    a = pixels("apple-sdr-%s.f32" % name, w, h, as_is)
    p = pixels("pixl-sdr-%s.f32" % name, w, h, as_is)
    rows = range((h - 8) * w)                         # the part-transparent last rows left out
    opaque = [i for i in rows if a[i][3] >= 0.999]
    d = [255 * sum(min(max(a[i][c], 0), 1) - min(max(p[i][c], 0), 1) for i in opaque) / len(opaque) for c in range(3)]
    alpha = ""
    if any(px[3] < 1.0 for px in p):
        alpha = "  mean alpha %.4f / %.4f" % (sum(a[i][3] for i in rows) / len(rows), sum(p[i][3] for i in rows) / len(rows))
    print("  %-30s R %+.2f  G %+.2f  B %+.2f%s" % (name, d[0], d[1], d[2], alpha))

def apart(a, b, sa, sb):
    stops, chroma = [], []
    for x, y in zip(a, b):
        X = light(x, sa); Y = light(y, sb)
        if X[1] > 1e-3 and Y[1] > 1e-3:
            stops.append(abs(math.log2(X[1] / Y[1])))
        chroma.append(math.dist(uv(*X), uv(*Y)))
    stops.sort(); chroma.sort()
    q = lambda s: (sum(s) / len(s), s[int(0.99 * len(s))])
    return q(stops), q(chroma)

print("\nHDR files: Apple against PIXL, per pixel (mean, p99)")
for (kind, name), (w, h) in sizes.items():
    if kind != "hdr":
        continue
    a = pixels("apple-hdr-%s.f32" % name, w, h, as_is)
    p = pixels("pixl-hdr-%s.pq" % name, w, h, from_pq)
    (s, s99), (c, c99) = apart(a, p, "2020", "2020")
    print("  %-30s %.3f / %.3f stops   u'v' %.4f / %.4f" % (name, s, s99, c, c99))

def colour(px, space):
    top = len(px) // 4
    cs = [math.dist(uv(*light(p, space)), WHITE) for p in px]
    return sum(cs) / len(cs), sum(cs[:top]) / top

w, h = sizes[("master", "00-original-mountain.heic")]
master = pixels("pixl-master.pq", w, h, from_pq)
renditions = [
    ("the master (the HEIC applied at 3 stops)", master, "2020"),
    ("the iPhone's own base, Apple", pixels("apple-sdr-heic.f32", w, h, as_is), "p3"),
    ("PIXL's base (14 and 15), Apple", pixels("apple-sdr-14-gainmap-1ch.f32", w, h, as_is), "p3"),
    ("PIXL's base (14 and 15), PIXL", pixels("pixl-sdr-14-gainmap-1ch.f32", w, h, as_is), "p3"),
    ("14, one channel, Apple", pixels("apple-hdr-14-gainmap-1ch.f32", w, h, as_is), "2020"),
    ("14, one channel, PIXL", pixels("pixl-hdr-14-gainmap-1ch.pq", w, h, from_pq), "2020"),
    ("15, three channels, Apple", pixels("apple-hdr-15-gainmap-3ch.f32", w, h, as_is), "2020"),
    ("15, three channels, PIXL", pixels("pixl-hdr-15-gainmap-3ch.pq", w, h, from_pq), "2020"),
]
print("\nGain maps: colourfulness (mean u'v' from white: frame, sky) and u'v' from the master")
for label, px, space in renditions:
    f, s = colour(px, space)
    (_, _), (c, _) = apart(px, master, space, "2020")
    print("  %-42s %.4f  %.4f   %.4f" % (label, f, s, c))

large = os.path.join(D, "large")
if os.path.exists(large):
    print("\n21 and 22 against a 4:4:4 single image of the same frame (ycc.rs)")
    for line in open(large):
        print("  " + line.rstrip())
