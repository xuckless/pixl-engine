"""grade_run::Spline in f32, bit for bit (each operation in f64 then rounded to
f32, which equals the f32 operation for + − × / √ since 53 ≥ 2·24 + 2; the same
operation order), on random monotone curves: does eval ever step down?

fc_monotone proves g ≥ 0 inside the circle α² + β² ≤ 9 in exact arithmetic, and
fc_tight shows the edge is tight, so the f32 rescale t = 3/√r can land a hair
outside. This measures what that and the eval's own rounding cost.

  python3 -I proofs/pixlrgb/numeric/spline_f32.py
"""
import math, random, struct

_p = struct.Struct('f')
def F(x): return _p.unpack(_p.pack(x))[0]
def ulp(x): return math.ulp(F(abs(x))) * 2.0 ** 29 if x else 2.0 ** -149   # f32 spacing at |x|

def build(xs, ys):
    n = len(xs)
    d = [F(F(ys[k + 1] - ys[k]) / F(xs[k + 1] - xs[k])) for k in range(n - 1)]
    ms = [0.0] * n
    ms[0], ms[n - 1] = d[0], d[n - 2]
    for k in range(1, n - 1):
        ms[k] = 0.0 if F(d[k - 1] * d[k]) <= 0 else F(F(d[k - 1] + d[k]) / 2)
    outside = 0
    for k in range(n - 1):
        if d[k] == 0:
            ms[k] = ms[k + 1] = 0.0; continue
        a, b = F(ms[k] / d[k]), F(ms[k + 1] / d[k])
        r = F(F(a * a) + F(b * b))
        if r > 9:
            t = F(3 / F(math.sqrt(r)))
            ms[k], ms[k + 1] = F(F(t * a) * d[k]), F(F(t * b) * d[k])
            a2, b2 = ms[k] / d[k], ms[k + 1] / d[k]
            outside += a2 * a2 + b2 * b2 > 9
    return ms, outside

def ev(xs, ys, ms, x):
    if x <= xs[0]: return ys[0]
    if x >= xs[-1]: return ys[-1]
    k = max(i for i in range(len(xs)) if xs[i] <= x)
    h = F(xs[k + 1] - xs[k])
    t = F(F(x - xs[k]) / h)
    t2 = F(t * t); t3 = F(t2 * t)
    h00 = F(F(F(2 * t3) - F(3 * t2)) + 1)
    h10 = F(F(t3 - F(2 * t2)) + t)
    h01 = F(F(-2 * t3) + F(3 * t2))
    h11 = F(t3 - t2)
    s = F(h00 * ys[k]); s = F(s + F(F(h10 * h) * ms[k])); s = F(s + F(h01 * ys[k + 1]))
    return F(s + F(F(h11 * h) * ms[k + 1]))

rnd = random.Random(0x5eed)
curves, points = 400, 4001
outside = down = 0
worst = 0.0
grid = [F(i / (points - 1)) for i in range(points)]
for c in range(curves):
    n = rnd.randint(3, 8)
    xs = sorted({F(rnd.random()) for _ in range(n - 2)} | {0.0, 1.0})
    steps = [rnd.random() ** 3 if rnd.random() < 0.8 else 0.0 for _ in xs[1:]]
    ys, acc = [0.0], 0.0
    for s in steps: acc += s; ys.append(acc)
    top = max(acc, 1e-3)
    ys = [F(y / top) for y in ys]
    ms, o = build(xs, ys)
    outside += o
    v = [ev(xs, ys, ms, x) for x in grid]
    steps_down = [(v[i] - v[i + 1]) / ulp(v[i]) for i in range(points - 1) if v[i + 1] < v[i]]
    if steps_down:
        down += 1
        worst = max(worst, max(steps_down))
print(f'{curves} curves × {points} points: {outside} rescales land outside the circle, '
      f'{down} curves step down, the worst by {worst:.1f} ulp')
