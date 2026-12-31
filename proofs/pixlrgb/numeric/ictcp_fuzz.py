"""The master's ICtCp hold (master::Ictcp::hold), replicated in f64, fuzzed.

Checks what Ictcp.lean takes as a hypothesis: along every path to white the
inside of T is one interval from the neutral (so the soft move, which only
shortens k, stays inside), and that the held colour is within T and the
Illinois search converges well under its 96 evaluations.

  python3 -I proofs/pixlrgb/numeric/ictcp_fuzz.py N src/color/pixlrgb.rs real|any

real: chromaticities inside the guard's range; any: anywhere in PixlRGB's
triangle. A NaN beyond PQ's range reads as outside, as in the code; the
sign-change count below reports it as a second crossing, so read the profile.
"""

import math, random, sys
random.seed(1)
def inv(m):
    a,b,c = m[0]; d,e,f = m[1]; g,h,i = m[2]
    A = e*i-f*h; B = -(d*i-f*g); C = d*h-e*g
    det = a*A + b*B + c*C
    return [[A/det, -(b*i-c*h)/det, (b*f-c*e)/det],[B/det, (a*i-c*g)/det, -(a*f-c*d)/det],[C/det, -(a*h-b*g)/det, (a*e-b*d)/det]]
def mul(a, b): return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def ap(m, v): return [m[r][0]*v[0]+m[r][1]*v[1]+m[r][2]*v[2] for r in range(3)]
def rgb_to_xyz(P, w=(0.3127, 0.3290)):
    cols = [[x/y, 1.0, (1-x-y)/y] for x, y in P]
    m = [[cols[j][i] for j in range(3)] for i in range(3)]
    W = [w[0]/w[1], 1.0, (1-w[0]-w[1])/w[1]]
    s = ap(inv(m), W)
    return [[m[i][j]*s[j] for j in range(3)] for i in range(3)]
PIX = [[0.7360, 0.2644], [-0.3256, 1.3204], [0.1414, -0.0105]]
R2020 = [[0.708, 0.292], [0.170, 0.797], [0.131, 0.046]]
SRGB = [[0.64, 0.33], [0.30, 0.60], [0.15, 0.06]]
P3 = [[0.680, 0.320], [0.265, 0.690], [0.150, 0.060]]
def prim(a, b): return mul(inv(rgb_to_xyz(b)), rgb_to_xyz(a))
M1,M2,C1,C2,C3 = 2610/16384, 2523/4096*128, 3424/4096, 2413/4096*32, 2392/4096*32
def pq_signal(n):
    y = (max(n, 0.0)/10000.0)**M1; return ((C1 + C2*y)/(1 + C3*y))**M2
def pq_nits(e):
    p = max(e, 0.0)**(1/M2); return 10000.0*((max(p - C1, 0.0))/(C2 - C3*p))**(1/M1)
LMS = [[x/4096 for x in r] for r in [[1688,2146,262],[683,2951,462],[99,309,3688]]]
IPT = [[x/4096 for x in r] for r in [[2048,2048,0],[6610,-13613,7003],[17933,-17390,-543]]]
LMSi, IPTi = inv(LMS), inv(IPT)
WHITE = 203.0; TOL = 1/131072
XYZ = rgb_to_xyz(PIX); LUMA = XYZ[1]
TO2020 = prim(PIX, R2020); FROM2020 = inv(TO2020)
class Ic:
    def __init__(s, out, t): s.to_out = prim(PIX, out) if out != PIX else None; s.t = t
    def fwd(s, v):
        rgb = ap(TO2020, v); lms = ap(LMS, [c*WHITE for c in rgb]); return ap(IPT, [pq_signal(c) for c in lms])
    def back(s, i):
        lms = [pq_nits(c) for c in ap(IPTi, i)]; rgb = [c/WHITE for c in ap(LMSi, lms)]; return ap(FROM2020, rgb)
    def y(s, c): return sum(LUMA[k]*c[k] for k in range(3))
    def path(s, v):
        y1 = s.y(v); i, ct, cp = s.fwd(v)
        def at(k):
            c = s.back([i, k*ct, k*cp]); yc = s.y(c)
            return [x*y1/yc for x in c] if yc > 0 else [math.inf]*3
        return at
    def top(s, v):
        o = ap(s.to_out, v) if s.to_out else v; return max(o)
    def below(s, v):
        o = ap(s.to_out, v) if s.to_out else v; return -min(o) - TOL*s.t
STATS = {'evals': []}
def boundary(reach, f0, f1, f):
    lo, flo, hi, fhi = 0.0, f0, reach, f1
    width = reach/(1 << 24); side = 0; n = 0
    for _ in range(96):
        if hi - lo <= width: break
        k = (lo*fhi - hi*flo)/(fhi - flo)
        if not (k > lo and k < hi): k = 0.5*(lo + hi)
        v = f(k); n += 1
        if v <= 0.0:
            lo, flo = k, v
            if side < 0: fhi *= 0.5
            side = -1
        else:
            hi, fhi = k, v
            if side > 0: flo *= 0.5
            side = 1
    STATS['evals'].append(n)
    return lo, hi - lo <= width
import re
src = open(sys.argv[2]).read()
blk = src[src.index('VISIBLE_RANGE_XY: [[f64; 2]; 152] = [')+40:]
blk = blk[:blk.index('];')]
RNG = [(float(a), float(b)) for a, b in re.findall(r'\[(-?[0-9.e-]+), (-?[0-9.e-]+)\]', blk)]
def inside(p):
    n = len(RNG)
    return all((RNG[(i+1)%n][0]-RNG[i][0])*(p[1]-RNG[i][1]) - (RNG[(i+1)%n][1]-RNG[i][1])*(p[0]-RNG[i][0]) >= 0 for i in range(n))
XYZi = inv(XYZ)
def rand_real(y):
    while True:
        p = (random.random()*0.75, random.random()*0.85)
        if p[1] > 0 and inside(p):
            X = [p[0]/p[1]*y, y, (1-p[0]-p[1])/p[1]*y]
            return ap(XYZi, X)
def rand_colour(y):
    if REAL: return rand_real(y)
    # a chromaticity in PixlRGB's triangle (every colour is in it), at luminance y
    while True:
        w = [random.random() for _ in range(3)]
        if random.random() < 0.3: w[random.randrange(3)] *= 0.01
        s = sum(w); v = [c/s for c in w]
        yv = sum(LUMA[k]*v[k] for k in range(3))
        if yv > 0: return [c*y/yv for c in v]
fails = {'multi_cross': 0, 'held_outside': 0, 'not_converged': 0, 'pre_y_gt_t': 0}
examples = {k: [] for k in fails}
N = int(sys.argv[1])
REAL = sys.argv[3] == 'real'
tested = 0
for out in (SRGB, P3, R2020):
    for t in (1.0, 1000/203, 4000/203):
        ic = Ic(out, t)
        for _ in range(N):
            y1 = t*random.random()**0.5*0.999
            v = rand_colour(y1)
            for kappa in (0.8, 0.9, 1.0):
                at = ic.path(v); reach = 1/kappa
                top = ic.top(at(reach))
                if top <= t: continue
                tested += 1
                f = lambda k: ic.top(at(k)) - t
                cb, conv = boundary(reach, y1 - t, top - t, f)
                if not conv: fails['not_converged'] += 1
                r = 1/cb if cb > 0 else math.inf
                r1 = kappa + (1-kappa)*(1-math.exp(-(r-kappa)/(1-kappa))) if kappa < 1 else 1.0
                held = at(r1*cb)
                if ic.top(held) > t*(1+1e-9):
                    fails['held_outside'] += 1
                    if len(examples['held_outside']) < 3: examples['held_outside'].append((v, t, kappa, ic.top(held)/t - 1))
                # sign changes along [0, reach]
                ks = [reach*j/400 for j in range(401)]
                sg = [f(k) > 0 for k in ks]
                ch = sum(1 for a, b in zip(sg, sg[1:]) if a != b)
                if ch > 1:
                    fails['multi_cross'] += 1
                    if fails['multi_cross'] <= 2:
                        print('profile', [round(f(k), 6) for k in ks[::20]], 'nan' if any(f(k) != f(k) for k in ks) else '')
                    if len(examples['multi_cross']) < 3: examples['multi_cross'].append((v, t, kappa, ch))
ev = STATS['evals']
print('tested', tested, fails)
print('evals: mean %.2f max %d' % (sum(ev)/len(ev), max(ev)))
for k, e in examples.items():
    for x in e: print(k, x)
