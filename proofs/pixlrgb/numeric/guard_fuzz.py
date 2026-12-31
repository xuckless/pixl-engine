
"""A float64 replica of pixlrgb::Guard (colour, pull), fuzzed for closure:
every pixel the guard pulls must come out a finite colour with its Y kept.

  python3 -I proofs/pixlrgb/numeric/guard_fuzz.py src/color/pixlrgb.rs [--before]

--before replays the guard as it was before the subnormal fix (a pulled value
f32 cannot hold stayed where it was, still no colour)."""
import re, sys, struct, random, math
FIXED = '--before' not in sys.argv
src = open(sys.argv[1]).read()
blk = src[src.index('VISIBLE_RANGE_XY: [[f64; 2]; 152] = [')+40:]
blk = blk[:blk.index('];')]
R = [(float(a), float(b)) for a, b in re.findall(r'\[(-?[0-9.e-]+), (-?[0-9.e-]+)\]', blk)]
assert len(R) == 152
f32 = lambda x: struct.unpack('f', struct.pack('f', x))[0]
D65 = (0.3127, 0.3290)
P = [(0.7360, 0.2644), (-0.3256, 1.3204), (0.1414, -0.0105)]
R2020 = [(0.708, 0.292), (0.170, 0.797), (0.131, 0.046)]
def invert(m):
    det = m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1]) - m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0]) + m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
    inv = 1.0/det
    return [[(m[1][1]*m[2][2]-m[1][2]*m[2][1])*inv,(m[0][2]*m[2][1]-m[0][1]*m[2][2])*inv,(m[0][1]*m[1][2]-m[0][2]*m[1][1])*inv],
            [(m[1][2]*m[2][0]-m[1][0]*m[2][2])*inv,(m[0][0]*m[2][2]-m[0][2]*m[2][0])*inv,(m[0][2]*m[1][0]-m[0][0]*m[1][2])*inv],
            [(m[1][0]*m[2][1]-m[1][1]*m[2][0])*inv,(m[0][1]*m[2][0]-m[0][0]*m[2][1])*inv,(m[0][0]*m[1][1]-m[0][1]*m[1][0])*inv]]
def col(p): return [p[0]/p[1], 1.0, (1.0-p[0]-p[1])/p[1]]
def rgb_to_xyz(p):
    r,g,b = col(p[0]), col(p[1]), col(p[2]); w = col(D65)
    m = [[r[0],g[0],b[0]],[r[1],g[1],b[1]],[r[2],g[2],b[2]]]
    inv = invert(m)
    s = [ (0.0 + inv[i][0]*w[0]) + inv[i][1]*w[1] + inv[i][2]*w[2] for i in range(3)]
    return [[r[0]*s[0], g[0]*s[1], b[0]*s[2]],[r[1]*s[0], g[1]*s[1], b[1]*s[2]],[r[2]*s[0], g[2]*s[1], b[2]*s[2]]]
def mul(a,b): return [[ (0.0 + a[i][0]*b[0][j]) + a[i][1]*b[1][j] + a[i][2]*b[2][j] for j in range(3)] for i in range(3)]
TO = rgb_to_xyz(P); FROM = invert(TO)
TO2020 = mul(invert(rgb_to_xyz(R2020)), TO)
TOL = 1e-5
n = len(R)
edges = [(R[i], R[(i+1)%n], math.hypot(R[(i+1)%n][0]-R[i][0], R[(i+1)%n][1]-R[i][1])) for i in range(n)]
corners = R[::8]
inner = [(corners[i], corners[(i+1)%len(corners)]) for i in range(len(corners))]
ac = lambda p: (p[0]/p[1], (1.0-p[0]-p[1])/p[1])
RAC = [ac(p) for p in R]; WAC = ac(D65)
def cross(a,b,p): return (b[0]-a[0])*(p[1]-a[1]) - (b[1]-a[1])*(p[0]-a[0])
def xyz(v): return [ ((0.0 + TO[r][0]*v[0]) + TO[r][1]*v[1]) + TO[r][2]*v[2] for r in range(3)]
def in2020(v): return all( ((0.0+TO2020[r][0]*v[0])+TO2020[r][1]*v[1])+TO2020[r][2]*v[2] >= 0.0 for r in range(3))
def in_range(v):
    x,y,z = xyz(v); s = x+y+z
    if y <= 0.0 or s <= 0.0: return False
    p = (x/s, y/s)
    if all(cross(a,b,p) >= 0.0 for a,b in inner): return True
    return all(cross(a,b,p)/l >= -TOL for a,b,l in edges)
def colour(v): return all(c == 0.0 for c in v) or in2020(v) or in_range(v)
def pull(v):
    x,y,z = xyz(v)
    if y <= 0.0: return [0.0,0.0,0.0], None
    w, p = WAC, (x/y, z/y)
    d = (p[0]-w[0], p[1]-w[1]); k = 1.0; hit = False
    for i in range(n):
        a, b = RAC[i], RAC[(i+1)%n]
        e = (b[0]-a[0], b[1]-a[1])
        den = d[0]*e[1] - d[1]*e[0]
        if den == 0.0: continue
        aw = (a[0]-w[0], a[1]-w[1])
        along = (aw[0]*e[1]-aw[1]*e[0])/den
        if along > 0.0:
            k = min(k, along); hit = True
    X = [y*(w[0]+k*d[0]), y, y*(w[1]+k*d[1])]
    out = [f32( (0.0 + FROM[r][0]*X[0]) + FROM[r][1]*X[1] + FROM[r][2]*X[2]) for r in range(3)]
    if FIXED and not colour(out): out = [0.0, 0.0, 0.0]
    return out, hit
def from_xyz(X): return [f32(((0.0+FROM[r][0]*X[0])+FROM[r][1]*X[1])+FROM[r][2]*X[2]) for r in range(3)]
fails = {'not_colour_after_pull': [], 'nonfinite': [], 'no_hit': [], 'y_drift': []}
tested = 0
def check(v):
    global tested
    if not all(math.isfinite(c) for c in v) or colour(v): return
    tested += 1
    out, hit = pull(v)
    y0 = xyz(v)[1]
    if not all(math.isfinite(c) for c in out): fails['nonfinite'].append(v); return
    if y0 > 0 and hit is False: fails['no_hit'].append(v)
    if not colour(out): fails['not_colour_after_pull'].append((v, out))
    y1 = xyz(out)[1]
    if y0 > 0 and abs(y1 - y0) > 1e-6*abs(y0) + 1e-37: fails['y_drift'].append((v, y0, y1))
random.seed(7)
Ys = [1e-30, 1e-4, 0.18, 1.0, 4.0, 1e3, 1e30]
W = D65
for V in R:
    for t in [1.0+1e-12, 1.0+1e-9, 1.0+1e-6, 1.0001, 1.01, 1.5, 3.0, 10.0, 1e6]:
        p = (W[0]+t*(V[0]-W[0]), W[1]+t*(V[1]-W[1]))
        if p[1] <= 0: continue
        for Y in Ys:
            check(from_xyz([Y*p[0]/p[1], Y, Y*(1-p[0]-p[1])/p[1]]))
# directions through edge midpoints too
for i in range(n):
    a, b = R[i], R[(i+1)%n]
    for u in [0.5, 1e-9, 1-1e-9]:
        V = (a[0]+u*(b[0]-a[0]), a[1]+u*(b[1]-a[1]))
        for t in [1.0+1e-7, 1.001, 2.0]:
            p = (W[0]+t*(V[0]-W[0]), W[1]+t*(V[1]-W[1]))
            if p[1] <= 0: continue
            for Y in Ys: check(from_xyz([Y*p[0]/p[1], Y, Y*(1-p[0]-p[1])/p[1]]))
# random pixels across magnitudes, any sign
for _ in range(200000):
    s = 10.0 ** random.uniform(-30, 30)
    check([f32(random.uniform(-1, 1)*s), f32(random.uniform(-1, 1)*s), f32(random.uniform(-1, 1)*s)])
# extremes
for v in [[3e38, -3e38, 3e38], [1e-45, 0.0, 0.0], [0.0, 1e-45, 0.0], [0.0, 0.0, -1e-45], [3e38, 3e38, -3e38], [-3e38, 3e38, 3e38]]:
    check([f32(c) for c in v])
# the f32 subnormal band
for _ in range(100000):
    s = 10.0 ** random.uniform(-45, -30)
    check([f32(random.uniform(-1, 1)*s) for _ in range(3)])
print('guard as', 'fixed' if FIXED else 'before the fix')
print('tested (non-colours pulled):', tested)
for k, v in fails.items():
    print(k, len(v), v[:3])
