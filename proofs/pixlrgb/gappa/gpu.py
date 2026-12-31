"""GPU (WGSL, f32) error bounds for the per-pixel kernels, with Gappa.

WGSL guarantees + − × correctly rounded; x / y within 2.5 ulp; log2 within 3 ulp
outside [0.5, 2] and 2^-21 absolute inside; exp2 within 3 + 2|x| ulp; pow is
"inherited from exp2(y * log2(x))". Gappa proves the algebra; each division and
each pow enters as a relative-error hypothesis taken from those limits
(pow_rel below, conservative and first-principles). Metal compiles with fast
math (pitfalls item 83): there these hold only where the opaque word keeps the
expression.

  python3 -I proofs/pixlrgb/gappa/gpu.py          # needs gappa on PATH
"""
import math, os, re, subprocess, struct, sys

U = 2.0 ** -23   # an f32 ulp at 1, relative to the value: at most U
here = os.path.dirname(os.path.abspath(__file__))

def f32(x): return struct.unpack('f', struct.pack('f', x))[0]

def pow_rel(xlo, xhi, y):
    """|pow_gpu(x, y) / x^y − 1| for x in [xlo, xhi] under WGSL's limits."""
    worst = 0.0
    # split at 0.5 and 2, where log2's limit changes form
    cuts = sorted({xlo, xhi} | {c for c in (0.5, 2.0) if xlo < c < xhi})
    for a, b in zip(cuts, cuts[1:]):
        Lmax = max(abs(math.log2(a)), abs(math.log2(b)))
        dl = 2.0 ** -21 if (a >= 0.5 and b <= 2.0) else 3 * U * Lmax
        p = abs(y) * (Lmax + dl)
        exponent_err = abs(y) * dl + p * U / 2          # y·δl + rounding of y·l
        eta = (3 + 2 * p) * U                            # exp2's own limit
        worst = max(worst, 2 ** exponent_err * (1 + eta) - 1)
    return worst

def run(name, text):
    path = os.path.join(here, name)
    open(path, 'w').write(text)
    out = subprocess.run(['gappa', path], capture_output=True, text=True)
    txt = out.stdout + out.stderr
    m = re.findall(r'in \[[^\]]*?, [^\]]*?\{([-0-9.e+]+), [^}]*\}\]', txt)
    if not m:
        sys.exit(name + ' failed:\n' + txt)
    return float(m[-1])

DIV = 2.5 * U
head = "@rnd = float<ieee_32, ne>;\n"
rows = []

# Primary's straight line: exposure, lift/gain, contrast (primary.wgsl, no gamma).
rows.append(('Primary: exposure, lift/gain, contrast', 'v ∈ [−0.25, 2], m ∈ [¼, 4], lift ∈ [−½, ½], gain ∈ [0, 2], contrast ∈ [0, 2]', 'absolute', run('gpu_primary.g', head + r"""
v = rnd(v_); m = rnd(m_); lift = rnd(lift_); gain = rnd(gain_); k = rnd(k_); piv = rnd(piv_);
e1 = rnd(v * m);
d = rnd(gain - lift);
e2 = rnd(lift + rnd(e1 * d));
c1 = rnd(e2 - piv);
o = rnd(piv + rnd(c1 * k));
E1 = v * m; E2 = lift + E1 * (gain - lift); Y = piv + (E2 - piv) * k;
{ v_ in [-0.25, 2] /\ m_ in [0.25, 4] /\ lift_ in [-0.5, 0.5] /\ gain_ in [0, 2] /\ k_ in [0, 2] /\ piv_ in [0, 1]
  -> |o - Y| in ? }
o - Y -> (o - (piv + rnd(c1 * k))) + (rnd(c1 * k) - c1 * k) + (c1 - (e2 - piv)) * k + (e2 - E2) * k;
""")))

# CDL's slope and offset (cdl.wgsl), before its clamp and power.
rows.append(('CDL: slope, offset', 'v ∈ [−0.25, 2], slope ∈ [0, 4], offset ∈ [−1, 1]', 'absolute', run('gpu_cdl.g', head + r"""
v = rnd(v_); s = rnd(s_); o0 = rnd(o0_);
o = rnd(rnd(v * s) + o0);
{ v_ in [-0.25, 2] /\ s_ in [0, 4] /\ o0_ in [-1, 1] -> |o - (v * s + o0)| in ? }
""")))

# sRGB decode (common.wgsl kind 1): (A·v + B)^2.4 above the break.
a, b = 1 / 1.055, 0.055 / 1.055
rel_e = run('gpu_srgb_dec.g', head + rf"""
A = rnd(a_); B = rnd(b_); v = rnd(v_);
e = rnd(rnd(A * v) + B);
E = a_ * v + b_;
{{ a_ in [{a - 1e-16!r}, {a + 1e-16!r}] /\ b_ in [{b - 1e-17!r}, {b + 1e-17!r}] /\ v_ in [0.04045, 1]
  -> |(e - E) / E| in ? }}
""")
pw = pow_rel((0.04045 * a + b) * (1 - 1e-6), 1.0, 2.4)
rows.append(('sRGB decode', 'e ∈ [0.04045, 1]', 'relative', (1 + rel_e) ** 2.4 * (1 + pw) - 1))

# sRGB encode (kind 2): (v^(1/2.4) − B)/A above the break; R = v^(1/2.4) ∈ [0.0905, 1].
pw_enc = pow_rel(0.0031308, 1.0, 1 / 2.4)
rows.append(('sRGB encode', 'v ∈ [0.0031308, 1]', 'absolute', run('gpu_srgb_enc.g', head + rf"""
A = rnd(a_); B = rnd(b_);
Rg = R * (1 + eta);
d = rnd(Rg - B);
o = d / A * (1 + dv);
Y = (R - b_) / a_;
{{ a_ in [{a - 1e-16!r}, {a + 1e-16!r}] /\ b_ in [{b - 1e-17!r}, {b + 1e-17!r}] /\ R in [0.0904, 1]
   /\ eta in [-{pw_enc!r}, {pw_enc!r}] /\ dv in [-{DIV!r}, {DIV!r}] -> |o - Y| in ? }}
o - Y -> (d / A - Y) * (1 + dv) + Y * dv;
d / A - Y -> (d - (Rg - B)) / A + (Rg - R) / A + (b_ - B) / A + (R - b_) * (1 / A - 1 / a_);
Rg - R -> R * eta;
""")))

# Pure gammas (kind 0): pow alone, both ways, on [2^-12, 1].
for g, name in ((2.2, '2.2 (grey, PixlRGB)'), (2.4, '2.4 (Rec.2020)'), (563 / 256, '563/256 (Adobe RGB)')):
    rows.append((f'gamma {name}', 'v ∈ [2⁻¹², 1], decode and encode', 'relative',
                 max(pow_rel(2 ** -12, 1, g), pow_rel(2 ** -12, 1, 1 / g))))

# The master's compression (master.wgsl compression): knee + s·x / (1 + x^p)^(1/p).
p = 1.2
for R in (1.25, 2.0, 64.0):
    k = 1 - 0.2 * (1 - math.exp(-(R - 1) / 0.2))
    s = (R - k) / (((1 - k) / (R - k)) ** -p - 1) ** (1 / p)
    X = (R - k) / s
    kf, sf = f32(k), f32(s)
    # stage 1: x = (r − knee)/scale: one correctly rounded subtraction (½ ulp,
    # relative, as nothing here is subnormal) and one division (2.5 ulp)
    rel_x = (1 + U / 2) * (1 + DIV) - 1
    # stage 2: t = x^p, then 1 + t, then u = (1 + t)^(1/p): relative errors chained
    rel_t = (1 + rel_x) ** p * (1 + pow_rel(1e-3 / s, X, p)) - 1
    rel_1t = rel_t + U / 2
    rel_u = (1 + rel_1t) ** (1 / p) * (1 + pow_rel(1.0, 1 + X ** p, 1 / p)) - 1
    # stage 3: q = rnd(s·x)/u (2.5 ulp) relative to s·x/u, then o = rnd(knee + q)
    rel_q = (1 + U / 2) * (1 + rel_x) * (1 + DIV) / (1 - rel_u) - 1
    Z = s * X / (1 + X ** p) ** (1 / p)
    rows.append((f'master compression, reach {R:g}', f'r ∈ (knee + 10⁻³, {R:g}], knee {k:.4f}', 'absolute', run('gpu_comp.g', head + rf"""
Q = Z * (1 + eq);
o = rnd({kf!r} + Q);
Y = {kf!r} + Z;
{{ Z in [0, {Z!r}] /\ eq in [-{rel_q!r}, {rel_q!r}] -> |o - Y| in ? }}
o - Y -> (o - ({kf!r} + Q)) + Z * eq;
""")))

w = max(len(r[0]) for r in rows)
for name, dom, kind, bound in rows:
    print(f'{name:<{w}}  {kind:<8}  {bound:.3e}   {dom}')
