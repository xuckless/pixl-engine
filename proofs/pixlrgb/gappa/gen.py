"""Writes the Gappa scripts of proofs/pixlrgb/gappa/ and, with --run, runs them.

Each script bounds one matrix row's rounding over inputs in [-1, 1]³ (a move is
homogeneous, so a pixel whose largest channel lies in (2^(k-1), 2^k] has at most
2^k times the bound while it stays in normal range). The row's constants are
intervals 2^-50 wide around their exact values, so a proof covers the f64 the
code builds whichever way it rounds them.

  python3 -I proofs/pixlrgb/gappa/gen.py [--run]

Scripts:
  cpu_<space>_<row>.g    hdr::apply_matrix: f64 products and sums of f32
                         inputs, one rounding to f32 (the CPU's every move)
  gpu_<space>_<row>.g    a WGSL dot product in f32, with and without FMA
  qa_<row>.g             Guard::in_rec2020's f64 channels (the quick accept)
"""
import sys, subprocess, re
from fractions import Fraction as F
D65 = (F('0.3127'), F('0.3290'))
def col(p): return [p[0]/p[1], F(1), (1-p[0]-p[1])/p[1]]
def det(m): return m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
def inv(m):
    d = det(m)
    return [[(m[1][1]*m[2][2]-m[1][2]*m[2][1])/d,(m[0][2]*m[2][1]-m[0][1]*m[2][2])/d,(m[0][1]*m[1][2]-m[0][2]*m[1][1])/d],
            [(m[1][2]*m[2][0]-m[1][0]*m[2][2])/d,(m[0][0]*m[2][2]-m[0][2]*m[2][0])/d,(m[0][2]*m[1][0]-m[0][0]*m[1][2])/d],
            [(m[1][0]*m[2][1]-m[1][1]*m[2][0])/d,(m[0][1]*m[2][0]-m[0][0]*m[2][1])/d,(m[0][0]*m[1][1]-m[0][1]*m[1][0])/d]]
def mm(a, b): return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def mv(m, v): return [sum(m[i][j]*v[j] for j in range(3)) for i in range(3)]
def r2x(P):
    c = [col(p) for p in P]; m = [[c[j][i] for j in range(3)] for i in range(3)]
    s = mv(inv(m), col(D65)); return [[m[i][j]*s[j] for j in range(3)] for i in range(3)]
PIX = [(F('0.7360'), F('0.2644')), (F('-0.3256'), F('1.3204')), (F('0.1414'), F('-0.0105'))]
SPACES = {'srgb': [(F('0.64'), F('0.33')), (F('0.30'), F('0.60')), (F('0.15'), F('0.06'))],
          'p3': [(F('0.680'), F('0.320')), (F('0.265'), F('0.690')), (F('0.150'), F('0.060'))],
          'rec2020': [(F('0.708'), F('0.292')), (F('0.170'), F('0.797')), (F('0.131'), F('0.046'))]}
M = r2x(PIX)
MOVES = {k: mm(inv(r2x(P)), M) for k, P in SPACES.items()}
def dec(f, digits=40):
    # a decimal enclosure of f: lo <= f <= hi, written exactly
    s = 10**digits
    lo = (f.numerator * s) // f.denominator
    return f"{lo}e-{digits}", f"{lo+1}e-{digits}"
W = F(1, 2**50)
def consts(row):
    out, hyp = [], []
    for j, t in enumerate(row):
        lo, _ = dec(t - abs(t)*W - F(1, 10**40))
        _, hi = dec(t + abs(t)*W + F(1, 10**40))
        hyp.append(f"t{j} in [{lo}, {hi}]")
    return hyp
def header(row):
    return ("@rnd32 = float<ieee_32, ne>;\n@rnd64 = float<ieee_64, ne>;\n"
            "x0 = rnd32(x0_); x1 = rnd32(x1_); x2 = rnd32(x2_);\n"
            "y = t0 * x0 + t1 * x1 + t2 * x2;\n")
def hyps(row): return " /\\ ".join(["x0_ in [-1, 1]", "x1_ in [-1, 1]", "x2_ in [-1, 1]"] + consts(row))
def cpu(row):
    # t's are the f64 constants: rnd64 of themselves
    return (header(row) + "c0 = rnd64(t0); c1 = rnd64(t1); c2 = rnd64(t2);\n"
            "p0 rnd64= c0 * x0; p1 rnd64= c1 * x1; p2 rnd64= c2 * x2;\n"
            "s1 rnd64= p0 + p1; s2 rnd64= s1 + p2;\no = rnd32(s2);\n"
            "yc = c0 * x0 + c1 * x1 + c2 * x2;\n"
            "{ " + hyps(row) + " -> |s2 - yc| in ? /\\ |yc - y| in ? /\\ |o - s2| in ? /\\ |o - y| in ? }\n"
            "o - y -> (o - s2) + (s2 - yc) + (yc - y);\n")
def gpu(row, fma):
    body = "f0 = rnd32(t0); f1 = rnd32(t1); f2 = rnd32(t2);\n"
    body += "y1 = t0 * x0 + t1 * x1;\n"
    if fma:
        body += ("q0 rnd32= f0 * x0; q1 = rnd32(f1 * x1 + q0); o = rnd32(f2 * x2 + q1);\n"
                 "{ " + hyps(row) + " -> |o - y| in ? }\n"
                 "o - y -> (o - (f2 * x2 + q1)) + (f2 - t2) * x2 + (q1 - y1);\n"
                 "q1 - y1 -> (q1 - (f1 * x1 + q0)) + (f1 - t1) * x1 + (q0 - t0 * x0);\n"
                 "q0 - t0 * x0 -> (q0 - f0 * x0) + (f0 - t0) * x0;\n")
    else:
        body += ("q0 rnd32= f0 * x0; q1 rnd32= f1 * x1; q2 rnd32= f2 * x2;\ns1 rnd32= q0 + q1; o rnd32= s1 + q2;\n"
                 "{ " + hyps(row) + " -> |o - y| in ? }\n")
    return header(row) + body
def qa(row):
    return (header(row) + "c0 = rnd64(t0); c1 = rnd64(t1); c2 = rnd64(t2);\n"
            "p0 rnd64= c0 * x0; p1 rnd64= c1 * x1; p2 rnd64= c2 * x2;\n"
            "s1 rnd64= p0 + p1; s2 rnd64= s1 + p2;\n"
            "{ " + hyps(row) + " -> |s2 - y| in ? }\n")
import os
here = os.path.dirname(os.path.abspath(__file__))
files = {}
for sp, m in MOVES.items():
    for r in range(3):
        files[f"cpu_{sp}_{r}.g"] = cpu(m[r])
        files[f"gpu_{sp}_{r}.g"] = gpu(m[r], False)
        files[f"gpufma_{sp}_{r}.g"] = gpu(m[r], True)
for r in range(3):
    files[f"qa_{r}.g"] = qa(MOVES['rec2020'][r])
for k, v in files.items():
    open(os.path.join(here, k), 'w').write(v)
print(len(files), 'scripts')
if '--run' in sys.argv:
    worst = {}
    for k in sorted(files):
        p = subprocess.run(['gappa', os.path.join(here, k)], capture_output=True, text=True)
        txt = (p.stdout + p.stderr).strip()
        print('==', k, '\n' + txt)
