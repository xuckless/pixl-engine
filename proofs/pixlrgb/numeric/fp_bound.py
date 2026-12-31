"""Worst-case rounding of the move out of linear PixlRGB, as ΔE2000.

For each output space: the a-priori error bound of one move (CPU: f64 sums, one
rounding to f32; GPU: an f32 dot product, |e_i| <= gamma_3 * sum_j |T_ij v_j|;
f16: PixlRGB stored as f16, then moved exactly), applied with every sign
pattern to 4000 random in-gamut colours (Y >= 1e-4), the largest ΔE2000 kept.
The bound is rigorous; the maximum over colours is sampled.

  python3 -I proofs/pixlrgb/numeric/fp_bound.py"""

import math, random, itertools
D65=(0.3127,0.3290)
def col(p): return [p[0]/p[1],1.0,(1-p[0]-p[1])/p[1]]
def inv(m):
    d=m[0][0]*(m[1][1]*m[2][2]-m[1][2]*m[2][1])-m[0][1]*(m[1][0]*m[2][2]-m[1][2]*m[2][0])+m[0][2]*(m[1][0]*m[2][1]-m[1][1]*m[2][0])
    return [[(m[1][1]*m[2][2]-m[1][2]*m[2][1])/d,(m[0][2]*m[2][1]-m[0][1]*m[2][2])/d,(m[0][1]*m[1][2]-m[0][2]*m[1][1])/d],
            [(m[1][2]*m[2][0]-m[1][0]*m[2][2])/d,(m[0][0]*m[2][2]-m[0][2]*m[2][0])/d,(m[0][2]*m[1][0]-m[0][0]*m[1][2])/d],
            [(m[1][0]*m[2][1]-m[1][1]*m[2][0])/d,(m[0][1]*m[2][0]-m[0][0]*m[2][1])/d,(m[0][0]*m[1][1]-m[0][1]*m[1][0])/d]]
def mm(a,b): return [[sum(a[i][k]*b[k][j] for k in range(3)) for j in range(3)] for i in range(3)]
def mv(m,v): return [sum(m[i][j]*v[j] for j in range(3)) for i in range(3)]
def r2x(P):
    c=[col(p) for p in P]; m=[[c[j][i] for j in range(3)] for i in range(3)]
    s=mv(inv(m),col(D65)); return [[m[i][j]*s[j] for j in range(3)] for i in range(3)]
PIX=[(0.7360,0.2644),(-0.3256,1.3204),(0.1414,-0.0105)]
SP={'sRGB':[(0.64,0.33),(0.30,0.60),(0.15,0.06)],'Display P3':[(0.680,0.320),(0.265,0.690),(0.150,0.060)],'Rec.2020':[(0.708,0.292),(0.170,0.797),(0.131,0.046)]}
Mp=r2x(PIX)
W=col(D65)
def lab(X):
    f=lambda t: t**(1/3) if t>216/24389 else (24389/27*t+16)/116
    fx,fy,fz=(f(X[i]/W[i]) for i in range(3))
    return (116*fy-16, 500*(fx-fy), 200*(fy-fz))
def de2000(l1,l2):
    L1,a1,b1=l1; L2,a2,b2=l2
    C1=math.hypot(a1,b1); C2=math.hypot(a2,b2); Cb=(C1+C2)/2
    G=0.5*(1-math.sqrt(Cb**7/(Cb**7+25**7)))
    a1p,a2p=(1+G)*a1,(1+G)*a2
    C1p,C2p=math.hypot(a1p,b1),math.hypot(a2p,b2)
    h1=math.degrees(math.atan2(b1,a1p))%360; h2=math.degrees(math.atan2(b2,a2p))%360
    dL=L2-L1; dC=C2p-C1p
    dh=0 if C1p*C2p==0 else (h2-h1 if abs(h2-h1)<=180 else h2-h1-360 if h2-h1>180 else h2-h1+360)
    dH=2*math.sqrt(C1p*C2p)*math.sin(math.radians(dh/2))
    Lb=(L1+L2)/2; Cbp=(C1p+C2p)/2
    hb=(h1+h2) if C1p*C2p==0 else ((h1+h2)/2 if abs(h1-h2)<=180 else ((h1+h2+360)/2 if h1+h2<360 else (h1+h2-360)/2))
    T=1-0.17*math.cos(math.radians(hb-30))+0.24*math.cos(math.radians(2*hb))+0.32*math.cos(math.radians(3*hb+6))-0.20*math.cos(math.radians(4*hb-63))
    dth=30*math.exp(-((hb-275)/25)**2); RC=2*math.sqrt(Cbp**7/(Cbp**7+25**7))
    SL=1+0.015*(Lb-50)**2/math.sqrt(20+(Lb-50)**2); SC=1+0.045*Cbp; SH=1+0.015*Cbp*T
    RT=-math.sin(math.radians(2*dth))*RC
    return math.sqrt((dL/SL)**2+(dC/SC)**2+(dH/SH)**2+RT*(dC/SC)*(dH/SH))
random.seed(1)
print('u(f32)=2^-24, u(f16)=2^-11; gamma_n = n u/(1-n u)')
for name,P in SP.items():
    Mo=r2x(P); T=mm(inv(Mo),Mp)   # PixlRGB -> out
    rows=[sum(abs(x) for x in r) for r in T]
    Ti=inv(T)
    res={}
    for label,u,mode in [('CPU (f64 sum, one f32 round)',2**-24,'cpu'),('GPU f32 matrix',2**-24,'gpu'),('f16-stored PixlRGB then f32 move',2**-11,'f16')]:
        worst=0
        for _ in range(4000):
            o=[random.random() for _ in range(3)]          # an in-gamut output colour, linear
            v=mv(Ti,o)                                     # its PixlRGB
            for sg in itertools.product((-1,1),repeat=3):
                if mode=='cpu':
                    e=[sg[i]*u*abs(o[i]) for i in range(3)]
                elif mode=='gpu':
                    g=3*u/(1-3*u)
                    e=[sg[i]*g*sum(abs(T[i][j]*v[j]) for j in range(3)) for i in range(3)]
                else:
                    dv=[sg[j]*u*abs(v[j]) for j in range(3)]
                    e=mv(T,dv)
                X0=mv(Mo,o); X1=mv(Mo,[o[i]+e[i] for i in range(3)])
                if X0[1]<1e-4: continue
                worst=max(worst,de2000(lab(X0),lab(X1)))
        res[label]=worst
    print(name,'row sums |M| (PixlRGB->out):',[round(r,3) for r in rows])
    for k,v in res.items(): print('   ',k,'worst dE2000 (Y>=1e-4, sampled under the bound):',f'{v:.2e}')
