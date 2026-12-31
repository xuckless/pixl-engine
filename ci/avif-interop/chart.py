"""A 16-bit Display P3 test chart as a PNG described by a cICP chunk only.

Top row: the six P3 primaries and secondaries at full saturation.
Bottom row: the same six colours at sRGB's full saturation, written in P3.
On a wide-gamut screen read correctly, the top row is visibly more vivid
than the bottom. A viewer that ignores the colour description shows the
top row as sRGB primaries and the bottom row duller still.
"""
import struct, zlib, sys

W, H = 1200, 800
M = [[0.8225, 0.1774, 0.0000],   # linear sRGB -> linear Display P3 (D65)
     [0.0332, 0.9669, 0.0000],
     [0.0171, 0.0724, 0.9108]]

def oetf(v):  # the sRGB curve, which Display P3 shares
    v = max(0.0, min(1.0, v))
    return 12.92 * v if v <= 0.0031308 else 1.055 * v ** (1 / 2.4) - 0.055

def to_p3(rgb):
    return tuple(oetf(sum(M[i][j] * rgb[j] for j in range(3))) for i in range(3))

hues = [(1, 0, 0), (0, 1, 0), (0, 0, 1), (0, 1, 1), (1, 0, 1), (1, 1, 0)]
top = [tuple(float(c) for c in h) for h in hues]
bottom = [to_p3(h) for h in hues]
grey = oetf(0.18)

def px(x, y):
    m = 40
    pw = (W - 2 * m) // 6
    ph = (H - 3 * m) // 2
    i = (x - m) // pw
    if x < m or i >= 6 or (x - m) % pw >= pw - 8:
        return (grey,) * 3
    if m <= y < m + ph:
        return top[i]
    if 2 * m + ph <= y < 2 * m + 2 * ph:
        return bottom[i]
    return (grey,) * 3

raw = bytearray()
for y in range(H):
    raw.append(0)
    for x in range(W):
        for c in px(x, y):
            raw += struct.pack(">H", round(c * 65535))

def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 16, 2, 0, 0, 0))
png += chunk(b"cICP", bytes([12, 13, 0, 1]))   # P3 primaries, sRGB transfer, RGB, full range
png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
png += chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
