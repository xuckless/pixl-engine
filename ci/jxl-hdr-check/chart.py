"""An HDR test chart: a 16-bit PNG in Rec.2100 PQ, described by a cICP chunk.

Top row: six grey patches at 1/2, 1, 2, 4, 8 and 16 times SDR white
(203 cd/m², BT.2408's reference white), on a dark surround.
Bottom row: a ramp of grey from 1/4 to 16 times white, even in stops.

On a screen showing it in HDR, the patches right of "1x" are each brighter
than the one before, up to the screen's headroom, and the ramp keeps
brightening past its third. Shown as SDR, every patch from "1x" on is the
same white (or a tone map squeezes them together), and the ramp stops
brightening a third of the way along.
"""
import struct, zlib, sys

W, H = 1600, 700
WHITE = 203.0  # cd/m²

def pq(nits):  # SMPTE ST 2084, the inverse EOTF
    m1, m2 = 2610 / 16384, 2523 / 4096 * 128
    c1, c2, c3 = 3424 / 4096, 2413 / 4096 * 32, 2392 / 4096 * 32
    y = max(0.0, nits) / 10000.0
    p = y ** m1
    return ((c1 + c2 * p) / (1 + c3 * p)) ** m2

SURROUND = pq(0.05 * WHITE)
STEPS = [0.5, 1, 2, 4, 8, 16]
LO, HI = -2.0, 4.0  # the ramp's ends, in stops of white

def level(x, y):
    m = 40
    pw = (W - 2 * m) // len(STEPS)
    if m <= y < 380:
        i = (x - m) // pw
        if x >= m and i < len(STEPS) and (x - m) % pw < pw - 24:
            return pq(STEPS[i] * WHITE)
    if 440 <= y < 660 and m <= x < W - m:
        t = (x - m) / (W - 2 * m - 1)
        return pq(2 ** (LO + t * (HI - LO)) * WHITE)
    return SURROUND

raw = bytearray()
for y in range(H):
    raw.append(0)
    for x in range(W):
        v = struct.pack(">H", round(level(x, y) * 65535))
        raw += v * 3

def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)

png = b"\x89PNG\r\n\x1a\n"
png += chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 16, 2, 0, 0, 0))
png += chunk(b"cICP", bytes([9, 16, 0, 1]))   # BT.2020 primaries, PQ, RGB, full range
png += chunk(b"IDAT", zlib.compress(bytes(raw), 6))
png += chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
