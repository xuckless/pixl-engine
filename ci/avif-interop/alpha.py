"""An 8-bit sRGB RGBA test picture: six colour bars, alpha rising from 0 at
the left edge to 255 at the right, and a fully transparent disc in the middle."""
import struct, zlib, sys, math
W, H = 1200, 800
bars = [(230, 40, 40), (240, 200, 30), (40, 180, 60), (30, 170, 220), (60, 70, 220), (200, 60, 200)]
raw = bytearray()
for y in range(H):
    raw.append(0)
    for x in range(W):
        r, g, b = bars[y * 6 // H]
        a = round(255 * x / (W - 1))
        if math.hypot(x - W / 2, y - H / 2) < 180:
            a = 0
        raw += bytes((r, g, b, a))
def chunk(t, d):
    return struct.pack(">I", len(d)) + t + d + struct.pack(">I", zlib.crc32(t + d) & 0xffffffff)
png = b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", W, H, 8, 6, 0, 0, 0))
png += chunk(b"sRGB", b"\x00") + chunk(b"IDAT", zlib.compress(bytes(raw), 6)) + chunk(b"IEND", b"")
open(sys.argv[1], "wb").write(png)
