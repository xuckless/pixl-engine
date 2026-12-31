#!/usr/bin/env python3
"""Draw tests/images/sfsfs.png and tests/images/test222.png: two made-up
screens, so that no photograph or screen capture of anyone's is committed.

    python3 -I tests/fixtures/make_synthetic_fixtures.py <p3.icc> tests/images

`sfsfs.png` is a diagram (3084 x 1344 RGBA, opaque, untagged) on a gently
shaded page: sRGB white is reached only inside three soft glows, so that a
resize's ringing stays below white, and a dark band crosses its foot;
`test222.png` a dialog (2698 x 1176 RGBA, opaque; every colour inside sRGB, so
that a conversion to sRGB clips nothing) carrying <p3.icc> (a Display
P3 profile PIXL wrote), a cICP of P3 / sRGB, EXIF, XMP and pHYs. Every word in
them is invented. The text is Pillow's bundled default font, so the pixels
are the same for the same Pillow version (12.3.0 wrote the committed files).
"""

import hashlib
import math
import struct
import sys
import zlib

from PIL import Image, ImageChops, ImageDraw, ImageFont, ImageOps

SS = 2  # drawn at twice the size and reduced, for soft edges


def canvas(size, colour):
    image = Image.new("RGB", (size[0] * SS, size[1] * SS), colour)
    return image, ImageDraw.Draw(image)


def box(draw, xywh, fill, outline=None, width=0, radius=0):
    x, y, w, h = (v * SS for v in xywh)
    draw.rounded_rectangle(
        (x, y, x + w, y + h), radius * SS, fill, outline, width * SS
    )


def text(draw, xy, words, size, colour, anchor="mm"):
    draw.text(
        (xy[0] * SS, xy[1] * SS),
        words,
        colour,
        ImageFont.load_default(size * SS),
        anchor,
    )


def arrow(draw, points, colour=(30, 34, 40)):
    draw.line([(x * SS, y * SS) for x, y in points], colour, 4 * SS)
    (ax, ay), (bx, by) = points[-2], points[-1]
    dx, dy = (bx > ax) - (bx < ax), (by > ay) - (by < ay)
    head = [
        (bx, by),
        (bx - 18 * dx + 9 * dy, by - 18 * dy + 9 * dx),
        (bx - 18 * dx - 9 * dy, by - 18 * dy - 9 * dx),
    ]
    draw.polygon([(x * SS, y * SS) for x, y in head], colour)


def diagram():
    size = (3084, 1344)
    image, draw = canvas(size, (253, 253, 254))
    text(draw, (1542, 100), "EXAMPLE SERVICE ARCHITECTURE", 72, (24, 28, 36))
    panels = [
        (470, "CLIENT APPLICATION", (168, 196, 240), (232, 240, 253), (64, 112, 208)),
        (1780, "SERVER SERVICES", (176, 218, 180), (232, 245, 233), (60, 140, 76)),
    ]
    for x, title, head, body, edge in panels:
        box(draw, (x, 220, 940, 1040), (248, 249, 251), edge, 4, 18)
        box(draw, (x, 220, 940, 130), head, edge, 4, 18)
        text(draw, (x + 470, 285), title, 46, (20, 24, 32))
        for i, (bx, by) in enumerate(((60, 180), (60, 460), (520, 320), (520, 660))):
            box(draw, (x + bx, 220 + by, 360, 170), body, edge, 3, 16)
            text(draw, (x + bx + 180, 220 + by + 65), f"Module {title[0]}{i + 1}", 34, (20, 24, 32))
            text(draw, (x + bx + 180, 220 + by + 115), "(placeholder)", 28, (72, 80, 92))
    sources = [(250, (219, 68, 55)), (650, (244, 180, 0)), (1050, (15, 157, 88))]
    for i, (y, colour) in enumerate(sources):
        for x, towards in ((70, 1), (2744, -1)):
            box(draw, (x, y, 270, 230), (255, 255, 255), (196, 200, 208), 3, 14)
            box(draw, (x + 90, y + 30, 90, 90), colour, radius=45)
            text(draw, (x + 135, y + 175), f"External {i + 1}", 32, (20, 24, 32))
            start = x + 270 if towards > 0 else x
            arrow(draw, [(start, y + 115), (start + 130 * towards, y + 115)])
    arrow(draw, [(1780, 485), (1410, 485)])
    text(draw, (1595, 450), "Responses", 30, (20, 24, 32))
    arrow(draw, [(1410, 830), (1780, 830)])
    text(draw, (1595, 795), "Requests", 30, (20, 24, 32))
    box(draw, (0, 1284, 3084, 60), (58, 64, 76))
    # Everything drawn stays under 0.9 of white, less a slow wave of 0..12.
    page = image.resize(size, Image.BOX).point([v * 9 // 10 for v in range(256)] * 3)
    across = [math.cos(x / 41) for x in range(size[0])]
    wave = Image.new("L", size)
    wave.putdata(
        [
            round(6 + 6 * a * down)
            for down in (math.cos(y / 29) for y in range(size[1]))
            for a in across
        ]
    )
    page = ImageChops.subtract(page, Image.merge("RGB", (wave,) * 3))
    glow = ImageOps.invert(Image.radial_gradient("L")).point(
        [min(255, max(0, (v - 90) * 3)) for v in range(256)]
    )
    for x, y, w, h in ((1420, 900, 350, 350), (30, 10, 400, 200), (2650, 10, 400, 200)):
        page.paste((255, 255, 255), (x, y), glow.resize((w, h), Image.BICUBIC))
    return page


def dialog():
    size = (2698, 1176)
    image, draw = canvas(size, (236, 236, 236))
    text(draw, (195, 95), "All done", 66, (70, 115, 170), "lm")
    box(draw, (195, 165, 2280, 620), (255, 255, 255), (208, 208, 208), 2, 12)
    lines = [
        "This is a made-up screen for the PIXL engine's tests.",
        "Your reference code is: TEST-0000-0000",
        "Nothing was submitted, stored or sent anywhere.",
        "The words here are placeholders and name nobody.",
        "For more about the engine, read its README.",
    ]
    for i, line in enumerate(lines):
        text(draw, (240, 245 + 110 * i), line, 40, (32, 32, 32), "lm")
    box(draw, (0, 840, 2698, 8), (44, 56, 72))
    box(draw, (0, 848, 2698, 160), (248, 248, 248))
    for i, colour in enumerate(((180, 60, 70), (210, 160, 70), (80, 125, 110), (60, 100, 155))):
        box(draw, (2100 + 96 * i, 892, 72, 72), colour, radius=10)
    return image.resize(size, Image.BOX)


def chunk(kind, body):
    return (
        struct.pack(">I", len(body))
        + kind
        + body
        + struct.pack(">I", zlib.crc32(kind + body))
    )


def png(image, extra):
    rgba = image.convert("RGBA")
    w, h = rgba.size
    raw = rgba.tobytes()
    rows = b"".join(b"\0" + raw[y * w * 4 : (y + 1) * w * 4] for y in range(h))
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 6, 0, 0, 0))
        + b"".join(chunk(k, v) for k, v in extra)
        + chunk(b"IDAT", zlib.compress(rows, 9))
        + chunk(b"IEND", b"")
    )


def exif(w, h):
    """A TIFF body: IFD0 pointing at an Exif IFD of UserComment and the size."""
    comment = b"ASCII\0\0\0Screenshot"
    ifd0 = struct.pack(">HHHII I", 1, 0x8769, 4, 1, 26, 0)
    data_at = 26 + 2 + 3 * 12 + 4
    sub = struct.pack(">H", 3)
    sub += struct.pack(">HHII", 0x9286, 7, len(comment), data_at)
    sub += struct.pack(">HHII", 0xA002, 4, 1, w)
    sub += struct.pack(">HHII", 0xA003, 4, 1, h)
    sub += struct.pack(">I", 0)
    return b"MM\0*" + struct.pack(">I", 8) + ifd0 + sub + comment


def xmp(w, h):
    packet = f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:exif="http://ns.adobe.com/exif/1.0/">
   <exif:PixelXDimension>{w}</exif:PixelXDimension>
   <exif:PixelYDimension>{h}</exif:PixelYDimension>
   <exif:UserComment>Screenshot</exif:UserComment>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
"""
    return b"XML:com.adobe.xmp\0\0\0\0\0" + packet.encode()


def main(icc_path, out):
    with open(icc_path, "rb") as f:
        icc = f.read()
    w, h = 2698, 1176
    files = {
        "sfsfs.png": png(diagram(), []),
        "test222.png": png(
            dialog(),
            [
                (b"iCCP", b"ICC Profile\0\0" + zlib.compress(icc, 9)),
                (b"cICP", bytes((12, 13, 0, 1))),
                (b"eXIf", exif(w, h)),
                (b"pHYs", struct.pack(">IIB", 5669, 5669, 1)),
                (b"iTXt", xmp(w, h)),
            ],
        ),
    }
    for name, data in files.items():
        with open(f"{out}/{name}", "wb") as f:
            f.write(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {name}  {len(data)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
