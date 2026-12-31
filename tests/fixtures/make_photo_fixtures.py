#!/usr/bin/env python3
"""Make tests/images/jpeg_test.jpeg and png_test.png from a develop of the CC0
RAW tests/raws/fujifilm_gfx100s.RAF (tests/raws/fetch.sh).

    pixl convert tests/raws/fujifilm_gfx100s.RAF /tmp/dev.jpg --input raw \\
        --raw develop --color p3 --depth 8 --temperature 8000 --exposure 0.05 \\
        --contrast 1.2 --saturation 1.6 --crop 0.05,0.12,0.9,0.80008 \\
        --scale 0.572344 \\
        --encode jpeg --quality 94 --subsampling 420 --threads 8
    python3 -I tests/fixtures/make_photo_fixtures.py /tmp/dev.jpg tests/images

`jpeg_test.jpeg` is that develop (6000 x 4000, 4:2:0, the Display P3 profile
PIXL wrote) with EXIF, XMP and IPTC written here. `png_test.png` is its 2 x 2
mean at 3000 x 2000, 16-bit: the high byte is the mean, the low byte a slow
position ramp, so that no sample's two bytes agree by construction and the
file stays small. Both carry the camera and its exposure, a made-up time
(2001-01-01) and no serial number, name or position.

Written with Pillow 12.3.0.
"""

import hashlib
import io
import struct
import sys
import zlib

from PIL import Image

MAKE, MODEL = "FUJIFILM", "GFX100S"
LENS = "GF45mmF2.8 R WR"
TIME = "2001:01:01 00:00:00"
PIXL_P3_CICP = bytes((12, 13, 0, 1))


def tiff(w, h):
    """A big-endian TIFF body: IFD0 and its Exif IFD."""

    def ifd(entries, at):
        out = struct.pack(">H", len(entries))
        data = b""
        data_at = at + 2 + 12 * len(entries) + 4
        for tag, kind, count, value in entries:
            if len(value) <= 4:
                field = value.ljust(4, b"\0")
            else:
                field = struct.pack(">I", data_at + len(data))
                data += value + b"\0" * (len(value) & 1)
            out += struct.pack(">HHI", tag, kind, count) + field
        return out + struct.pack(">I", 0) + data

    def text(tag, s):
        return (tag, 2, len(s) + 1, s.encode() + b"\0")

    def short(tag, v):
        return (tag, 3, 1, struct.pack(">H", v))

    def long(tag, v):
        return (tag, 4, 1, struct.pack(">I", v))

    def ratio(tag, n, d):
        return (tag, 5, 1, struct.pack(">II", n, d))

    def ifd0(exif_at):
        return ifd(
            [
                text(0x010F, MAKE),
                text(0x0110, MODEL),
                short(0x0112, 1),
                text(0x0132, TIME),
                long(0x8769, exif_at),
            ],
            8,
        )

    exif_at = 8 + len(ifd0(0))
    exif = ifd(
        [
            ratio(0x829A, 1, 170),
            ratio(0x829D, 4, 1),
            short(0x8827, 100),
            (0x9000, 7, 4, b"0230"),
            text(0x9003, TIME),
            ratio(0x920A, 45, 1),
            long(0xA002, w),
            long(0xA003, h),
            text(0xA434, LENS),
        ],
        exif_at,
    )
    return b"MM\0*" + struct.pack(">I", 8) + ifd0(exif_at) + exif


XMP = f"""<x:xmpmeta xmlns:x="adobe:ns:meta/">
 <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
  <rdf:Description rdf:about="" xmlns:dc="http://purl.org/dc/elements/1.1/"
    xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:CreateDate="2001-01-01T00:00:00">
   <dc:description>Bare trees behind a meadow. A PIXL test picture, CC0.</dc:description>
  </rdf:Description>
 </rdf:RDF>
</x:xmpmeta>
""".encode()


def iptc():
    """A Photoshop 8BIM resource 0x0404 holding two IPTC records."""
    records = b""
    for dataset, value in ((5, b"PIXL test picture"), (116, b"CC0 1.0")):
        records += b"\x1c\x02" + bytes((dataset,)) + struct.pack(">H", len(value)) + value
    pad = b"\0" * (len(records) & 1)
    return b"8BIM\x04\x04\0\0" + struct.pack(">I", len(records)) + records + pad


def segment(marker, body):
    return b"\xff" + bytes((marker,)) + struct.pack(">H", len(body) + 2) + body


def jpeg(developed, w, h):
    """`developed` with its own APP1 and APP13 segments replaced by ours."""
    kept, at = [], 2
    while developed[at] == 0xFF and developed[at + 1] != 0xDA:
        marker = developed[at + 1]
        end = at + 2 + struct.unpack(">H", developed[at + 2 : at + 4])[0]
        if marker not in (0xE1, 0xED):
            kept.append(developed[at:end])
        at = end
    ours = (
        segment(0xE1, b"Exif\0\0" + tiff(w, h))
        + segment(0xE1, b"http://ns.adobe.com/xap/1.0/\0" + XMP)
        + segment(0xED, b"Photoshop 3.0\0" + iptc())
    )
    # JFIF's APP0 stays first.
    head = 1 if kept and kept[0][1] == 0xE0 else 0
    return (
        b"\xff\xd8"
        + b"".join(kept[:head])
        + ours
        + b"".join(kept[head:])
        + developed[at:]
    )


def chunk(kind, body):
    return (
        struct.pack(">I", len(body))
        + kind
        + body
        + struct.pack(">I", zlib.crc32(kind + body))
    )


def png16(image, icc):
    """A 16-bit RGB PNG of the 2 x 2 mean of `image`, filtered Up."""
    half = image.reduce(2)
    w, h = half.size
    pixels = half.tobytes()
    rows, above = bytearray(), bytes(w * 6)
    for y in range(h):
        row = bytearray(w * 6)
        row[0::2] = pixels[y * w * 3 : (y + 1) * w * 3]
        row[1::2] = bytes((x // 3 + y) & 255 for x in range(w * 3))
        rows.append(2)
        rows += bytes((a - b) & 255 for a, b in zip(row, above))
        above = bytes(row)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 16, 2, 0, 0, 0))
        + chunk(b"iCCP", b"ICC Profile\0\0" + zlib.compress(icc, 9))
        + chunk(b"cICP", PIXL_P3_CICP)
        + chunk(b"eXIf", tiff(w, h))
        + chunk(b"iTXt", b"XML:com.adobe.xmp\0\0\0\0\0" + XMP)
        + chunk(b"IDAT", zlib.compress(bytes(rows), 9))
        + chunk(b"IEND", b"")
    )


def main(developed_path, out):
    with open(developed_path, "rb") as f:
        developed = f.read()
    image = Image.open(io.BytesIO(developed)).convert("RGB")
    files = {
        "jpeg_test.jpeg": jpeg(developed, *image.size),
        "png_test.png": png16(image, Image.open(io.BytesIO(developed)).info["icc_profile"]),
    }
    for name, data in files.items():
        with open(f"{out}/{name}", "wb") as f:
            f.write(data)
        print(f"{hashlib.sha256(data).hexdigest()}  {name}  {len(data)}")


if __name__ == "__main__":
    main(*sys.argv[1:])
