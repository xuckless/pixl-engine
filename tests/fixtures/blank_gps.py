#!/usr/bin/env python3
"""Blank the GPS values of a HEIC's EXIF in place, keeping every byte offset.

    python3 tests/fixtures/blank_gps.py IN.HEIC tests/images/iphone_gainmap.heic

The Exif item is found through `iloc`; inside it, every entry of the GPS IFD
(tag 0x8825) keeps its tag, type and count, and has its value bytes — inline
or pointed to — overwritten with zeros. Nothing moves, so the container, the
pixels, the gain map and every other metadata block are byte-identical to the
original; only where the photograph was taken is gone. The script refuses to
write if it finds any other trace of GPS it does not blank (an XMP item that
names it).
"""
import struct
import sys


def boxes(b, off, end):
    while off + 8 <= end:
        size, typ = struct.unpack(">I4s", b[off:off + 8])
        hdr = 8
        if size == 1:
            size = struct.unpack(">Q", b[off + 8:off + 16])[0]
            hdr = 16
        elif size == 0:
            size = end - off
        yield typ.decode("latin1"), off, off + hdr, off + size
        off += size


def item_locations(b):
    top = {t: (s, e) for t, _, s, e in boxes(b, 0, len(b))}
    meta_start, meta_end = top["meta"]
    inner = {t: (o, s, e) for t, o, s, e in boxes(b, meta_start + 4, meta_end)}
    _, s, e = inner["iloc"]
    ver = b[s]
    p = s + 4
    offset_size, length_size = b[p] >> 4, b[p] & 15
    base_size = b[p + 1] >> 4
    index_size = (b[p + 1] & 15) if ver in (1, 2) else 0
    p += 2
    if ver < 2:
        n = struct.unpack(">H", b[p:p + 2])[0]
        p += 2
    else:
        n = struct.unpack(">I", b[p:p + 4])[0]
        p += 4

    def rd(sz):
        nonlocal p
        v = int.from_bytes(b[p:p + sz], "big") if sz else 0
        p += sz
        return v

    locs = {}
    for _ in range(n):
        iid = rd(2) if ver < 2 else rd(4)
        cm = rd(2) & 15 if ver in (1, 2) else 0
        rd(2)
        base = rd(base_size)
        extents = []
        for _ in range(rd(2)):
            rd(index_size)
            extents.append((rd(offset_size), rd(length_size)))
        locs[iid] = (cm, base, extents)
    types = {}
    _, s, e = inner["iinf"]
    ver = b[s]
    first = s + 4 + (2 if ver == 0 else 4)
    for t, _, ps, pe in boxes(b, first, e):
        if t == "infe" and b[ps] >= 2:
            body = b[ps + 4:pe]
            iid = struct.unpack(">H", body[0:2])[0] if b[ps] == 2 else struct.unpack(">I", body[0:4])[0]
            at = 4 if b[ps] == 2 else 6
            types[iid] = body[at:at + 4].decode("latin1")
    return locs, types


def blank_gps(b, start, length):
    """Zero every GPS value in the TIFF inside the Exif item at `start`."""
    tiff = start + 4 + struct.unpack(">I", b[start:start + 4])[0]
    le = b[tiff:tiff + 2] == b"II"
    e = "<" if le else ">"
    sizes = {1: 1, 2: 1, 3: 2, 4: 4, 5: 8, 7: 1, 9: 4, 10: 8, 12: 8}
    ifd0 = tiff + struct.unpack(e + "I", b[tiff + 4:tiff + 8])[0]
    n = struct.unpack(e + "H", b[ifd0:ifd0 + 2])[0]
    gps = None
    for i in range(n):
        ent = ifd0 + 2 + 12 * i
        tag = struct.unpack(e + "H", b[ent:ent + 2])[0]
        if tag == 0x8825:
            gps = tiff + struct.unpack(e + "I", b[ent + 8:ent + 12])[0]
    if gps is None:
        return 0
    n = struct.unpack(e + "H", b[gps:gps + 2])[0]
    blanked = 0
    for i in range(n):
        ent = gps + 2 + 12 * i
        typ, count = struct.unpack(e + "HI", b[ent + 2:ent + 8])
        size = sizes.get(typ, 1) * count
        if size <= 4:
            b[ent + 8:ent + 12] = bytes(4)
        else:
            at = tiff + struct.unpack(e + "I", b[ent + 8:ent + 12])[0]
            assert start <= at and at + size <= start + length, "GPS value outside the Exif item"
            b[at:at + size] = bytes(size)
        blanked += 1
    return blanked


def main():
    src, dst = sys.argv[1], sys.argv[2]
    b = bytearray(open(src, "rb").read())
    locs, types = item_locations(b)
    total = 0
    for iid, kind in types.items():
        cm, base, extents = locs[iid]
        if kind == "Exif":
            assert cm == 0 and len(extents) == 1
            off, length = extents[0]
            total += blank_gps(b, base + off, length)
        elif kind == "mime":
            for off, length in extents:
                data = bytes(b[base + off:base + off + length]) if cm == 0 else b""
                assert b"GPS" not in data, f"item {iid} (XMP) names GPS; not blanked"
    assert total > 0, "no GPS entries found"
    open(dst, "wb").write(b)
    print(f"{total} GPS entries blanked → {dst}")


if __name__ == "__main__":
    main()
