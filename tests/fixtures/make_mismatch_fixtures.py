"""Pass 112's two fixtures: our own picture carrying a profile that doesn't
describe it (tests/images/README.md, `rgb_grey_icc.jpg`, `grey_rgb_icc.png`).

    python3 -I tests/fixtures/make_mismatch_fixtures.py tests/images/jpeg_test.jpeg \
        grey.icc rgb.icc \
        tests/images/rgb_grey_icc.jpg tests/images/grey_rgb_icc.png

The two profiles are ones PIXL wrote; the committed pictures carry them.
Needs Pillow (made with 12.3.0); prints each profile's class, space and name,
then each file's size and SHA-256.
"""
import sys, hashlib
from PIL import Image, ImageCms
import io
src, grey_icc, rgb_icc, out_jpg, out_png = sys.argv[1:6]
g = open(grey_icc, 'rb').read(); c = open(rgb_icc, 'rb').read()
for name, b in (('grey', g), ('rgb', c)):
    p = ImageCms.ImageCmsProfile(io.BytesIO(b))
    print(name, len(b), b[12:16], b[16:20], repr(ImageCms.getProfileDescription(p).strip()))
im = Image.open(src)
im.draft('RGB', (375, 250))  # libjpeg's 1/8 scaled decode, then Lanczos
im = im.convert('RGB').resize((48, 32), Image.LANCZOS)
im.save(out_jpg, 'JPEG', quality=90, subsampling=0, icc_profile=g)
im.convert('L').save(out_png, 'PNG', icc_profile=c, compress_level=9)
for f in (out_jpg, out_png):
    d = open(f, 'rb').read(); print(f, len(d), hashlib.sha256(d).hexdigest())
