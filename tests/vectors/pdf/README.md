Reference vectors for the PDF image decoders (`src/pdf/`).

- `t88-annex-h.jb2`: the 860 bytes printed in ITU-T T.88 (02/2000) Annex H.1.
- `*.j2k` (all but `indices`): a 23 x 19 RGB picture whose sample `c` at
  `(x, y)` is `(11x + 7y + 85c + 9(xy mod 13)) mod 256`, encoded by OpenJPEG
  through Pillow 12.3: 3 resolutions, 8 x 8 code-blocks, the colour transform,
  layers at rates 4, 2 and lossless, 16 x 16 precincts, named by progression
  order; `tiles` has 12 x 11 tiles; `lossy` is the 9/7 wavelet at 60 dB.
- `indices.j2k`: the four grey samples 0, 1, 2, 3, lossless.
