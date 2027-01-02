# Camera colour: accuracy per camera

What PIXL's camera profiles ([raw.md](raw.md#pixls-camera-database-srcrawdatabasers-datacamera-colour))
measure, body by body. The tables are written from
`data/camera-colour/v1.json` by the camera-colour tool, never by hand:

```sh
cargo run --release --manifest-path tools/colorfit/Cargo.toml -- \
  accuracy data/camera-colour/v1.json docs/engine/camera-colour-accuracy.md
```

## How to read them

- The figures are **CIEDE2000** on the 38 held-out patches of the training
  reflectances, which the fit never saw, in CIELab against D50: the mean, and
  the 95th percentile. Lower is closer.
- They are of a **synthetic sensor** made from the body's measured spectral
  sensitivities, under the calibration's own light (the third calibration:
  F2, F11 and LED-B3). No photograph, lens, noise or demosaic is in them.
- **LED-B5** is given for the bodies admitted behind LibRaw's Adobe matrix
  there: PIXL's held-out mean and LibRaw's, as the sweep measured them through
  the engine.
- **Matched by name** says whether any file reaches the profile.
- A body that missed the admission bar is not held, and is listed with the
  first figure it missed by.

<!-- table -->
<!-- end table -->
