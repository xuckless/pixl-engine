# rawtoaces beside colorfit (Pass 69's cross-check)

The fitter (`tools/colorfit/src/fit.rs`) is written from the Academy's
P-2013-001, not ported from rawtoaces. As a check, rawtoaces' own spectral
solver is run on the same cameras, chart and observer under colorfit's own
A and D65 spectra, and `tests/colour_accuracy.rs`
(`rawtoaces_fits_every_camera_alike`) compares the two patch by patch.

- `run.sh` is run by hand after `sh tests/colour/fetch.sh`. It does two
  things: `colorfit lights` writes the harness's eight lights in
  rawtoaces-data's format (`target/rawtoaces/lights/`), then `build.sh`
  runs in a throwaway Fedora 44 container. Both containers are capped at
  10 GB and pinned to cores 16–27. `build.sh`:
  - fetches rawtoaces 2.2.2 (SHA-256 pinned);
  - compiles its core with Ceres and Eigen, together with `idt.cpp`;
  - fits every camera `fetch.sh` pins under A and D65.
- `idt.json` is the answer, and it is committed. For each camera and light
  it holds: the white-balance multipliers, the IDT (the white-balanced
  camera → ACES 2065-1), the light's white as rawtoaces integrates it, and
  `camera_to_xyz`. The last is the IDT taken back to XYZ under the light
  (CAT02 from the ACES white to the light's white), so the test can adapt
  it by Bradford to the harness's output white, as it adapts everything
  else.
- rawtoaces is Apache-2.0. `idt.json` holds numbers its solver computed,
  from rawtoaces-data's files (Apache-2.0) and the CIE's tables (CC BY-SA
  4.0; see `tests/colour/README.md`).

**What it showed** (52 cameras, held-out ΔE2000 in the harness's frame):

- colorfit's held-out mean is never above rawtoaces' (the gap ranges from
  0.003 to 3.1), though rawtoaces trained on those patches.
- Where rawtoaces' white enters its fit at Y = 1, the two renders lie
  within a mean ΔE2000 of 1.24 of each other. Usually they are within
  0.25–0.9, and only the PowerShot S90 under A is above 1.
- **rawtoaces' white is not at Y = 1 when green is not the camera's
  highest-peaked channel.** Its `scale_illuminant` scales the light so that
  the highest-peaked channel integrates to 1, and the white then enters the
  fit at green's integral, `g`. Its targets have the white at Y = 1, and a
  matrix whose rows sum to 1 cannot rescale, so its Lab fit trades colour
  for exposure. The cases:
  - five Nikons whose blue peaks highest (D3300, D5300, D800E, D810, Z f),
    with `g` 2.1–2.2 under A and 1.1–1.2 under D65;
  - the D5100, with `g` 1.72 under D65;
  - the ARRI D21, with `g` 0.65 under A (its three channels tie at 1, and
    the tie goes to red).

  At `g` 1.1–1.2 the two renders still lie 0.6–0.75 apart. Further from
  1 (the seven cases at 0.65, 1.72 and 2.1–2.2), rawtoaces' answer is
  2.2–4.4 ΔE2000 from colorfit's, and its held-out mean is 2.5–4.5 against
  colorfit's 1.1–1.4.
  This is rawtoaces' behaviour; whether to report it upstream is open.
