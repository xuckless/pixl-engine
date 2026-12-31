# Face photographs: where they come from

Three public-domain photographs for `tests/faces.rs` (Pass 95e). They were
chosen on the coordinator's rule (2026-10-07): CC0 or public domain from
Wikimedia Commons, pinned by hash, and **never the owner's own photographs
of people**. Evaluation sets such as CelebAMask-HQ and LaPa are never
committed.

**Each file here was made from its original** with ImageMagick 7.1.2-27:
`magick <original> -resize 640x640 -strip -define png:color-type=2
-define png:bit-depth=8 <name>.png`.
- The longer side is 640, so the fit into YuNet's 640² grid moves no pixel.
- Each original is sRGB (its embedded ICC profile is sRGB IEC61966-2.1),
  so dropping the profile leaves the colours as they were.
- Each original was checked against the SHA-1 that Commons states for it.

`reference.json` is made from these files by
`tests/fixtures/faces_reference.py`, once, in the dev container.

## `cristoforetti.png` (512 × 640, one face)

- **Commons:** <https://commons.wikimedia.org/wiki/File:Samantha_Cristoforetti_official_portrait_in_an_EMU_spacesuit.jpg>
- **Original:** 3200 × 4000, 1,337,435 B; SHA-1
  `323d5be89c5c42598b5a8efae80af80cc130af24` (Commons), SHA-256
  `2f04a4f34876ad574ecd03b149194562d33d17d6ec2633fc8dad7357b0dfba77`.
- **Author:** Robert Markowitz, NASA, 2013-08-21.
- **Licence:** public domain, as a work of NASA (Commons: "Public domain").
- **This file's SHA-256:**
  `d72f3cfe40e937b63acd504cb4fc9a1dd8c63c63aaef33375685a921b1800aa7`

## `artemis2_crew.png` (512 × 640, four faces)

- **Commons:** <https://commons.wikimedia.org/wiki/File:Artemis_2_Crew_Portrait.jpg>
- **Original:** 5878 × 7348, 5,424,279 B; SHA-1
  `878df05db46a86437cfdb4c97c96899d9721ebb1` (Commons), SHA-256
  `dfb33e632ff3e6ca11a24569408733311dd623ca0b2cad288d7d9a18370e0b51`.
- **Author:** Josh Valcarcel, NASA, 2023-03-29.
- **Licence:** public domain, as a work of NASA (Commons: "Public domain").
- **This file's SHA-256:**
  `a18a8d4593719053c34d5ddc19ec90b8ba962a4d2b9295437d8b5b79dc3875e2`

## `melvin_dogs.png` (640 × 512, one face and two dogs)

- **Commons:** <https://commons.wikimedia.org/wiki/File:NASA_astronaut_Leland_D._Melvin_with_his_dogs_Jake_and_Scout.jpg>
- **Original:** 4000 × 3200, 1,393,276 B; SHA-1
  `d70fe4bd18ffd66bc7d63dd07d76f48f00d66d5c` (Commons), SHA-256
  `a67825ab51aec7389eb7c22ca1ea98d5fac621b13fb71a2eedcaaea7678013a1`.
- **Author:** Robert Markowitz, NASA, 2009-08-07.
- **Licence:** public domain, as a work of NASA (Commons: "Public domain").
- **This file's SHA-256:**
  `4dc53d0f00a4f0a4d3db877940f28c68d3676c285bb13bf0a36910df084fe1f0`

NASA's guidelines ask that its imagery not be used to imply endorsement.
These files are test fixtures only.
