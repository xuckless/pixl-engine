# PIXL's camera colour database

The camera colour `CameraColour::Pixl { version }` develops a RAW with
(Pass 68): one profile per camera body, fitted by PIXL from the camera's
measured spectral sensitivities. The engine embeds every version
(`src/raw/database.rs`) and reads it on each call that needs it.

| File | What it is |
|---|---|
| `v1.json` | version 1: 46 bodies, and the 6 left out with their reasons |
| `NOTICE.txt` | the credits the release's THIRD-PARTY-NOTICES.txt carries |
| `rawtoaces-data-LICENSE` | rawtoaces-data's licence (Apache-2.0), byte for byte as `tests/colour/fetch.sh` pins it |

## How it is made

`colorfit database <data dir> <out dir>` writes the newest version from the
data `tests/colour/fetch.sh` fetches, by the decisions in
`tools/colorfit/src/database.rs`:

```sh
sh tests/colour/fetch.sh
cargo run --release --manifest-path tools/colorfit/Cargo.toml -- database tests/colour data/camera-colour
```

CI's lint job runs exactly that and fails on any difference.
`tests/colour_accuracy.rs` holds the file to what the sweep measures through
the engine: which bodies are held, which carry the third calibration, and
the LED-B5 numbers.

**A version is frozen once committed.** The engine pins each file's SHA-256
(`every_version_is_the_file_it_was`), so a host that states `Pixl { version:
1 }` gets the same colour from every engine that holds version 1. A change
to anything the generator writes is a new version: a new fit, other data,
other lists, another name, another layout. `colorfit::database::VERSION`
moves on, the new file goes beside the old, and the engine adds it to
`VERSIONS`.

## What a version holds

- **Per camera:**
  - `camera`: its name (LibRaw's where LibRaw reads it).
  - `spectral_data`: the rawtoaces-data file it was fitted from, with its
    SHA-256.
  - `names`: the names a file is matched by.
  - `illuminants`: the calibrations as a DNG states them, each value
    rounded to 10⁻⁶. Each is a light (`A`, `D65`, and for 24 bodies
    `CoolWhiteFluorescent`, the third, fitted under F2, F11 and LED-B3),
    its `color_matrix` (XYZ → camera) and `forward_matrix` (balanced
    camera → XYZ D50), and `fit`: the mean CIEDE2000 over the 152 training
    patches, and the mean and 95th percentile over the 38 held-out patches,
    under the fit's own lights, in CIELab against D50.
  - `led_b5`: for the 7 bodies admitted behind today's colour under LED-B5,
    the held-out mean of PIXL's profile and of LibRaw's Adobe matrix there.
- **`not_held`:** the bodies that miss the admission bar, with the first
  reason each misses it by. They stay on `CameraColour::Container`.
- **`data`, `method`, `generator`:** where the data came from, and how the
  fits were made.

## How a file finds its camera

Names are matched exactly, never by likeness:
- **A camera format** (CR2, CR3, NEF, ARW, RW2, …) by LibRaw's normalised
  make and model. That is one name per body: every market name of a Canon
  is matched through its camera ID, and every name of a Sony through its
  model ID.
- **A DNG** by its own IFD0 Make and Model.

`probe` reports the names and which versions hold the camera
(`SourceInfo::camera_colour`). A file no entry names is refused by
`raw.colour`, naming the camera, never developed with another camera's
colour.

LibRaw names come from LibRaw's own tables, and the test holds each to
LibRaw's source. A DNG name is listed only where a real file shows it: the
fixtures' Canons, Sonys and Adobe's 5D Mark III DNG, and a DJI Mavic 2
Pro's Hasselblad L1D-20c (raw.pixls.us, SHA-256
`7afecae0db80d832941eeeb3c0eb2dc03f5696637b6e78b3c592e8c002dce4ec`).
Most bodies' DNGs (an Adobe DNG Converter output) are not matched yet. The
ARRI D21 (LibRaw does not read ARRI files) and the Insta360 X5 (no file
yet) are held but no file reaches them.

## Credits and licences

The matrices are PIXL's fits. The data they are fitted from, and its
licences, are in `NOTICE.txt`: rawtoaces-data (Apache-2.0) and the CIE's
open-access datasets, credited by DOI (CC BY 4.0, CC BY-SA 4.0).
