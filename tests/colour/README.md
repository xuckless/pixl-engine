# Spectral data for the colour harness

`sh tests/colour/fetch.sh` downloads these files beside it, each pinned to
its SHA-256. They are git-ignored: nothing here is committed, and nothing
ships. `tools/colorfit` (a dev-only crate) reads them, and
`tests/colour_accuracy.rs` measures with them. The engine ships only the
matrices fitted from them (Pass 68 on).

| File | What | Source | Licence |
|---|---|---|---|
| `ARRI_D21_380_780_5.json` … `Sony_ILCE-9_380_780_5.json` (52) | every camera rawtoaces-data measures: spectral sensitivities, R/G/B, 380–780 nm at 5 nm (each file names its laboratory; the four Pass 67 started with, the Canon R5 and R6 Mark II and the Sony A7 IV and A7R IV, are Weta Digital's) | rawtoaces-data at `e9b8503` (v1.1.0), `data/camera/` | Apache-2.0 (`rawtoaces-data-LICENSE`; each file's header says so too) |
| `training_spectral.json` | 190 reflectance spectra, 380–780 nm at 5 nm | rawtoaces-data, `data/training/` | Apache-2.0 |
| `iso7589_stutung_380_780_5.json` | ISO 7589 studio tungsten | rawtoaces-data, `data/illuminant/` | Apache-2.0 |
| `cmf_1931.json` | CIE 1931 2° colour-matching functions, 360–830 nm at 1 nm | rawtoaces-data, `data/cmf/` (the CIE's dataset, DOI 10.25039/CIE.DS.xvudnb9b) | CC BY 4.0, as the file's header states |
| `CIE_illum_Dxx_comp.csv` | the daylight components S0, S1, S2, 300–830 nm at 5 nm | CIE, open-access dataset | CC BY-SA 4.0 |
| `CIE_illum_LEDs.csv` | illuminants LED-B1 … LED-V2, 380–780 nm at 5 nm | CIE, open-access dataset | CC BY-SA 4.0 |
| `CIE_illum_FLs.csv` | illuminants F1 … F12 and F3.1 … F3.15, 380–780 nm at 5 nm | CIE, open-access dataset | CC BY-SA 4.0 |
| `ciede2000testdata.txt` | the 34 CIEDE2000 test pairs | G. Sharma's page at the University of Rochester | published with the paper; used as test vectors |

The CIE asks for these citations, and the licences ask for attribution:

- CIE 2018, *Components of the relative spectral distribution of daylight
  used in the calculation of relative spectral power distributions of CIE
  daylight illuminants of different correlated colour temperatures*,
  International Commission on Illumination (CIE), Vienna, AT,
  DOI: 10.25039/CIE.DS.w7zunnny
- CIE 2018, *Relative spectral power distributions of illuminants
  representing typical LED lamps*, International Commission on Illumination
  (CIE), Vienna, AT, DOI: 10.25039/CIE.DS.vgssnyfg
- CIE 2018, *Relative spectral power distributions of illuminants
  representing typical fluorescent lamps*, International Commission on
  Illumination (CIE), Vienna, AT, DOI: 10.25039/CIE.DS.ukaymjdn
- CIE 2019, *Colour-matching functions of CIE 1931 standard colorimetric
  observer*, International Commission on Illumination (CIE), Vienna, AT,
  DOI: 10.25039/CIE.DS.xvudnb9b
- G. Sharma, W. Wu and E. N. Dalal, "The CIEDE2000 color-difference
  formula: implementation notes, supplementary test data, and mathematical
  observations", *Color Research & Application* 30(1), 2005, 21–30.

The CIE states CC BY-SA 4.0 in each dataset's own metadata file
(`…csv_metadata_v2.json`, `rightsList`), and states no licence on its web
pages. How PIXL uses them was settled on 2026-10-03 (Pass 67): the CIE's measured data points are used as facts, as
Adobe uses them, and credited by DOI and "CC BY-SA 4.0" here, in
`tools/colorfit` and in THIRD-PARTY-NOTICES once fitted matrices ship
(Pass 68); the matrices fitted from them are PIXL's.

The fitter's cross-check (Pass 69) runs rawtoaces 2.2.2's own solver on
these files and colorfit's A and D65 (`tools/colorfit/rawtoaces/run.sh`);
its answer, `tools/colorfit/rawtoaces/idt.json`, is committed, so the test
needs no container.

Illuminant A is computed from the CIE's formula and the D series from the
components (CIE 015:2018), so neither needs a table of its own.
