# PixlRGB

Version 1, 2026-10-03. Copyright (c) 2026 Syed Ali (xuckless),
PixlFoundation. This specification and the ICC profiles beside it are
licensed under the Creative Commons Attribution-ShareAlike 4.0
International licence (CC BY-SA 4.0,
<https://creativecommons.org/licenses/by-sa/4.0/>). A picture that embeds a
profile is free of those terms: see [NOTICE.txt](NOTICE.txt).

PixlRGB is the working space of PIXL, PixlFoundation's image engine: linear
RGB light whose primaries hold every colour there is. A camera's colours, and
the colours of every standard RGB space, are positive in it. It exists so that
an edit sees every colour a photograph holds, and an output is made from it
by a conversion PIXL states.

## Definition

| | x | y |
|---|---|---|
| Red | 0.7360 | 0.2644 |
| Green | −0.3256 | 1.3204 |
| Blue | 0.1414 | −0.0105 |
| White (D65) | 0.3127 | 0.3290 |

The primaries and the white are CIE 1931 xy chromaticities and are the
definition. Green and blue lie outside the chromaticity diagram, as the
primaries of any space that holds every colour must.

- **Linear form.** `R`, `G` and `B` are proportional to light. `(1, 1, 1)`
  is white. Values above 1 are light above white, and are kept: in PIXL's
  master, 1.0 is 203 cd/m² (ITU-R BT.2408's graphics white), and the
  master is held in 32-bit floats.
- **Integer form.** `V = L^(1/γ)` for `0 ≤ L ≤ 1`: a pure power, with no
  linear segment, from black to white, where `γ` is 2.2 as an ICC profile
  holds it: 144179/65536 = 2.19999695 (below, *The integer form's numbers*).
  It is for standard-dynamic-range files, at 10 bits or more. Light above
  white has no integer form; content with headroom is stored as linear
  floats.

A space this wide spends its codes on colours no picture holds, so an
integer step is larger than in a display space. The largest step between
neighbouring codes on a smooth ramp in the integer form, in ΔE2000:

| Bits | Sky | Skin | Neutral | Display P3's sky / skin |
|---|---|---|---|---|
| 8 | 1.38 | 1.39 | 0.41 | 0.71 / 0.78 |
| 10 | 0.34 | 0.34 | 0.10 | 0.18 / 0.19 |
| 12 | 0.086 | 0.086 | 0.026 | 0.044 / 0.048 |
| 16 | 0.0054 | 0.0054 | 0.0027 | 0.0028 / 0.0030 |

At 8 bits a gradient bands visibly, so PIXL writes PixlRGB integer files at
10 bits or more.

### Matrices

Computed from the primaries and white above in exact arithmetic and rounded
to ten decimals. They are informative: where they and the chromaticities
disagree in the last place, the chromaticities are right.

Linear PixlRGB → CIE XYZ (D65 white at `Y = 1`):

```text
⎡X⎤   ⎡ 0.9401642213  −0.1665451578   0.1768368635⎤ ⎡R⎤
⎢Y⎥ = ⎢ 0.3377437773   0.6753876729  −0.0131314503⎥ ⎢G⎥
⎣Z⎦   ⎣−0.0005109588   0.0026598121   1.0869088975⎦ ⎣B⎦
```

CIE XYZ → linear PixlRGB:

```text
⎡ 0.9768075112   0.2414872446  −0.1560061742⎤
⎢−0.4884438167   1.3598071400   0.0958968251⎥
⎣ 0.0016544875  −0.0032141070   0.9197322996⎦
```

Linear PixlRGB → linear Rec.2020 (ITU-R BT.2020's primaries, the same
white):

```text
⎡ 1.4939378931  −0.5267895126   0.0328516195⎤
⎢−0.0808443527   1.2028264927  −0.1219821400⎥
⎣ 0.0016574785  −0.0293187605   1.0276612821⎦
```

Linear Rec.2020 → linear PixlRGB, every entry positive:

```text
⎡ 0.6856241563   0.3006112504   0.0137645934⎤
⎢ 0.0461034038   0.8540014684   0.0998951279⎥
⎣ 0.0002094925   0.0238794711   0.9759110364⎦
```

**Luminance** is the `Y` row: `Y = 0.3377437773 R + 0.6753876729 G −
0.0131314503 B`. Blue's weight is negative. A colour's luminance is never
below zero; a value outside the visible range (below) can have a negative
one.

### The integer form's numbers

The integer form is computed with the numbers its profile, `PixlRGB.icc`,
states, so that a reader working from the profile and one working from this
page land on the same samples. Under a pure power the curve is steep near
black, and the colorants' rounding alone moves a dark channel by up to 30
16-bit codes, so an implementation of the integer form uses these, not the
matrices above:

- **The curve:** `γ = 144179/65536` (the s15.16 nearest 2.2).
- **The colorants**, in the profile's D50 connection space, each an s15.16
  number (the integer over 65536):

  | | Red | Green | Blue |
  |---|---|---|---|
  | X | 65074 (0.9929504395) | −10432 (−0.1591796875) | 8547 (0.1304168701) |
  | Y | 23747 (0.3623504639) | 43515 (0.6639862061) | −1726 (−0.0263366699) |
  | Z | −262 (−0.0039978027) | 899 (0.0137176514) | 53423 (0.8151702881) |

  They are the matrix above adapted from D65 to D50 by Bradford (as Little
  CMS does, D50 = (0.9642, 1, 0.8249)) and rounded to s15.16: at most
  6.73e-6 from the exact values, inside the half step of 7.63e-6.
- **The adaptation** from D65, the `chad` tag, also s15.16:
  `(68674, 1502, −3291; 1939, 64912, −1119; −606, 988, 49262) / 65536`.

Taken back to D65 through that `chad`, the profile's matrix is the one above
to 1.6e-5. The linear form is the matrices above exactly: PIXL computes
light in linear PixlRGB with them, and its profile, `PixlRGB-linear.icc`,
states the same colorants rounded, which no linear-light consumer can
see.

## How the primaries were chosen

They were chosen on 2026-10-03 from candidates the pass that
made PixlRGB computed and charted. The rule behind the chosen triangle:

1. **The visible range** is the convex hull, in CIE 1931 xy, of the
   chromaticity of every row of the CIE 1931 2° colour-matching functions
   (360–830 nm at 1 nm). Every mixture of spectral lights lies on a chord
   between two of them, and the purple line closes the hull.
2. **The standard primaries** join it: those of sRGB, Display P3, Adobe RGB
   and Rec.2020, as published. Display P3's red (0.680, 0.320) and
   Rec.2020's (0.708, 0.292) have `x + y = 1`, so `Z = 0`, which no light
   has; they lie 1.15e-4 and 3.9e-5 outside the visible range. Holding them
   makes every colour of every standard space positive in PixlRGB.
3. **The triangle of least area** that holds all of these, its area
   measured in CIE 1976 u′v′, where equal areas are closer to equally many
   colours to the eye. Each side of such a triangle touches the hull, so a
   triangle is three directions; every triple on a 1° grid was scored, and
   the best eight refined by Nelder and Mead's simplex. They agree on the
   least area to 1.5e-7 of it.
4. **Rounded outward** to four decimals: of the triangles whose six
   coordinates each lie between one ten-thousandth below and two above the
   minimum's own, the least in u′v′ that still holds every point.

The result holds the visible range and the standard primaries with a margin
of 4.5e-6 in xy. Of its area, 6.17% in u′v′ (27.2% in xy) is not a colour.
One code step of the integer form at 8 bits moves a mid-saturated colour by
0.86 ΔE2000 on average (Rec.2020: 0.58), at 16 bits by 0.0033.

`tools/colorfit/src/pixlrgb.rs` in PIXL's source writes the derivation out and
reproduces the numbers above; the other candidates, and what each costs, are
listed there.

### What a camera records

A camera's colour is a 3 × 3 estimate, so it can place a real surface
outside the visible range. Measured on the 52 cameras whose spectral
sensitivities rawtoaces-data publishes, through PIXL's fitted profiles and the
190 training reflectances: under D65 every patch lies inside; under D50 one
deep-red patch lies outside on 15 cameras (by at most 5.0e-3 in xy); under
tungsten the same patch on all 52 (1.8e-2); under LED and fluorescent light
that patch and a few beside it (3.6e-2). PIXL keeps such a value as the
camera gave it.

## The ICC profiles

`PixlRGB.icc` (the integer form) and `PixlRGB-linear.icc` (the linear form)
are ICC version 4 matrix/TRC display profiles, written by PIXL's colour
engine (Little CMS) and held to these files by PIXL's tests. Their
description tags read `PixlRGB` and `linear PixlRGB`, and their copyright
tags state this licence and credit the CIE. The connection space is D50,
with the Bradford adaptation from D65 stated in the `chad` tag, as ICC v4
asks. They carry no `chrm` tag: its numbers cannot be negative. A PIXL file
in linear PixlRGB carries `PixlRGB-linear.icc`; no CICP code point names
PixlRGB.

## In PIXL

Every float stage of PIXL's pipeline works in linear PixlRGB. Outputs leave
it through PIXL's conversion into their own space: Display P3 for standard
pictures, Rec.2020 for PQ and HLG, which are defined in Rec.2020's primaries.
An HDR master written as floats stays in linear PixlRGB, described by the
linear profile. A caller can also name PixlRGB as an output space, in its
integer form (written at 10 bits or more) or linear.
In the master, a grade step that pushes a colour out of the visible range has
it pulled back onto the range's edge with its luminance and dominant
wavelength kept; values that were outside before the step are left alone.

## Proofs

`proofs/pixlrgb/` in PIXL's source checks the claims on this page in Lean 4
with Mathlib, in exact arithmetic from the chromaticities above: the matrix is
invertible and its inverse is the one given, `(1, 1, 1)` maps to D65,
luminance weights sum to 1, sRGB, Display P3, Adobe RGB and Rec.2020 lie
strictly inside, every vertex of the visible range lies inside, every
non-negative spectrum over the CIE 1931 table is non-negative in PixlRGB, and
all three primaries are imaginary.

## Credits

The primaries are derived from the CIE 1931 standard colorimetric observer:
CIE 2019, *Colour-matching functions of CIE 1931 standard colorimetric
observer*, International Commission on Illumination (CIE), Vienna, DOI
10.25039/CIE.DS.xvudnb9b, licensed under CC BY 4.0. The CIE's data points are
used as measured facts; no CIE table is reproduced here.

The camera measurements above use rawtoaces-data (Academy Software
Foundation), commit e9b8503, licensed under the Apache License 2.0.
