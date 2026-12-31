PIXL JPEG XL HDR check (Pass 76)
================================

The question: does Playroom's Electron (44.4.3, Chromium 152), with JPEG XL
turned on, show an HDR JPEG XL in HDR on the Mac? If it does, Playroom's
quick previews are JPEG XL files. If it does not, the engine hands Playroom
the picture as half floats, and Playroom draws them on an HDR canvas; this
page tries that too. About 10 minutes.

Everything is local: the page is a small Electron app that opens the files
in this folder. The mountain is your own iPhone photo (GPS removed), as in
the AVIF check.


Before you start
----------------
- The MacBook's built-in XDR screen, brightness around the middle (not
  full), Low Power Mode off. HDR only shows with headroom above white.
- Node.js on the Mac (`node --version`; the CI runner's is fine).


Step 1: start it (2 minutes, one download of about 100 MB)
----------------------------------------------------------
The folder arrives as pixl-jxl-check in the synced Public folder (or as
jxl-hdr-check.zip, to unzip). In Terminal, inside it:

    npm install
    npm start

`npm install` fetches Electron 44.4.3, the version Playroom uses, into this
folder only. A window opens with the page. The grey box at the top says
what the page found by itself (versions, the screen); each picture's
caption says whether it decoded.


Step 2: mark each row (5 minutes)
---------------------------------
Each row puts a file beside its SDR picture. For each row choose one mark:

  H   shows HDR: the bright parts glow brighter than the white box at the top
  S   shows a normal SDR picture (highlights no brighter than white)
  x   shows nothing
  ~   shows, but looks wrong: add a few words (washed out, too dark,
      wrong colours, banding, ...)

The rows:
  A, B   the controls: the mountain and a step chart as PQ AVIF, which
         Chromium shows in HDR. If these are not H, the screen is not in
         HDR: mark what you see, note it, and skip to step 4.
  C-F    the question: the same two pictures as PQ JPEG XL, lossless and
         lossy. Each should look like its control. If it shows HDR,
         compare its brightest parts with the control's (A for the
         mountain, B for the chart) and write same, dimmer or brighter
         in its box.
  G, H   the master's gain-map files (a JPEG and an AVIF): HDR in a viewer
         that reads the map, SDR in one that does not. Both are fine.
  I, J   the fallback: the master's half floats drawn on an HDR canvas.
         The middle tones should match the SDR picture beside them.

The step chart: top row, left to right, 1/2, 1, 2, 4, 8 and 16 times SDR
white. In HDR every patch from the second on is brighter than the one
before, until the screen runs out of headroom (an XDR screen at mid
brightness reaches about 4 to 8 times); in SDR every patch from the second
on is the same white. The ramp below runs from 1/4 to 16 times white.

Press "Save results" at the bottom. It writes results.json in this folder.


Step 3: without the flag (1 minute)
-----------------------------------
Quit the app (Cmd-Q), then:

    npm run without-flag

The same page with JPEG XL left off, as plain Electron would be. No marks
needed: press "Save results" (it writes results-without-flag.json) and
quit.


Step 4: send it back
--------------------
Leave results.json and results-without-flag.json in the folder: the
build machine needs them: copy them back. Afterwards the folder can be deleted (node_modules holds
Electron).


Results (2026-10-03, a MacBook)
-----------------------------------------
Electron 44.4.3, Chromium 152.0.7977.130, macOS 27.0 arm64; the built-in
XDR screen (P3, 10 bits) and an external 27N7U (BT.2020);
`dynamic-range: high` true.

- With the flag every row is H: the PQ AVIF controls, the PQ JPEG XL
  lossless and lossy (mountain and chart), the master's gain-map JPEG and
  AVIF, and the half floats on the WebGPU canvas (toneMapping extended).
- Without it every JPEG XL is "not decoded (EncodingError)"; the other
  rows are unchanged.
- The JPEG XL against the AVIF: "didn't notice a difference worth pointing
  out, but I think the JXLs were a little dimmer".
- The SDR means the page measured are the Linux self-test's to 0.1 code.

Why the JPEG XL is a little dimmer (measured on the build machine with the same
Electron): Chromium's JPEG XL decoder ignores `intensity_target`, and
treats a PQ JPEG XL as an image that states no light level, for which it
assumes 1000 cd/m². The mountain's AVIF stating no light level, or 1000,
renders as the JPEG XL does (SDR mean 83.6 against 83.5); stating its real
MaxCLL of 582 it renders brighter (95.9). The master's highlights below
1000 cd/m² are then compressed as if the picture reached 1000.
