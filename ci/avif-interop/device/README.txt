PIXL AVIF check (Pass 73)
=========================

PIXL now writes AVIF as its one HEIF export. These files are what it writes:
SDR, wide colour, 10 and 12 bits, lossless, tiles, transparency, HDR (PQ and
HLG) and HDR gain maps, plus four very large files. I have already read every
one back with three decoders on the build machine (PIXL, libavif, libheif) and checked
the pixels and the metadata. What I cannot check is what Apple's apps and the
browsers show. That is what this is for: about 30 minutes in all.

Nothing here is uploaded anywhere. The mountain is your own iPhone photo with
its GPS removed. The road photo and the graphic are the repository's test
images.


Before you start
----------------
Write down:
  - the Mac's model, its macOS version, and the screen you look at
    (the built-in XDR screen, or an external one and which);
  - the iPhone's model and iOS version.

HDR only shows on an HDR screen (a MacBook Pro's XDR screen, an iPhone 12 or
later). Keep the brightness around the middle, not at full: the brighter the
screen is set, the less room is left above white. "HDR" in this check means
the snow and sky glow brighter than the white of the window around them.
00-original-mountain.heic, opened in Photos or Preview, shows you what that
looks like on your screen.


Step 1: the Mac script (5 minutes, runs by itself)
---------------------------------------------------
In Terminal:

    cd ~/Downloads/pixl-avif-check
    swift pixl-avif-check.swift . results
    zip -r results.zip results

It needs macOS 15 or later and the Xcode command line tools (the same as Pass 72's HEIC script). It records what ImageIO and Core Image make
of every file here: whether they open it, its size and colour as decoded,
whether a gain map is seen, and a small SDR and HDR rendering of each. Send
results.zip back to the build machine. If it fails to compile or stops, keep
what Terminal printed instead.


Step 2: Preview on the Mac
--------------------------
Select every .avif file from 01 to 15 in Finder and open them together in
Preview (they appear in its sidebar). Open 00-original-road.jpg and
00-original-mountain.heic too, to compare. Then open 21 to 24 one at a time
(large: give each up to a minute). Fill in the Preview column of the table.


Step 3: Safari and Chrome on the Mac
------------------------------------
Open index.html in Safari (double-click it), then drag it into Chrome. The
page puts each AVIF beside what it should look like, with a note on what to
look for. The large files are links at the bottom: open those one at a time.
Fill in the Safari and Chrome columns.


Step 4: the iPhone
------------------
1. In LocalSend on the iPhone, turn off "Save to gallery" in its settings,
   so received files go to the Files app. Then send the iPhone every .avif
   file and the two 00-original files from the Mac.
2. In Files, open each one (Quick Look). Fill in the "iPhone Files" column.
3. Photos (optional, but it is the one that matters most for HDR): in Files,
   share 02, 03, 05, 07, 11, 13, 14 and 15 and choose "Save Image". Look at
   them in Photos and fill in the "iPhone Photos" column.
4. Afterwards delete them from Photos, and from Albums > Recently Deleted, so
   they do not stay in your library or iCloud.

Optional, if at hand: Photos on the Mac (File > Import, then delete the
same way), Windows Photos, an Android phone's gallery. Add a column for each.


What each file is, and what to look for
---------------------------------------
00-original-road.jpg       The source of 01, 02, 04, 06: a Display P3 JPEG.
00-original-mountain.heic  Your iPhone HEIC, the source of 11 to 15. Shows HDR.

01-sdr-srgb.avif           The road, converted to sRGB, 8-bit. Looks like the JPEG.
02-sdr-p3-icc.avif         The road, Display P3 described by its ICC profile.
                           Identical to the JPEG.
03-sdr-p3-nclx-chart.avif  A colour chart in Display P3 described only by
                           numbers in the file (nclx), with no ICC profile.
                           Compare with 03-reference-chart.jpg (the same chart
                           with a P3 ICC profile): they must match. If the
                           AVIF's top row looks duller than the reference's,
                           the app ignores nclx and shows P3 as if it were sRGB.
04-sdr-10bit-444.avif      The road, sRGB, 10-bit, full colour resolution.
                           Looks like 01.
05-sdr-lossless-identity.avif
                           A diagram stored lossless with the "identity"
                           matrix. Identical to 05-reference.png. Purple or
                           green colours mean the app mishandles that matrix.
06-sdr-grid-2048.avif      The road stored as 6 tiles of 2048 pixels (an
                           iPhone stores its own photos in tiles too). Looks
                           like 01: zoom in and look for seams, gaps or green
                           blocks.
07-sdr-alpha.avif          Colour bars that fade from fully transparent (left)
                           to opaque (right), with a transparent disc in the
                           middle. Compare with 07-reference-alpha.png: the
                           background must show through. Black or white where
                           it should be see-through is wrong.

11-hdr-pq-10bit.avif       The mountain in HDR (PQ), 10-bit.
12-hdr-pq-12bit-444.avif   The same, 12-bit, full colour resolution.
13-hdr-hlg-10bit.avif      The same in HLG, the other HDR encoding.
                           For 11 to 13: on an HDR screen the snow and sky
                           glow above white, as in the original HEIC. Wrong:
                           grey, washed out or flat (HDR shown as if it were
                           SDR), or very dark.
14-gainmap-1ch.avif        The mountain as an SDR picture plus a gain map
                           (ISO 21496-1, the standard Apple's own HEICs use),
                           one channel.
15-gainmap-3ch.avif        The same with a three-channel map.
                           For 14 and 15: an app that reads the map shows HDR,
                           like the original. One that does not shows a normal
                           SDR picture, which is correct for it. Odd colours or
                           a broken picture are wrong.

21-large-102mp-single.avif     102 megapixels (11648 x 8735), one coded image.
22-large-102mp-grid-2048.avif  The same in 30 tiles of 2048. Seams?
23-limit-16384x16384.avif      268 megapixels: the largest picture libavif
                               (Chrome's decoder) opens by default.
24-limit-32768x2048.avif       32768 pixels wide: the longest side libavif
                               opens by default.
                           For 21 to 24: does it open, and roughly how long
                           does it take? 23 and 24 tell us whether Apple's
                           limits are lower than libavif's. If they are, PIXL
                           will refuse anything above Apple's limit.


The reply table
---------------
Fill in one mark per cell:
  ok  opens and looks like its reference
  H   (HDR rows) shows HDR: highlights above white
  S   (HDR rows) shows a normal SDR picture
  x   does not open, or shows nothing
  ~   opens but looks wrong: add a few words (duller, purple, seams, ...)
For 21 to 24 add the time it took, e.g. "ok 8s".

File  | Preview | Safari | Chrome | iPhone Files | iPhone Photos
------+---------+--------+--------+--------------+--------------
00 HEIC |       |        |        |              |
01    |         |        |        |              |   -
02    |         |        |        |              |
03    |         |        |        |              |
04    |         |        |        |              |   -
05    |         |        |        |              |
06    |         |        |        |              |   -
07    |         |        |        |              |
11    |         |        |        |              |
12    |         |        |        |              |   -
13    |         |        |        |              |
14    |         |        |        |              |
15    |         |        |        |              |
21    |         |        |        |              |   -
22    |         |        |        |              |   -
23    |         |        |        |              |   -
24    |         |        |        |              |   -

Devices: Mac ______  macOS ______  screen ______  iPhone ______  iOS ______

Send back: this table (typed or a photo of it) and results.zip.
