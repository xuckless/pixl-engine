/*
 * SPDX-License-Identifier: MIT
 *
 * PIXL's C interface to LibRaw (pixl_libraw.cpp). PIXL's own code, not
 * LibRaw's, published under the MIT licence (LICENSE beside it) with the
 * library it is built into: LibRaw and this shim make one shared library,
 * pixl_libraw (CMakeLists.txt, one directory up), which exports these
 * functions and nothing else.
 *
 * Why a shim rather than LibRaw's C API:
 *  - every function here is noexcept and catches everything: a C++ exception
 *    unwinding into Rust is undefined behaviour;
 *  - every struct is fixed-width plain data, so bindgen's output
 *    (src/libraw_sys.rs, ci/libraw-bindgen.sh) has one layout on every
 *    target, where libraw_data_t's depends on the platform's long and
 *    time_t;
 *  - the EXIF callback must read value bytes through LibRaw's C++ datastream.
 *
 * Lifetimes: a handle borrows the buffer it was opened on until
 * pixl_raw_close. Pointers a call returns (the mosaic, EXIF bytes, the
 * black pattern) live until pixl_raw_close; a thumbnail's bytes live until
 * the next pixl_raw_thumb or pixl_raw_close.
 */
#ifndef PIXL_LIBRAW_H
#define PIXL_LIBRAW_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
#define PIXL_RAW_NOEXCEPT noexcept
extern "C" {
#else
#define PIXL_RAW_NOEXCEPT
#endif

/* The library's whole interface. Everything else in it, LibRaw included, is
 * compiled with hidden visibility. PIXL_LIBRAW_BUILD is defined while
 * building the library; PIXL_LIBRAW_STATIC for a static archive (the
 * fuzzers' build). */
#if defined(PIXL_LIBRAW_STATIC)
#define PIXL_RAW_API
#elif defined(_WIN32)
#if defined(PIXL_LIBRAW_BUILD)
#define PIXL_RAW_API __declspec(dllexport)
#else
#define PIXL_RAW_API __declspec(dllimport)
#endif
#else
#define PIXL_RAW_API __attribute__((visibility("default")))
#endif

typedef struct PixlRaw PixlRaw;

/* A failed call: LibRaw's error code (LibRaw_errors, or a positive errno),
 * or PIXL_RAW_EXCEPTION when the shim caught an exception, and a message. */
#define PIXL_RAW_EXCEPTION (-200001)
/* `unpack` asked for more of the file than it holds: the file was cut short
 * (LibRaw's loaders read past the end without counting a data error). */
#define PIXL_RAW_TRUNCATED (-200002)
typedef struct PixlRawError {
  int32_t code;
  char message[256];
} PixlRawError;

/* What LibRaw states about a file after open (and, for the levels, after
 * unpack: LibRaw computes the black from masked photosites inside unpack). */
typedef struct PixlRawInfo {
  /* Geometry. The stored image is raw_width × raw_height photosites; the
   * visible (active) area starts at (left_margin, top_margin) and is
   * width × height. Margins are even for Bayer sensors. */
  uint32_t raw_width;
  uint32_t raw_height;
  uint32_t width;
  uint32_t height;
  uint32_t top_margin;
  uint32_t left_margin;
  /* raw_inset_crops[0] (cleft, ctop, cwidth, cheight), absolute; 0xffff
   * where unset. */
  uint16_t inset_crop[4];
  int32_t flip;

  /* The colour layout. filters: 0 none, 1 Leaf 16×16, 9 X-Trans, else the
   * 8-row × 2-column pattern FC() reads, relative to the visible area. */
  uint32_t filters;
  int32_t colors;
  char cdesc[8];
  /* X-Trans (filters 9), relative to the visible area as FC() is: LibRaw
   * fills it from a RAF's layout and a DNG's CFAPattern alike (xtrans_abs,
   * the sensor-relative copy, only for a RAF). */
  int8_t xtrans[36];

  /* Levels: black + cblack[COLOR] + the pattern (cblack[6..]) over
   * pattern_rows × pattern_cols, in visible-area coordinates. maximum is the
   * white, black included. */
  uint32_t black;
  uint32_t cblack[4];
  uint32_t pattern_rows;
  uint32_t pattern_cols;
  uint32_t maximum;
  uint32_t linear_max[4];
  uint32_t raw_bps;

  /* Colour. cam_xyz: XYZ → camera, one row per camera colour (cdesc
   * order); all zero when LibRaw's table has no matrix for the camera.
   * cam_mul: the as-shot multipliers (cam_mul[3] 0: the second green is
   * the first). */
  float cam_mul[4];
  float cam_xyz[4][3];
  uint32_t dng_version;
  uint32_t dng_parsed[2];
  uint32_t dng_illuminant[2];
  float dng_colormatrix[2][4][3];
  float dng_calibration[2][4][4];
  float dng_analogbalance[4];
  float dng_asshotneutral[4];
  uint32_t dng_levels_parsed;

  /* The camera and the shot, as LibRaw parsed them. */
  char make[64];
  char model[64];
  /* LibRaw's own identification of the body (normalize_model.cpp): one name
   * per body whatever its market's name in the EXIF (a Canon by its camera
   * ID, a Sony by its model ID). LibRaw's colour table is looked up by it,
   * and so is PIXL's camera database. */
  char normalized_make[64];
  char normalized_model[64];
  char lens_make[128];
  char lens[128];
  float iso_speed;
  float shutter;
  float aperture;
  float focal_len;
  uint32_t focal_35mm;
  int64_t timestamp;

  /* What would make the frame something other than one plain mosaic. */
  uint32_t raw_count;
  uint32_t is_foveon;
  int32_t fuji_width;
  int32_t as_shot_wb_applied;
  int32_t phase_one_format;
  uint32_t decoder_flags;
  int32_t is_floating_point;
  int32_t data_errors; /* LibRaw's count of corrupt data it decoded past */
  uint32_t thumb_count;
} PixlRawInfo;

/* The unpacked samples: samples per photosite (1 for a mosaic, 3 or 4 for a
 * linear or multi-shot frame), the row stride in u16 elements. */
typedef struct PixlRawMosaic {
  const uint16_t *data;
  uint32_t width;
  uint32_t height;
  uint32_t samples;
  uint64_t stride;
} PixlRawMosaic;

/* One captured EXIF entry: LibRaw's tag with its IFD flags in bits 16 and
 * up, the TIFF type, the count, the file's byte order, the value bytes as
 * stored, and where they lay, relative to the TIFF header LibRaw parsed
 * them under (what a DNG's DNGPrivateData records of a MakerNote). */
typedef struct PixlRawExifEntry {
  uint32_t tag;
  uint16_t type;
  uint8_t big_endian;
  uint32_t count;
  const uint8_t *bytes;
  uint64_t len;
  uint64_t offset;
} PixlRawExifEntry;

/* An embedded preview LibRaw lists (thumbs_list): its internal format
 * (LibRaw_internal_thumbnail_formats), size, own orientation (0xffff
 * unknown), length, and its offset in the file (negative: none). */
typedef struct PixlRawThumbInfo {
  int32_t format;
  uint16_t width;
  uint16_t height;
  uint16_t flip;
  uint32_t length;
  int64_t offset;
} PixlRawThumbInfo;

/* An unpacked preview: LibRaw_thumbnail_formats (1 JPEG, 2 8-bit bitmap,
 * 3 16-bit bitmap, …), size, colours, bytes. */
typedef struct PixlRawThumb {
  int32_t format;
  uint16_t width;
  uint16_t height;
  int32_t colors;
  const uint8_t *data;
  uint64_t len;
} PixlRawThumb;

/* Open `len` bytes at `data` (borrowed until pixl_raw_close), reading frame
 * `shot_select`. On success *out is a handle; on failure *out is NULL. */
PIXL_RAW_API int32_t pixl_raw_open(const uint8_t *data, uint64_t len, uint32_t shot_select, PixlRaw **out,
                      PixlRawError *err) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_info(const PixlRaw *raw, PixlRawInfo *out, PixlRawError *err) PIXL_RAW_NOEXCEPT;
/* The black pattern's pattern_rows × pattern_cols values, row by row. */
PIXL_RAW_API int32_t pixl_raw_black_pattern(const PixlRaw *raw, const uint32_t **values, uint64_t *count,
                               PixlRawError *err) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_unpack(PixlRaw *raw, PixlRawError *err) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_mosaic(const PixlRaw *raw, PixlRawMosaic *out, PixlRawError *err) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API uint64_t pixl_raw_exif_count(const PixlRaw *raw) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_exif_entry(const PixlRaw *raw, uint64_t index, PixlRawExifEntry *out) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_thumb_info(const PixlRaw *raw, uint32_t index, PixlRawThumbInfo *out,
                            PixlRawError *err) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API int32_t pixl_raw_thumb(PixlRaw *raw, uint32_t index, PixlRawThumb *out, PixlRawError *err) PIXL_RAW_NOEXCEPT;
/* Ask a pixl_raw_unpack running on `raw` (on another thread) to stop. Safe
 * from any thread at any time before pixl_raw_close: it only raises two
 * atomic flags. LibRaw's decoders read its flag between rows and its
 * progress handler is asked at unpack's stage boundaries; unpack then fails
 * with LIBRAW_CANCELLED_BY_CALLBACK. A decoder that never reads the flag
 * (CR3's, Fuji's compressed RAF) runs to its end, and the handle is good
 * for nothing but pixl_raw_close afterwards. */
PIXL_RAW_API void pixl_raw_cancel(PixlRaw *raw) PIXL_RAW_NOEXCEPT;
PIXL_RAW_API void pixl_raw_close(PixlRaw *raw) PIXL_RAW_NOEXCEPT;

#ifdef __cplusplus
}
#endif

#endif
