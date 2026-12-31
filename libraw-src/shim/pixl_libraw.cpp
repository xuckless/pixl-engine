/*
 * SPDX-License-Identifier: MIT
 *
 * PIXL's shim over LibRaw (see pixl_libraw.h for why it exists). PIXL's own
 * code, under the MIT licence (LICENSE beside it): it includes LibRaw's
 * headers and calls its public C++ API, and modifies nothing of LibRaw.
 *
 * Every exported function is noexcept and catches everything, so no C++
 * exception crosses into Rust. LibRaw itself throws internally and catches
 * at each of its API entries; the catch-alls here are the backstop for an
 * allocation failure or anything else that slips past.
 */
#include "pixl_libraw.h"

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstdio>
#include <cstring>
#include <memory>
#include <new>
#include <string>
#include <vector>

#include "libraw/libraw.h"

namespace {

/* One EXIF entry LibRaw's parser walked past, as the file stores it. */
struct Entry {
  uint32_t tag;
  uint16_t type;
  uint8_t big_endian;
  uint32_t count;
  std::vector<uint8_t> bytes;
  uint64_t offset;
};

/* At most this many entries, and this many bytes per value: a corrupt file
 * cannot make the capture grow without bound. */
constexpr size_t MAX_ENTRIES = 16384;

/* How far past the end of the file `unpack` may read before the file is
 * called cut short. Whole files ask for nothing past their end, except
 * where a bit reader reads ahead (the Olympus E-410 ORF: 818 bytes); a
 * Panasonic loader reads 16 KiB blocks. A file cut by less than this can
 * still develop, its last rows from the decoder's stale buffer. */
constexpr uint64_t PAST_END_ALLOWED = 64 * 1024;
constexpr uint64_t MAX_VALUE = 16u << 20;

/* The captured values' total per handle. Entries may share one region of the
 * file, so the per-value and count limits alone let a small file ask for
 * hundreds of gigabytes. A camera's EXIF with its MakerNote is a few MiB. */
constexpr uint64_t MAX_EXIF = 64u << 20;

/* The size of one element of a TIFF field type (1–13); 0 for another. */
int type_size(int type) {
  static const int sizes[14] = {0, 1, 1, 2, 4, 8, 1, 1, 2, 4, 8, 4, 8, 4};
  return type >= 1 && type <= 13 ? sizes[type] : 0;
}

void set_error(PixlRawError *err, int32_t code, const char *message) {
  if (!err)
    return;
  err->code = code;
  std::snprintf(err->message, sizeof err->message, "%s", message ? message : "");
}

void set_libraw_error(PixlRawError *err, int code, const char *during) {
  if (!err)
    return;
  err->code = code;
  std::snprintf(err->message, sizeof err->message, "%s: %s", during, LibRaw::strerror(code));
}

void copy_text(char *to, size_t size, const char *from) {
  std::snprintf(to, size, "%s", from ? from : "");
}

/* LibRaw's own buffer stream, counting the bytes asked of it past the end
 * of the file. A loader that runs out of file reads nothing more and carries
 * on: a Panasonic RW2 cut short develops, its missing rows whatever the
 * decoder's buffer last held, and LibRaw counts no data error. */
class CountingStream final : public LibRaw_buffer_datastream {
public:
  CountingStream(const void *data, size_t len) : LibRaw_buffer_datastream(data, len), len_(len) {}

  int read(void *ptr, size_t sz, size_t nmemb) override {
    const INT64 at = tell();
    const uint64_t have = at >= 0 && uint64_t(at) < len_ ? len_ - uint64_t(at) : 0;
    const uint64_t want = uint64_t(sz) * uint64_t(nmemb);
    if (want > have)
      past_end += want - have;
    return LibRaw_buffer_datastream::read(ptr, sz, nmemb);
  }

  int get_char() override {
    if (eof())
      past_end += 1;
    return LibRaw_buffer_datastream::get_char();
  }

  uint64_t past_end = 0;

private:
  uint64_t len_;
};

} // namespace

struct PixlRaw {
  /* Declared before `raw`, so it outlives it: LibRaw reads through it and
   * never deletes a stream it did not open itself. */
  std::unique_ptr<CountingStream> stream;
  LibRaw raw{LIBRAW_OPTIONS_NO_DATAERR_CALLBACK};
  std::vector<Entry> exif;
  /* The value bytes `exif` holds, at most MAX_EXIF. */
  uint64_t exif_bytes = 0;
  std::vector<uint32_t> pattern;
  /* Raised by pixl_raw_cancel from any thread; read by cancel_on_progress. */
  std::atomic<int> cancelled{0};
};

namespace {

/* LibRaw's EXIF callback: keep the entries of IFDs (tag | n << 20, or a
 * Panasonic RW2's IFD0, 0x30000), the Exif IFD (a plain tag) and GPS
 * (0x50000). Kodak (0x20000), Interop (0x40000), Sony SR2 (0x60000), CR3's
 * CMT3 makernote (0x70000) and CTMD (0x80000 | n << 20) are dropped. The
 * datastream is positioned at the value; LibRaw seeks back afterwards. */
void exif_callback(void *context, int tag, int type, int len, unsigned int ord, void *ifp,
                   INT64 base) noexcept {
  try {
    auto *self = static_cast<PixlRaw *>(context);
    if (!self || !ifp || len <= 0 || self->exif.size() >= MAX_ENTRIES)
      return;
    const uint32_t kind = (static_cast<uint32_t>(tag) >> 16) & 0xf;
    if (kind != 0 && kind != 3 && kind != 5)
      return;
    const int unit = type_size(type);
    if (unit <= 0)
      return;
    auto *stream = static_cast<LibRaw_abstract_datastream *>(ifp);
    const INT64 at = stream->tell();
    const INT64 size = stream->size();
    const uint64_t bytes = static_cast<uint64_t>(len) * static_cast<uint64_t>(unit);
    if (at < 0 || size < at || bytes > MAX_VALUE || bytes > static_cast<uint64_t>(size - at) ||
        bytes > MAX_EXIF - self->exif_bytes)
      return;
    Entry entry;
    entry.tag = static_cast<uint32_t>(tag);
    entry.type = static_cast<uint16_t>(type);
    entry.big_endian = ord == 0x4d4d ? 1 : 0;
    entry.count = static_cast<uint32_t>(len);
    entry.offset = at >= base && base >= 0 ? static_cast<uint64_t>(at - base) : 0;
    entry.bytes.resize(static_cast<size_t>(bytes));
    if (bytes > 0 && stream->read(entry.bytes.data(), 1, static_cast<int>(bytes)) !=
                         static_cast<int>(bytes))
      return;
    self->exif.push_back(std::move(entry));
    self->exif_bytes += bytes;
  } catch (...) {
    /* An entry that cannot be kept is skipped; the decode goes on. */
  }
}

/* LibRaw's progress handler: called at the boundaries of its stages (inside
 * unpack, before and after the decoder); a non-zero answer makes LibRaw
 * throw LIBRAW_EXCEPTION_CANCELLED_BY_CALLBACK, which it catches at its own
 * API entry and returns as LIBRAW_CANCELLED_BY_CALLBACK. */
int cancel_on_progress(void *context, enum LibRaw_progress, int, int) noexcept {
  auto *self = static_cast<PixlRaw *>(context);
  return self && self->cancelled.load(std::memory_order_relaxed) != 0 ? 1 : 0;
}

} // namespace

extern "C" int32_t pixl_raw_open(const uint8_t *data, uint64_t len, uint32_t shot_select,
                                 PixlRaw **out, PixlRawError *err) noexcept {
  if (out)
    *out = nullptr;
  if (!data || !out) {
    set_error(err, LIBRAW_IO_ERROR, "no data");
    return LIBRAW_IO_ERROR;
  }
  PixlRaw *self = nullptr;
  try {
    self = new PixlRaw();
    self->raw.set_exifparser_handler(&exif_callback, self);
    self->raw.set_progress_handler(&cancel_on_progress, self);
    self->raw.imgdata.rawparams.shot_select = shot_select;
    self->stream.reset(new CountingStream(data, static_cast<size_t>(len)));
    const int rc = self->raw.open_datastream(self->stream.get());
    if (rc != LIBRAW_SUCCESS) {
      set_libraw_error(err, rc, "open");
      delete self;
      return rc;
    }
    *out = self;
    return LIBRAW_SUCCESS;
  } catch (const std::bad_alloc &) {
    delete self;
    set_error(err, LIBRAW_UNSUFFICIENT_MEMORY, "open: out of memory");
    return LIBRAW_UNSUFFICIENT_MEMORY;
  } catch (...) {
    delete self;
    set_error(err, PIXL_RAW_EXCEPTION, "open: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" int32_t pixl_raw_info(const PixlRaw *self_c, PixlRawInfo *out,
                                 PixlRawError *err) noexcept {
  if (!self_c || !out) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "info: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  try {
    /* Some of LibRaw's accessors are not const. */
    auto *self = const_cast<PixlRaw *>(self_c);
    LibRaw &lr = self->raw;
    const libraw_data_t &d = lr.imgdata;
    std::memset(out, 0, sizeof *out);

    out->raw_width = d.sizes.raw_width;
    out->raw_height = d.sizes.raw_height;
    out->width = d.sizes.width;
    out->height = d.sizes.height;
    out->top_margin = d.sizes.top_margin;
    out->left_margin = d.sizes.left_margin;
    out->inset_crop[0] = d.sizes.raw_inset_crops[0].cleft;
    out->inset_crop[1] = d.sizes.raw_inset_crops[0].ctop;
    out->inset_crop[2] = d.sizes.raw_inset_crops[0].cwidth;
    out->inset_crop[3] = d.sizes.raw_inset_crops[0].cheight;
    out->flip = d.sizes.flip;

    out->filters = d.idata.filters;
    out->colors = d.idata.colors;
    copy_text(out->cdesc, sizeof out->cdesc, d.idata.cdesc);
    for (int r = 0; r < 6; r++)
      for (int c = 0; c < 6; c++)
        out->xtrans[r * 6 + c] = static_cast<int8_t>(d.idata.xtrans[r][c]);

    out->black = d.color.black;
    for (int c = 0; c < 4; c++)
      out->cblack[c] = d.color.cblack[c];
    out->pattern_rows = d.color.cblack[4];
    out->pattern_cols = d.color.cblack[5];
    out->maximum = d.color.maximum;
    for (int c = 0; c < 4; c++)
      out->linear_max[c] = d.color.linear_max[c];
    out->raw_bps = d.color.raw_bps;

    for (int c = 0; c < 4; c++)
      out->cam_mul[c] = d.color.cam_mul[c];
    for (int r = 0; r < 4; r++)
      for (int c = 0; c < 3; c++)
        out->cam_xyz[r][c] = d.color.cam_xyz[r][c];
    out->dng_version = d.idata.dng_version;
    for (int i = 0; i < 2; i++) {
      const libraw_dng_color_t &dc = d.color.dng_color[i];
      out->dng_parsed[i] = dc.parsedfields;
      out->dng_illuminant[i] = dc.illuminant;
      for (int r = 0; r < 4; r++) {
        for (int c = 0; c < 3; c++)
          out->dng_colormatrix[i][r][c] = dc.colormatrix[r][c];
        for (int c = 0; c < 4; c++)
          out->dng_calibration[i][r][c] = dc.calibration[r][c];
      }
    }
    for (int c = 0; c < 4; c++) {
      out->dng_analogbalance[c] = d.color.dng_levels.analogbalance[c];
      out->dng_asshotneutral[c] = d.color.dng_levels.asshotneutral[c];
    }
    out->dng_levels_parsed = d.color.dng_levels.parsedfields;

    copy_text(out->make, sizeof out->make, d.idata.make);
    copy_text(out->model, sizeof out->model, d.idata.model);
    copy_text(out->normalized_make, sizeof out->normalized_make, d.idata.normalized_make);
    copy_text(out->normalized_model, sizeof out->normalized_model, d.idata.normalized_model);
    copy_text(out->lens_make, sizeof out->lens_make, d.lens.LensMake);
    copy_text(out->lens, sizeof out->lens, d.lens.Lens);
    out->iso_speed = d.other.iso_speed;
    out->shutter = d.other.shutter;
    out->aperture = d.other.aperture;
    out->focal_len = d.other.focal_len;
    out->focal_35mm = d.lens.FocalLengthIn35mmFormat;
    out->timestamp = static_cast<int64_t>(d.other.timestamp);

    out->raw_count = d.idata.raw_count;
    out->is_foveon = d.idata.is_foveon;
    out->fuji_width = lr.is_fuji_rotated();
    out->as_shot_wb_applied = d.color.as_shot_wb_applied;
    out->phase_one_format = d.color.phase_one_data.format;
    libraw_decoder_info_t info{};
    if (lr.get_decoder_info(&info) == LIBRAW_SUCCESS)
      out->decoder_flags = info.decoder_flags;
    out->is_floating_point = lr.is_floating_point();
    /* A decoder that meets corrupt data mostly counts it and carries on
     * (LibRaw::derror); the count is the only signal. With
     * LIBRAW_OPTIONS_NO_DATAERR_CALLBACK nothing is printed. */
    out->data_errors = lr.error_count();
    out->thumb_count = static_cast<uint32_t>(std::max(0, d.thumbs_list.thumbcount));
    return LIBRAW_SUCCESS;
  } catch (...) {
    set_error(err, PIXL_RAW_EXCEPTION, "info: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" int32_t pixl_raw_black_pattern(const PixlRaw *self_c, const uint32_t **values,
                                          uint64_t *count, PixlRawError *err) noexcept {
  if (!self_c || !values || !count) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "black pattern: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  try {
    auto *self = const_cast<PixlRaw *>(self_c);
    const libraw_colordata_t &color = self->raw.imgdata.color;
    const uint64_t rows = color.cblack[4], cols = color.cblack[5];
    const uint64_t n = rows * cols;
    if (n > LIBRAW_CBLACK_SIZE - 6) {
      set_error(err, LIBRAW_DATA_ERROR, "black pattern: larger than LibRaw's table");
      return LIBRAW_DATA_ERROR;
    }
    self->pattern.assign(color.cblack + 6, color.cblack + 6 + n);
    *values = self->pattern.data();
    *count = n;
    return LIBRAW_SUCCESS;
  } catch (...) {
    set_error(err, PIXL_RAW_EXCEPTION, "black pattern: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" int32_t pixl_raw_unpack(PixlRaw *self, PixlRawError *err) noexcept {
  if (!self) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "unpack: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  try {
    self->stream->past_end = 0;
    const int rc = self->raw.unpack();
    if (rc != LIBRAW_SUCCESS) {
      set_libraw_error(err, rc, "unpack");
      return rc;
    }
    if (self->stream->past_end > PAST_END_ALLOWED) {
      if (err) {
        err->code = PIXL_RAW_TRUNCATED;
        std::snprintf(err->message, sizeof err->message,
                      "unpack: the file ends before its image data does (the decoder asked "
                      "for %" PRIu64 " bytes past its end)",
                      self->stream->past_end);
      }
      return PIXL_RAW_TRUNCATED;
    }
    return LIBRAW_SUCCESS;
  } catch (const std::bad_alloc &) {
    set_error(err, LIBRAW_UNSUFFICIENT_MEMORY, "unpack: out of memory");
    return LIBRAW_UNSUFFICIENT_MEMORY;
  } catch (...) {
    set_error(err, PIXL_RAW_EXCEPTION, "unpack: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" int32_t pixl_raw_mosaic(const PixlRaw *self, PixlRawMosaic *out,
                                   PixlRawError *err) noexcept {
  if (!self || !out) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "mosaic: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  try {
    const libraw_rawdata_t &rd = self->raw.imgdata.rawdata;
    const libraw_image_sizes_t &s = self->raw.imgdata.sizes;
    std::memset(out, 0, sizeof *out);
    out->width = s.raw_width;
    out->height = s.raw_height;
    if (rd.raw_image) {
      out->data = rd.raw_image;
      out->samples = 1;
      out->stride = s.raw_pitch / 2;
    } else if (rd.color3_image) {
      out->data = &rd.color3_image[0][0];
      out->samples = 3;
      out->stride = s.raw_pitch / 2;
    } else if (rd.color4_image) {
      out->data = &rd.color4_image[0][0];
      out->samples = 4;
      out->stride = s.raw_pitch / 2;
    } else {
      set_error(err, LIBRAW_OUT_OF_ORDER_CALL,
                "mosaic: nothing unpacked as integers (a float frame, or unpack not called)");
      return LIBRAW_OUT_OF_ORDER_CALL;
    }
    return LIBRAW_SUCCESS;
  } catch (...) {
    set_error(err, PIXL_RAW_EXCEPTION, "mosaic: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" uint64_t pixl_raw_exif_count(const PixlRaw *self) noexcept {
  return self ? self->exif.size() : 0;
}

extern "C" int32_t pixl_raw_exif_entry(const PixlRaw *self, uint64_t index,
                                       PixlRawExifEntry *out) noexcept {
  if (!self || !out || index >= self->exif.size())
    return LIBRAW_REQUEST_FOR_NONEXISTENT_IMAGE;
  const Entry &e = self->exif[static_cast<size_t>(index)];
  out->tag = e.tag;
  out->type = e.type;
  out->big_endian = e.big_endian;
  out->count = e.count;
  out->bytes = e.bytes.data();
  out->len = e.bytes.size();
  out->offset = e.offset;
  return LIBRAW_SUCCESS;
}

extern "C" int32_t pixl_raw_thumb_info(const PixlRaw *self, uint32_t index, PixlRawThumbInfo *out,
                                       PixlRawError *err) noexcept {
  if (!self || !out) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "thumbnail: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  const libraw_thumbnail_list_t &list = self->raw.imgdata.thumbs_list;
  if (static_cast<int64_t>(index) >= list.thumbcount || index >= LIBRAW_THUMBNAIL_MAXCOUNT) {
    set_error(err, LIBRAW_REQUEST_FOR_NONEXISTENT_THUMBNAIL, "thumbnail: no such preview");
    return LIBRAW_REQUEST_FOR_NONEXISTENT_THUMBNAIL;
  }
  const libraw_thumbnail_item_t &t = list.thumblist[index];
  out->format = t.tformat;
  out->width = t.twidth;
  out->height = t.theight;
  out->flip = t.tflip;
  out->length = t.tlength;
  out->offset = static_cast<int64_t>(t.toffset);
  return LIBRAW_SUCCESS;
}

extern "C" int32_t pixl_raw_thumb(PixlRaw *self, uint32_t index, PixlRawThumb *out,
                                  PixlRawError *err) noexcept {
  if (!self || !out) {
    set_error(err, LIBRAW_OUT_OF_ORDER_CALL, "thumbnail: no handle");
    return LIBRAW_OUT_OF_ORDER_CALL;
  }
  try {
    std::memset(out, 0, sizeof *out);
    const int rc = self->raw.unpack_thumb_ex(static_cast<int>(index));
    if (rc != LIBRAW_SUCCESS) {
      set_libraw_error(err, rc, "thumbnail");
      return rc;
    }
    const libraw_thumbnail_t &t = self->raw.imgdata.thumbnail;
    out->format = t.tformat;
    out->width = t.twidth;
    out->height = t.theight;
    out->colors = t.tcolors;
    out->data = reinterpret_cast<const uint8_t *>(t.thumb);
    out->len = t.tlength;
    return LIBRAW_SUCCESS;
  } catch (const std::bad_alloc &) {
    set_error(err, LIBRAW_UNSUFFICIENT_MEMORY, "thumbnail: out of memory");
    return LIBRAW_UNSUFFICIENT_MEMORY;
  } catch (...) {
    set_error(err, PIXL_RAW_EXCEPTION, "thumbnail: LibRaw threw an exception");
    return PIXL_RAW_EXCEPTION;
  }
}

extern "C" void pixl_raw_cancel(PixlRaw *self) noexcept {
  if (!self)
    return;
  try {
    /* Both are atomic: the shim's flag, which the progress handler reads at
     * unpack's stage boundaries, and LibRaw's own (setCancelFlag), which
     * its decoders read between rows (checkCancel). Safe while another
     * thread is inside pixl_raw_unpack on this handle. */
    self->cancelled.store(1, std::memory_order_relaxed);
    self->raw.setCancelFlag();
  } catch (...) {
  }
}

extern "C" void pixl_raw_close(PixlRaw *self) noexcept {
  try {
    delete self;
  } catch (...) {
  }
}
