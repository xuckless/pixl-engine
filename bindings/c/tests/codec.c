// A decoder and an encoder plugged into PIXL from C: NV12 frames come in
// through callbacks, P010 frames and 16-bit sound go out. Built and run by
// tests/run.sh. Exits 0 when every value is the one worked out below.
#include "../include/pixl.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { W = 6, H = 4, STRIDE = 16 };

typedef struct Decoder {
    uint8_t memory[STRIDE * (H + H / 2)];
    int asked, done, released;
} Decoder;

static void check(bool ok, const char *what) {
    if (!ok) {
        fprintf(stderr, "failed: %s\n", what);
        exit(1);
    }
}

// The frame at n seconds is grey, luma 50 + n; past 2 s there is none.
static bool frame(void *user, int64_t ticks, uint32_t timescale, PixlFrameMemory *out,
                  char *error, size_t error_len) {
    Decoder *d = user;
    int64_t n = ticks / timescale;
    d->asked++;
    if (n > 2) {
        snprintf(error, error_len, "the decoder has no frame %d", (int)n);
        return false;
    }
    memset(d->memory, 0xEE, sizeof d->memory); // padding, never read
    for (int y = 0; y < H; y++) memset(d->memory + y * STRIDE, 50 + (int)n, W);
    for (int y = 0; y < H / 2; y++) memset(d->memory + (H + y) * STRIDE, 128, W);
    out->planes[0] = d->memory;
    out->planes[1] = d->memory + H * STRIDE;
    out->strides[0] = out->strides[1] = STRIDE;
    out->held = d;
    return true;
}

static void done(void *user, PixlFrameMemory *frame) {
    check(frame->held == user, "done is handed the frame's own pointer");
    ((Decoder *)user)->done++;
}

static void release(void *user) { ((Decoder *)user)->released++; }

static PixlReply *call(const char *name, const char *request, const PixlNamed *objects, size_t n) {
    return pixl_call(name, (const uint8_t *)request, strlen(request), objects, n);
}

static bool says(const PixlReply *reply, const char *text) {
    size_t len;
    const uint8_t *json = pixl_reply_json(reply, &len);
    char *copy = calloc(len + 1, 1);
    memcpy(copy, json, len);
    bool found = strstr(copy, text) != NULL;
    if (!found) fprintf(stderr, "%s\n", copy);
    free(copy);
    return found;
}

// The reply's first object, the reply freed.
static PixlObject *first(PixlReply *reply, const char *what) {
    if (!pixl_reply_ok(reply)) says(reply, "\001");
    check(pixl_reply_ok(reply), what);
    PixlObject *object = pixl_reply_object(reply, 0);
    pixl_reply_free(reply);
    check(object != NULL, what);
    return object;
}

#define LIMITED_709(planes, sample)                                                     \
    "{\"Yuv\":{\"planes\":" planes ",\"sample\":" sample                                \
    ",\"range\":\"Limited\",\"matrix\":\"Bt709\",\"alpha\":\"None\"}}"
#define QUARTER "{\"CbCr\":{\"chroma\":{\"Yuv420\":{\"siting\":\"Left\"}}}}"

static const char SPEC[] =
    "{\"width\":6,\"height\":4,\"layout\":" LIMITED_709(QUARTER, "\"U8\"")
    ",\"fields\":\"Progressive\",\"colour\":{\"Space\":{\"space\":\"Rec709\"}},"
    "\"duration\":{\"ticks\":9,\"timescale\":1}}";

static const char GRAPH[] =
    "{\"graph\":{\"nodes\":["
    "{\"uid\":\"00000000000000000000000000000001\",\"name\":\"clip\",\"kind\":{\"FrameSourceRead\":{\"key\":\"clip\"}},\"curves\":[],\"inputs\":[]},"
    "{\"uid\":\"00000000000000000000000000000002\",\"name\":\"out\",\"kind\":{\"EncodeFrame\":{\"layout\":"
    LIMITED_709(QUARTER, "{\"High\":{\"bits\":10}}")
    ",\"signal\":{\"Sdr\":{\"space\":\"Rec709\",\"intent\":\"RelativeColorimetric\","
    "\"black_point_compensation\":false,\"gamut\":\"Clip\"}},\"dither\":\"None\"}},"
    "\"curves\":[],\"inputs\":[{\"port\":\"image\",\"from\":\"00000000000000000000000000000001\"}]}],"
    "\"outputs\":[{\"name\":\"frame\",\"from\":\"00000000000000000000000000000002\"}]}}";

static PixlReply *render(const PixlObject *graph, const PixlObject *source, int second) {
    char request[320];
    snprintf(request, sizeof request,
             "{\"outputs\":[\"frame\"],\"at\":{\"ticks\":%d,\"timescale\":1},\"span\":\"Instant\","
             "\"roi\":null,\"scale\":{\"num\":1,\"den\":1},\"threads\":{\"Scoped\":2},\"limits\":null,\"placement\":\"Cpu\",\"keep\":[]}",
             second);
    PixlNamed objects[] = {{"graph", graph}, {"frame_sources/clip", source}};
    return call("render", request, objects, 2);
}

int main(void) {
    Decoder decoder = {0};
    PixlFrameSource source = {sizeof source, &decoder, frame, done, release, true};
    PixlObject *frames =
        first(pixl_frame_source(&source, (const uint8_t *)SPEC, strlen(SPEC)), "frame source");
    PixlObject *graph = first(call("graph", GRAPH, NULL, 0), "graph");

    for (int second = 0; second <= 2; second++) {
        PixlObject *out = first(render(graph, frames, second), "render");
        size_t len;
        const uint8_t *p010 = pixl_object_bytes(out, &len);
        // Two bytes a sample, luma and half as much chroma, no padding.
        check(len == 2 * (W * H + W * H / 2), "a P010 frame's bytes");
        for (size_t i = 0; i < len / 2; i++) {
            int code = (p010[2 * i] | p010[2 * i + 1] << 8) >> 6;
            // An 8-bit video code is a quarter of the 10-bit one.
            check(code == (i < W * H ? 4 * (50 + second) : 512), "a P010 sample");
        }
        pixl_object_free(out);
    }
    check(decoder.asked == 3 && decoder.done == 3, "each frame asked for and given back once");

    PixlReply *none = render(graph, frames, 3);
    check(!pixl_reply_ok(none) && says(none, "the decoder has no frame 3"), "the decoder's own error");
    pixl_reply_free(none);

    check(decoder.released == 0, "not released while held");
    pixl_object_free(frames);
    pixl_object_free(graph);
    check(decoder.released == 1, "released once");

    // The struct before `described` is still taken, and reads as false.
    source.size = offsetof(PixlFrameSource, described);
    PixlObject *before =
        first(pixl_frame_source(&source, (const uint8_t *)SPEC, strlen(SPEC)), "the struct before it grew");
    pixl_object_free(before);
    check(decoder.released == 2, "released once more");

    source.size = 1;
    PixlReply *old = pixl_frame_source(&source, (const uint8_t *)SPEC, strlen(SPEC));
    check(!pixl_reply_ok(old) && says(old, "source.size"), "another header's struct");
    pixl_reply_free(old);

    // Sound: 16-bit in, 24-bit out.
    const int16_t pcm[] = {-32768, 16384, 0, -8192};
    PixlObject *samples = pixl_object_from_bytes((const uint8_t *)pcm, sizeof pcm);
    PixlNamed in = {"samples", samples};
    PixlObject *sound = first(
        call("sound_from_pcm",
             "{\"format\":{\"sample\":\"I16\",\"order\":\"Interleaved\"},\"rate\":48000,"
             "\"channels\":2,\"start\":{\"ticks\":0,\"timescale\":1}}", &in, 1),
        "sound in");
    PixlNamed held = {"sound", sound};
    PixlObject *back = first(
        call("pcm_from_sound",
             "{\"format\":{\"sample\":\"I24\",\"order\":\"Interleaved\"},\"dither\":\"None\"}", &held, 1),
        "sound out");
    size_t len;
    const uint8_t *i24 = pixl_object_bytes(back, &len);
    const uint8_t want[] = {0, 0, 0x80, 0, 0, 0x40, 0, 0, 0, 0, 0, 0xE0};
    check(len == sizeof want && memcmp(i24, want, len) == 0, "24-bit sound");
    pixl_object_free(back);
    pixl_object_free(sound);
    pixl_object_free(samples);
    puts("ok");
    return 0;
}
