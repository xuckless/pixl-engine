// PIXL's C interface. docs/engine/bindings.md lists the calls and what each
// takes and makes; docs/engine/audio.md says how a player is driven.
//
// Ownership: what a function returns through a non-const pointer is the
// caller's, freed once by the matching _free function (which takes null). A
// const pointer into a reply or an object lives as long as that reply or
// object. No function keeps a pointer past its return.
//
// Threads: any function may be called from any thread. An object may be used by
// several calls at once; a reply, a program and a player by one thread at a
// time.
#ifndef PIXL_H
#define PIXL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct PixlObject PixlObject;
typedef struct PixlReply PixlReply;
typedef struct PixlProgram PixlProgram;
typedef struct PixlPlayer PixlPlayer;

// One object of a call: its name (UTF-8, terminated) and the object.
typedef struct PixlNamed {
    const char *name;
    const PixlObject *object;
} PixlNamed;

// Make call `name` with `request`, JSON of `request_len` bytes, and `count`
// objects. It runs to its end on this thread. Never null.
PixlReply *pixl_call(const char *name, const uint8_t *request, size_t request_len,
                     const PixlNamed *objects, size_t count);

// Whether call `name` takes an object named "cancel"; false for no such call.
bool pixl_call_cancels(const char *name);

// Whether the call was made. If not, the JSON is {code, message, detail}.
bool pixl_reply_ok(const PixlReply *reply);
// The report: *len bytes of UTF-8, not terminated.
const uint8_t *pixl_reply_json(const PixlReply *reply, size_t *len);
size_t pixl_reply_count(const PixlReply *reply);
// Object i's name: *len bytes of UTF-8, not terminated. Null past the last.
const uint8_t *pixl_reply_name(const PixlReply *reply, size_t i, size_t *len);
// A new reference to object i. Null past the last.
PixlObject *pixl_reply_object(const PixlReply *reply, size_t i);
void pixl_reply_free(PixlReply *reply);

// Objects of the caller's own data, copied.
PixlObject *pixl_object_from_bytes(const uint8_t *data, size_t len);
PixlObject *pixl_object_from_floats(const float *data, size_t len);
// The data of a bytes or a floats object; null, with *len 0, for another kind.
const uint8_t *pixl_object_bytes(const PixlObject *object, size_t *len);
const float *pixl_object_floats(const PixlObject *object, size_t *len);
void pixl_object_free(PixlObject *object);

// A cancel token (the call "cancel" makes one): stop the calls that hold it, and
// read the steps they have counted. False for another kind of object.
bool pixl_cancel(const PixlObject *token);
bool pixl_progress(const PixlObject *token, uint64_t *done, uint64_t *total);

// A decoder's frames, for a graph's FrameSourceRead nodes. docs/guide/
// bring-your-own-codec.md names the layouts of the decoders people use.
#define PIXL_MAX_PLANES 4

typedef struct PixlFrameMemory {
    const uint8_t *planes[PIXL_MAX_PLANES];
    size_t strides[PIXL_MAX_PLANES]; // bytes from one row to the next, at least a row
    void *held;                      // the decoder's own, for `done`
} PixlFrameMemory;

typedef struct PixlFrameSource {
    size_t size; // sizeof(PixlFrameSource)
    void *user;  // handed to each function below, never read
    // The frame shown at ticks/timescale seconds: the last one at or before it.
    // True with `out` filled, its memory unchanged until `done`; or false with
    // the reason in `error`, UTF-8 and terminated, at most `error_len` bytes.
    // Asked for in any order, from any thread, and by several at once: a decoder
    // that cannot do that takes a lock. It must not call back into the render.
    bool (*frame)(void *user, int64_t ticks, uint32_t timescale,
                  PixlFrameMemory *out, char *error, size_t error_len);
    // The frame was copied; its memory is the decoder's again. May be null.
    void (*done)(void *user, PixlFrameMemory *frame);
    // Nothing will ask again. Called once, on any thread. May be null.
    void (*release)(void *user);
} PixlFrameSource;

// The reply's object "frame_source": give it to a call as "frame_sources/<key>".
// `spec` is JSON, {"width", "height", "layout", "colour", "duration"}, and holds
// for every frame. When the reply is not ok, `release` has been called, except
// for a null source or one of the wrong size.
PixlReply *pixl_frame_source(const PixlFrameSource *source,
                             const uint8_t *spec, size_t spec_len);

#ifdef __APPLE__
// The id<MTLDevice> a GPU session runs on, borrowed from it. Null for another
// kind of object.
void *pixl_gpu_metal_device(const PixlObject *gpu);
// An id<MTLTexture> of that device as the reply's object "texture", which
// retains it. `spec` is JSON: {"width", "height", "sample": "F16" | "F32"},
// matching an RGBA texture in private or shared storage. No other work on the
// texture may be unfinished while a call uses it.
PixlReply *pixl_texture_from_metal(const PixlObject *gpu, void *texture,
                                   const uint8_t *spec, size_t spec_len);
#endif

// Off the audio thread: the program inside the object "compile_audio" made,
// once. Null when it is gone.
PixlProgram *pixl_program_take(const PixlObject *object);
void pixl_program_free(PixlProgram *program);
// Off the audio thread: a player that takes `program`; stopped, at frame 0.
PixlPlayer *pixl_player_new(PixlProgram *program);
void pixl_player_free(PixlPlayer *player);

// The rest may be called on the audio thread: none allocates, frees, locks or
// waits.
void pixl_player_play(PixlPlayer *player);
void pixl_player_stop(PixlPlayer *player);
void pixl_player_seek(PixlPlayer *player, int64_t at);
// Play start..end over and over once end is reached. False when end is not past
// start.
bool pixl_player_loop(PixlPlayer *player, int64_t start, int64_t end);
void pixl_player_clear_loop(PixlPlayer *player);
int64_t pixl_player_position(const PixlPlayer *player);
size_t pixl_player_latency(const PixlPlayer *player);
uint16_t pixl_player_channels(const PixlPlayer *player);
// Play `program` from the next block, fading over `fade` frames. Null when it
// was taken, else `program` back.
PixlProgram *pixl_player_swap(PixlPlayer *player, PixlProgram *program, uint32_t fade);
// The program the last swap replaced, once faded out, to free on another thread.
PixlProgram *pixl_player_retired(PixlPlayer *player);

typedef enum PixlEventKind {
    PixlEventNoteOn = 0,  // key, value above 0 and at most 1
    PixlEventNoteOff = 1, // key
    PixlEventBend = 2,    // value semitones, finite, for the channel's notes
    PixlEventAllOff = 3,  // the channel's notes released
} PixlEventKind;

typedef struct PixlEvent {
    uint32_t at; // frames into the block
    uint32_t kind;
    float value;
    uint8_t channel;
    uint8_t key;
} PixlEvent;

// The most events one block takes.
#define PIXL_MAX_EVENTS 1024

// The next `frames` frames into `output`, interleaved by the program's channels.
// `input` is `frames` frames of `input_channels`, or null. False, with `output`
// silent, for too many events, one of no known kind, or one whose value is out
// of its kind's range (above).
bool pixl_player_process(PixlPlayer *player, const float *input, uint16_t input_channels,
                         const PixlEvent *events, size_t event_count,
                         float *output, size_t frames);

#ifdef __cplusplus
}
#endif

#endif
