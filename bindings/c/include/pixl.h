// PIXL's C interface. docs/engine/bindings.md lists the calls and what each
// takes and makes; docs/engine/audio.md says how a player is driven.
//
// The ABI: PIXL_ABI_VERSION numbers it, and ../pixl.abi.json describes it.
// Within 0.x a release that removes or changes a declaration, a call of
// pixl_call, or an object name a call takes or makes raises the number; adding
// does not. From 1.0 those are never removed or changed. A struct whose first
// field is `size` may grow at its end without a new number: the caller sets
// `size` to its own sizeof, and a library accepts every size the struct has had.
//
// Ownership: what a function returns through a non-const pointer is the
// caller's, freed once by the matching _free function (which takes null). A
// const pointer into a reply or an object lives as long as that reply or
// object. No function keeps a pointer past its return.
//
// Threads: any function may be called from any thread. An object may be used by
// several calls at once; a reply, a program and a player by one thread at a
// time.
//
// Lengths are in bytes unless stated; strings given as `const char *` are UTF-8
// and terminated.
#ifndef PIXL_H
#define PIXL_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// The ABI this header describes. pixl_abi_version is the one the linked library
// was built as: a caller refuses a library whose number is not this one.
#define PIXL_ABI_VERSION 1
uint32_t pixl_abi_version(void);
// The library's release, such as "0.24.0". Static: never freed.
const char *pixl_version(void);

// One reference to what crosses beside the JSON: bytes, floats, a graph, a
// session and so on. Freed by pixl_object_free.
typedef struct PixlObject PixlObject;
// A call's answer. Freed by pixl_reply_free.
typedef struct PixlReply PixlReply;
// A compiled sound program, held by the caller or by one player.
typedef struct PixlProgram PixlProgram;
// Plays programs block by block. Freed by pixl_player_free.
typedef struct PixlPlayer PixlPlayer;

// One object of a call: its name (UTF-8, terminated) and the object.
typedef struct PixlNamed {
    const char *name;
    const PixlObject *object;
} PixlNamed;

// Make call `name` with `request`, JSON of `request_len` bytes, and the `count`
// entries of `objects` (which may be null when `count` is 0). It runs to its end
// on this thread. The objects stay the caller's. Never null: a refusal, of a null
// name or object too, is a reply that is not ok.
PixlReply *pixl_call(const char *name, const uint8_t *request, size_t request_len,
                     const PixlNamed *objects, size_t count);

// Whether call `name` takes an object named "cancel"; false for no such call or
// a null name.
bool pixl_call_cancels(const char *name);

// Whether the call was made. If not, the JSON is {code, message, detail}. False
// for a null reply.
bool pixl_reply_ok(const PixlReply *reply);
// The report: *len bytes of UTF-8, not terminated, the reply's. Null with *len 0
// for a null reply. `len` is never null, here and below.
const uint8_t *pixl_reply_json(const PixlReply *reply, size_t *len);
// How many objects the call made; 0 for a null reply.
size_t pixl_reply_count(const PixlReply *reply);
// Object i's name, the reply's: *len bytes of UTF-8, not terminated. Null, with
// *len 0, past the last.
const uint8_t *pixl_reply_name(const PixlReply *reply, size_t i, size_t *len);
// A new reference to object i, the caller's: it outlives the reply. Null past
// the last.
PixlObject *pixl_reply_object(const PixlReply *reply, size_t i);
// Free the reply and what was borrowed from it. Null does nothing.
void pixl_reply_free(PixlReply *reply);

// New objects of the caller's own data: `len` bytes, or `len` floats (a count,
// not bytes), copied. Null `data` makes an empty one. Never null.
PixlObject *pixl_object_from_bytes(const uint8_t *data, size_t len);
PixlObject *pixl_object_from_floats(const float *data, size_t len);
// The data of a bytes object (*len bytes) or of a floats object (*len floats),
// living as long as the object. Null, with *len 0, for another kind or null.
const uint8_t *pixl_object_bytes(const PixlObject *object, size_t *len);
const float *pixl_object_floats(const PixlObject *object, size_t *len);
// Let go of this reference; a call that holds the object finishes with it. Null
// does nothing.
void pixl_object_free(PixlObject *object);

// Ask the calls that hold the cancel token (the call "cancel" makes one) to
// stop: from any thread, while they run. False for another kind or null.
bool pixl_cancel(const PixlObject *token);
// The steps those calls have counted into *done, of how many into *total. False,
// with nothing written, for another kind or null.
bool pixl_progress(const PixlObject *token, uint64_t *done, uint64_t *total);

// A decoder's frames, for a graph's FrameSourceRead nodes. docs/guide/
// bring-your-own-codec.md names the layouts of the decoders people use.

// The planes a frame holds, at most.
#define PIXL_MAX_PLANES 4

// One decoded frame in the decoder's memory. A layout of fewer planes leaves the
// rest unread.
typedef struct PixlFrameMemory {
    const uint8_t *planes[PIXL_MAX_PLANES];
    size_t strides[PIXL_MAX_PLANES]; // bytes from one row to the next, at least a row
    void *held;                      // the decoder's own, for `done`
} PixlFrameMemory;

// A decoder. The library copies the struct; `user` stays the caller's until
// `release`.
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
    // True: every frame is as the spec states it, so the render need not ask
    // for one before it knows that (a clip under an opaque one is not
    // decoded). A `size` that ends before this field says false.
    bool described;
} PixlFrameSource;

// The reply's object "frame_source": give it to a call as "frame_sources/<key>".
// `spec` is JSON, {"width", "height", "layout", "fields", "colour",
// "duration"}, and holds for every frame. When the reply is not ok, `release` has been called, except
// for a null source or one of the wrong size. Any thread may call it.
PixlReply *pixl_frame_source(const PixlFrameSource *source,
                             const uint8_t *spec, size_t spec_len);

#ifdef __APPLE__
// The id<MTLDevice> a GPU session runs on, borrowed: it lives as long as the
// session. Null for another kind of object or null.
void *pixl_gpu_metal_device(const PixlObject *gpu);
// An id<MTLTexture> of that device as the reply's object "texture", which
// retains it. `spec` is JSON: {"width", "height", "sample": "F16" | "F32"},
// matching an RGBA texture in private or shared storage. No other work on the
// texture may be unfinished while a call uses it. Never null: a refusal is a
// reply that is not ok.
PixlReply *pixl_texture_from_metal(const PixlObject *gpu, void *texture,
                                   const uint8_t *spec, size_t spec_len);
// A GPU session on the host's own id<MTLDevice> and id<MTLCommandQueue>, both
// retained: the reply's object "gpu", with the report of the call "gpu". PIXL
// sets nothing on them. The host promises that both are live objects of those
// protocols. Never null: a refusal, of another device's queue or of a limit
// below WebGPU's default too, is a reply that is not ok.
PixlReply *pixl_gpu_from_metal(void *device, void *queue);
#endif

// The call "gpu" with `spec`, its GpuSpec as JSON, begun from the bytes of the
// object "compiled" that "gpu_compiled" answered on an earlier launch; the
// report's "compiled_used" says whether they were taken (another card, driver or
// PIXL version's are not, which is no refusal). The host promises that the bytes
// are those, unchanged: the graphics driver takes them as compiled code, so keep
// them where nothing untrusted can write. Never null: a refusal, of bytes cut
// short or changed too, is a reply that is not ok.
PixlReply *pixl_gpu_from_compiled(const uint8_t *spec, size_t spec_len,
                                  const uint8_t *compiled, size_t compiled_len);

// A Vulkan device of the host's.
typedef struct PixlVulkanDevice {
    size_t size;              // sizeof(PixlVulkanDevice)
    void *instance;           // VkInstance
    uint32_t api_version;     // the apiVersion the instance was made with
    void *physical_device;    // VkPhysicalDevice
    void *device;             // VkDevice
    void *queue;              // VkQueue, the one the family and index name
    uint32_t queue_family;    // a family with graphics and compute
    uint32_t queue_index;
    // The extensions enabled on the instance and on the device, each a
    // terminated string.
    const char *const *instance_extensions;
    size_t instance_extension_count;
    const char *const *device_extensions;
    size_t device_extension_count;
} PixlVulkanDevice;

// A GPU session on the host's Vulkan device: the reply's object "gpu", with
// the report of the call "gpu". Nothing of the host's is destroyed when the
// session goes. The host promises:
// - the handles are live, of one another as stated, and stay so until the
//   session and every object made on it are freed;
// - the extension lists, family and index are what the instance and device
//   were made with;
// - the device was made with each of these features the physical device has:
//   robustBufferAccess, independentBlend, sampleRateShading, imageCubeArray,
//   samplerAnisotropy, depthBiasClamp, fragmentStoresAndAtomics,
//   multiDrawIndirect, timelineSemaphore, robustImageAccess,
//   shaderZeroInitializeWorkgroupMemory and, with VK_EXT_robustness2,
//   robustBufferAccess2 and robustImageAccess2. PIXL's shaders leave out the
//   checks these make;
// - nothing else uses the queue while a call of PIXL's runs on the session.
// Never null: a refusal, naming a missing extension or limit, is a reply that
// is not ok. In a build without Vulkan it is refused by "gpu.backend".
PixlReply *pixl_gpu_from_vulkan(const PixlVulkanDevice *host);

// Off the audio thread: the program inside the object "compile_audio" made,
// taken out once and then the caller's. Null for another kind or null, when it
// was taken, or while a call has it.
PixlProgram *pixl_program_take(const PixlObject *object);
// Off the audio thread: free a program no player holds. Null does nothing.
void pixl_program_free(PixlProgram *program);
// Off the audio thread: a player, stopped, at frame 0. It takes `program`, which
// is not used or freed after. Null for a null program.
PixlPlayer *pixl_player_new(PixlProgram *program);
// Off the audio thread, once that thread no longer uses it: free the player and
// the programs it holds. Null does nothing.
void pixl_player_free(PixlPlayer *player);

// The rest may be called on the audio thread: none allocates, frees, locks or
// waits. One thread uses a player at a time. A null player is ignored, or
// answered with 0 or false. A frame is one sample for each channel; positions
// are frames of the timeline at the program's rate.

// Run the timeline from the current position.
void pixl_player_play(PixlPlayer *player);
// Hold the timeline: its notes are released; live ones and tails go on.
void pixl_player_stop(PixlPlayer *player);
// Move to frame `at`. A note that started before it is not heard.
void pixl_player_seek(PixlPlayer *player, int64_t at);
// Play start..end over and over once end is reached. False when end is not past
// start.
bool pixl_player_loop(PixlPlayer *player, int64_t start, int64_t end);
// Run on past the loop's end.
void pixl_player_clear_loop(PixlPlayer *player);
// The frame the next block starts at.
int64_t pixl_player_position(const PixlPlayer *player);
// Frames the sound comes out late by.
size_t pixl_player_latency(const PixlPlayer *player);
// The program's channels, which `output` of pixl_player_process has.
uint16_t pixl_player_channels(const PixlPlayer *player);
// Play `program` from the next block, fading over `fade` frames by a line;
// units of the same id keep their state. Null when it was taken (and for a null program,
// which does nothing). `program` itself, still the caller's, when the player is
// null, the last swap still fades or was not collected, or the rate or the
// channels differ.
PixlProgram *pixl_player_swap(PixlPlayer *player, PixlProgram *program, uint32_t fade);
// pixl_player_swap, fading by quarter sines: the two gains' squares add to 1,
// which keeps the power of unrelated sounds.
PixlProgram *pixl_player_swap_equal_power(PixlPlayer *player, PixlProgram *program, uint32_t fade);
// The program the last swap replaced, once faded out, now the caller's to free
// on another thread; null until then.
PixlProgram *pixl_player_retired(PixlPlayer *player);

// What an event is, and what of PixlEvent it reads besides `at` and `channel`.
typedef enum PixlEventKind {
    PixlEventNoteOn = 0,  // key, value above 0 and at most 1
    PixlEventNoteOff = 1, // key
    PixlEventBend = 2,    // value semitones, finite, for the channel's notes
    PixlEventAllOff = 3,  // the channel's notes released
} PixlEventKind;

// Something a key or a controller did.
typedef struct PixlEvent {
    uint32_t at;   // frames into the block; one past its end is not played
    uint32_t kind; // a PixlEventKind
    float value;
    uint8_t channel;
    uint8_t key; // a MIDI key, 0..127; 69 is A at 440 Hz
} PixlEvent;

// The most events one block takes.
#define PIXL_MAX_EVENTS 1024

// The next `frames` frames into `output`, interleaved by the program's channels.
// `output` is `frames` times the program's channels floats, written; `input` is
// `frames` frames of `input_channels`, or null; `events` holds `event_count`.
// Nothing is kept. False, with `output` silent, for too many events, one of no
// known kind, or one whose value is out of its kind's range (above); false, with
// nothing written, for a null player or output.
bool pixl_player_process(PixlPlayer *player, const float *input, uint16_t input_channels,
                         const PixlEvent *events, size_t event_count,
                         float *output, size_t frames);

#ifdef __cplusplus
}
#endif

#endif
