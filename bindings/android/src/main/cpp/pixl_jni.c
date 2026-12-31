// Java's side of pixl.h: each function of pixl.Native, one for one. It keeps
// nothing. A pointer crosses as a long, and Handle in Kotlin sees that it is
// freed once and never used after; text crosses as UTF-8 bytes, since JNI's own
// strings are not UTF-8.
#include <jni.h>
#include <stdlib.h>

#include "pixl.h"

#define NATIVE(type, name) JNIEXPORT type JNICALL Java_pixl_Native_##name

_Static_assert(sizeof(jbyte) == 1 && sizeof(jfloat) == 4, "Java's numbers are C's");
_Static_assert(sizeof(PixlEvent) == 16 && offsetof(PixlEvent, value) == 8 &&
                   offsetof(PixlEvent, channel) == 12 && offsetof(PixlEvent, key) == 13,
               "PixlEvents in Player.kt writes this layout");

static void *pointer(jlong raw) { return (void *)(uintptr_t)raw; }
static jlong number(const void *p) { return (jlong)(uintptr_t)p; }

static void out_of_memory(JNIEnv *env) {
    jclass e = (*env)->FindClass(env, "java/lang/OutOfMemoryError");
    if (e) (*env)->ThrowNew(env, e, "pixl");
}

// A new Java array of `len` bytes; null with an exception when there is no room.
static jbyteArray bytes(JNIEnv *env, const uint8_t *data, size_t len) {
    if (len > INT32_MAX) {
        out_of_memory(env);
        return NULL;
    }
    jbyteArray made = (*env)->NewByteArray(env, (jsize)len);
    if (made && len) (*env)->SetByteArrayRegion(env, made, 0, (jsize)len, (const jbyte *)data);
    return made;
}

// `names` are the call's own name, then the objects'; `objects` are one fewer.
// 0 with an exception when Java is out of memory.
NATIVE(jlong, call)(JNIEnv *env, jclass self, jobjectArray names, jbyteArray request,
                    jlongArray objects) {
    (void)self;
    jsize count = (*env)->GetArrayLength(env, objects);
    jlong *raws = (*env)->GetLongArrayElements(env, objects, NULL);
    jbyte *body = raws ? (*env)->GetByteArrayElements(env, request, NULL) : NULL;
    char **texts = calloc((size_t)count + 1, sizeof *texts);
    PixlNamed *named = calloc((size_t)count + 1, sizeof *named);
    int ready = raws && body && texts && named;
    for (jsize i = 0; ready && i <= count; i++) {
        jbyteArray text = (jbyteArray)(*env)->GetObjectArrayElement(env, names, i);
        jsize len = (*env)->GetArrayLength(env, text);
        texts[i] = malloc((size_t)len + 1);
        ready = texts[i] != NULL;
        if (ready) {
            (*env)->GetByteArrayRegion(env, text, 0, len, (jbyte *)texts[i]);
            texts[i][len] = 0;
            if (i) named[i - 1] = (PixlNamed){texts[i], pointer(raws[i - 1])};
        }
        (*env)->DeleteLocalRef(env, text);
    }
    PixlReply *reply = NULL;
    if (ready) {
        size_t len = (size_t)(*env)->GetArrayLength(env, request);
        reply = pixl_call(texts[0], (const uint8_t *)body, len, named, (size_t)count);
    } else if (!(*env)->ExceptionCheck(env)) {
        out_of_memory(env);
    }
    for (jsize i = 0; texts && i <= count; i++) free(texts[i]);
    free(texts);
    free(named);
    if (body) (*env)->ReleaseByteArrayElements(env, request, body, JNI_ABORT);
    if (raws) (*env)->ReleaseLongArrayElements(env, objects, raws, JNI_ABORT);
    return number(reply);
}

NATIVE(jboolean, replyOk)(JNIEnv *env, jclass self, jlong reply) {
    (void)env, (void)self;
    return pixl_reply_ok(pointer(reply));
}

NATIVE(jbyteArray, replyJson)(JNIEnv *env, jclass self, jlong reply) {
    (void)self;
    size_t len = 0;
    const uint8_t *json = pixl_reply_json(pointer(reply), &len);
    return bytes(env, json, len);
}

NATIVE(jint, replyCount)(JNIEnv *env, jclass self, jlong reply) {
    (void)env, (void)self;
    return (jint)pixl_reply_count(pointer(reply));
}

NATIVE(jbyteArray, replyName)(JNIEnv *env, jclass self, jlong reply, jint i) {
    (void)self;
    size_t len = 0;
    const uint8_t *name = pixl_reply_name(pointer(reply), (size_t)i, &len);
    return bytes(env, name, len);
}

NATIVE(jlong, replyObject)(JNIEnv *env, jclass self, jlong reply, jint i) {
    (void)env, (void)self;
    return number(pixl_reply_object(pointer(reply), (size_t)i));
}

NATIVE(void, replyFree)(JNIEnv *env, jclass self, jlong reply) {
    (void)env, (void)self;
    pixl_reply_free(pointer(reply));
}

NATIVE(jlong, objectFromBytes)(JNIEnv *env, jclass self, jbyteArray data) {
    (void)self;
    jbyte *held = (*env)->GetByteArrayElements(env, data, NULL);
    if (!held) return 0;
    size_t len = (size_t)(*env)->GetArrayLength(env, data);
    PixlObject *made = pixl_object_from_bytes((const uint8_t *)held, len);
    (*env)->ReleaseByteArrayElements(env, data, held, JNI_ABORT);
    return number(made);
}

NATIVE(jlong, objectFromFloats)(JNIEnv *env, jclass self, jfloatArray data) {
    (void)self;
    jfloat *held = (*env)->GetFloatArrayElements(env, data, NULL);
    if (!held) return 0;
    PixlObject *made = pixl_object_from_floats(held, (size_t)(*env)->GetArrayLength(env, data));
    (*env)->ReleaseFloatArrayElements(env, data, held, JNI_ABORT);
    return number(made);
}

// Bytes held, or -1 for another kind of object.
NATIVE(jlong, objectByteCount)(JNIEnv *env, jclass self, jlong object) {
    (void)env, (void)self;
    size_t len = 0;
    return pixl_object_bytes(pointer(object), &len) ? (jlong)len : -1;
}

NATIVE(jlong, objectFloatCount)(JNIEnv *env, jclass self, jlong object) {
    (void)env, (void)self;
    size_t len = 0;
    return pixl_object_floats(pointer(object), &len) ? (jlong)len : -1;
}

// Whether `count` values from `from` on lie within `held`.
static int within(jlong from, jsize count, size_t held) {
    return from >= 0 && (uint64_t)from <= held && (size_t)count <= held - (size_t)from;
}

// Fills `into` from `from` on. False when the object holds fewer, or is of
// another kind.
NATIVE(jboolean, readBytes)(JNIEnv *env, jclass self, jlong object, jlong from, jbyteArray into) {
    (void)self;
    size_t held = 0;
    const uint8_t *data = pixl_object_bytes(pointer(object), &held);
    jsize count = (*env)->GetArrayLength(env, into);
    if (!data || !within(from, count, held)) return JNI_FALSE;
    (*env)->SetByteArrayRegion(env, into, 0, count, (const jbyte *)data + from);
    return JNI_TRUE;
}

NATIVE(jboolean, readFloats)(JNIEnv *env, jclass self, jlong object, jlong from, jfloatArray into) {
    (void)self;
    size_t held = 0;
    const float *data = pixl_object_floats(pointer(object), &held);
    jsize count = (*env)->GetArrayLength(env, into);
    if (!data || !within(from, count, held)) return JNI_FALSE;
    (*env)->SetFloatArrayRegion(env, into, 0, count, data + from);
    return JNI_TRUE;
}

NATIVE(jboolean, cancel)(JNIEnv *env, jclass self, jlong object) {
    (void)env, (void)self;
    return pixl_cancel(pointer(object));
}

// Writes the steps done and in all to `into`, two longs. False for no token.
NATIVE(jboolean, progress)(JNIEnv *env, jclass self, jlong object, jlongArray into) {
    (void)self;
    uint64_t done = 0, total = 0;
    if (!pixl_progress(pointer(object), &done, &total)) return JNI_FALSE;
    jlong both[2] = {(jlong)done, (jlong)total};
    (*env)->SetLongArrayRegion(env, into, 0, 2, both);
    return JNI_TRUE;
}

NATIVE(void, objectFree)(JNIEnv *env, jclass self, jlong object) {
    (void)env, (void)self;
    pixl_object_free(pointer(object));
}

NATIVE(jlong, programTake)(JNIEnv *env, jclass self, jlong object) {
    (void)env, (void)self;
    return number(pixl_program_take(pointer(object)));
}

NATIVE(void, programFree)(JNIEnv *env, jclass self, jlong program) {
    (void)env, (void)self;
    pixl_program_free(pointer(program));
}

NATIVE(jlong, playerNew)(JNIEnv *env, jclass self, jlong program) {
    (void)env, (void)self;
    return number(pixl_player_new(pointer(program)));
}

NATIVE(void, playerFree)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    pixl_player_free(pointer(player));
}

NATIVE(void, playerPlay)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    pixl_player_play(pointer(player));
}

NATIVE(void, playerStop)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    pixl_player_stop(pointer(player));
}

NATIVE(void, playerSeek)(JNIEnv *env, jclass self, jlong player, jlong at) {
    (void)env, (void)self;
    pixl_player_seek(pointer(player), at);
}

NATIVE(jboolean, playerLoop)(JNIEnv *env, jclass self, jlong player, jlong start, jlong end) {
    (void)env, (void)self;
    return pixl_player_loop(pointer(player), start, end);
}

NATIVE(void, playerClearLoop)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    pixl_player_clear_loop(pointer(player));
}

NATIVE(jlong, playerPosition)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    return pixl_player_position(pointer(player));
}

NATIVE(jlong, playerLatency)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    return (jlong)pixl_player_latency(pointer(player));
}

NATIVE(jint, playerChannels)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    return pixl_player_channels(pointer(player));
}

NATIVE(jlong, playerSwap)(JNIEnv *env, jclass self, jlong player, jlong program, jint fade) {
    (void)env, (void)self;
    return number(pixl_player_swap(pointer(player), pointer(program), (uint32_t)fade));
}

NATIVE(jlong, playerRetired)(JNIEnv *env, jclass self, jlong player) {
    (void)env, (void)self;
    return number(pixl_player_retired(pointer(player)));
}

// Whether the direct `buffer` holds `count` of its elements.
static int holds(JNIEnv *env, jobject buffer, jlong count) {
    return (*env)->GetDirectBufferAddress(env, buffer) &&
           (*env)->GetDirectBufferCapacity(env, buffer) >= count;
}

// The buffers are direct and in the machine's byte order: samples in
// FloatBuffers, events in a ByteBuffer. False, with nothing written, when one is
// not direct or is too small for the frames and events asked for; else as
// pixl_player_process.
NATIVE(jboolean, playerProcess)(JNIEnv *env, jclass self, jlong player, jobject input,
                                jint input_channels, jobject events, jint event_count,
                                jobject output, jint frames) {
    (void)self;
    if (input_channels < 0 || input_channels > UINT16_MAX || event_count < 0 || frames < 0) return JNI_FALSE;
    jlong channels = pixl_player_channels(pointer(player));
    if (!holds(env, output, frames * channels) ||
        !holds(env, events, event_count * (jlong)sizeof(PixlEvent)) ||
        (input && !holds(env, input, (jlong)frames * input_channels))) {
        return JNI_FALSE;
    }
    const float *in = input ? (*env)->GetDirectBufferAddress(env, input) : NULL;
    return pixl_player_process(pointer(player), in, (uint16_t)input_channels,
                               (*env)->GetDirectBufferAddress(env, events), (size_t)event_count,
                               (*env)->GetDirectBufferAddress(env, output), (size_t)frames);
}
