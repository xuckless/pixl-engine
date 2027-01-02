// Node's side of pixl.h, for ../index.js alone. An object, a program and a
// player cross as tagged externals, each freed once by its finaliser; a reply
// is read and freed where it arrives. Bytes and floats cross as copies.
#define _GNU_SOURCE
#define NAPI_VERSION 9
#include <node_api.h>
#include <uv.h>

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "pixl.h"

// Older libraries have no version to ask for.
extern uint32_t pixl_abi_version(void) __attribute__((weak));
extern const char *pixl_version(void) __attribute__((weak));

// A failed Node-API call leaves an exception pending and returns null.
static napi_value failed(napi_env env) {
    const napi_extended_error_info *info = NULL;
    napi_get_last_error_info(env, &info);
    const char *why = info && info->error_message ? info->error_message : "a Node-API call failed";
    bool pending = false;
    napi_is_exception_pending(env, &pending);
    if (!pending) napi_throw_error(env, NULL, why);
    return NULL;
}

#define CHECK(env, made)                        \
    do {                                        \
        if ((made) != napi_ok) return failed(env); \
    } while (0)

static napi_value refuse(napi_env env, const char *why) {
    napi_throw_type_error(env, NULL, why);
    return NULL;
}

static bool arguments(napi_env env, napi_callback_info info, size_t count, napi_value *argv,
                      void **data) {
    if (napi_get_cb_info(env, info, &count, argv, NULL, data) == napi_ok) return true;
    failed(env);
    return false;
}

static napi_value boolean(napi_env env, bool value) {
    napi_value made;
    CHECK(env, napi_get_boolean(env, value, &made));
    return made;
}

static napi_value null(napi_env env) {
    napi_value made;
    CHECK(env, napi_get_null(env, &made));
    return made;
}

static bool set_number(napi_env env, napi_value object, const char *key, double value) {
    napi_value made;
    return napi_create_double(env, value, &made) == napi_ok &&
           napi_set_named_property(env, object, key, made) == napi_ok;
}

// ── Handles ────────────────────────────────────────────────────────────────

typedef enum Kind { OBJECT, PROGRAM, PLAYER } Kind;

// What an external holds. A program's pointer is null once a player took it.
typedef struct Held {
    Kind kind;
    void *pointer;
} Held;

static const napi_type_tag HELD = {0x7069786c2d6e6f64, 0x9b1f4a0c6d2e8537};

static void let_go(Kind kind, void *pointer) {
    switch (kind) {
    case OBJECT: pixl_object_free(pointer); break;
    case PROGRAM: pixl_program_free(pointer); break;
    case PLAYER: pixl_player_free(pointer); break;
    }
}

static void finalise(napi_env env, void *data, void *hint) {
    (void)env, (void)hint;
    Held *held = data;
    let_go(held->kind, held->pointer);
    free(held);
}

// `pointer` as an external that owns it; freed here when that cannot be made.
static napi_value hold(napi_env env, Kind kind, void *pointer) {
    Held *held = malloc(sizeof *held);
    if (!held) {
        let_go(kind, pointer);
        return refuse(env, "out of memory");
    }
    *held = (Held){kind, pointer};
    napi_value made;
    if (napi_create_external(env, held, finalise, NULL, &made) != napi_ok) {
        finalise(env, held, NULL);
        return failed(env);
    }
    CHECK(env, napi_type_tag_object(env, made, &HELD));
    return made;
}

// The handle of `kind` in `value`; null with a TypeError for anything else.
static Held *held_in(napi_env env, napi_value value, Kind kind) {
    napi_valuetype type;
    bool tagged = false;
    void *data = NULL;
    if (napi_typeof(env, value, &type) == napi_ok && type == napi_external &&
        napi_check_object_type_tag(env, value, &HELD, &tagged) == napi_ok && tagged &&
        napi_get_value_external(env, value, &data) == napi_ok && ((Held *)data)->kind == kind) {
        return data;
    }
    refuse(env, "not the handle this takes");
    return NULL;
}

// ── Replies ────────────────────────────────────────────────────────────────

// {ok, json, objects}.
static napi_value read_reply(napi_env env, const PixlReply *reply) {
    napi_value made, json, objects;
    size_t len = 0;
    const uint8_t *text = pixl_reply_json(reply, &len);
    CHECK(env, napi_create_object(env, &made));
    CHECK(env, napi_create_object(env, &objects));
    CHECK(env, napi_create_string_utf8(env, (const char *)text, len, &json));
    CHECK(env, napi_set_named_property(env, made, "ok", boolean(env, pixl_reply_ok(reply))));
    CHECK(env, napi_set_named_property(env, made, "json", json));
    CHECK(env, napi_set_named_property(env, made, "objects", objects));
    for (size_t i = 0; i < pixl_reply_count(reply); i++) {
        const uint8_t *name = pixl_reply_name(reply, i, &len);
        napi_value key;
        CHECK(env, napi_create_string_utf8(env, (const char *)name, len, &key));
        napi_value object = hold(env, OBJECT, pixl_reply_object(reply, i));
        if (!object) return NULL;
        CHECK(env, napi_set_property(env, objects, key, object));
    }
    return made;
}

static napi_value take_reply(napi_env env, PixlReply *reply) {
    napi_value made = read_reply(env, reply);
    pixl_reply_free(reply);
    return made;
}

// ── Calls ──────────────────────────────────────────────────────────────────

// One call's arguments, copied, and its handles kept alive until it answers.
typedef struct Job {
    char *name;
    char *request;
    size_t request_len;
    PixlNamed *named;
    napi_ref *refs;
    size_t count;
    PixlReply *reply;
    napi_async_work work;
    napi_deferred deferred;
} Job;

static void job_free(napi_env env, Job *job) {
    for (size_t i = 0; i < job->count; i++) {
        if (job->named) free((void *)job->named[i].name);
        if (job->refs && job->refs[i]) napi_delete_reference(env, job->refs[i]);
    }
    if (job->work) napi_delete_async_work(env, job->work);
    free(job->named);
    free(job->refs);
    free(job->name);
    free(job->request);
    free(job);
}

// A string's UTF-8, terminated, to be freed; null with an exception.
static char *text_of(napi_env env, napi_value value, size_t *len) {
    size_t size = 0;
    if (napi_get_value_string_utf8(env, value, NULL, 0, &size) != napi_ok) {
        failed(env);
        return NULL;
    }
    char *text = malloc(size + 1);
    if (!text) {
        refuse(env, "out of memory");
        return NULL;
    }
    if (napi_get_value_string_utf8(env, value, text, size + 1, len) != napi_ok) {
        free(text);
        failed(env);
        return NULL;
    }
    return text;
}

// (name, request JSON, object names, handles) as a job; null with an exception.
static Job *job_of(napi_env env, napi_callback_info info) {
    napi_value argv[4];
    if (!arguments(env, info, 4, argv, NULL)) return NULL;
    uint32_t count = 0;
    if (napi_get_array_length(env, argv[2], &count) != napi_ok) {
        failed(env);
        return NULL;
    }
    Job *job = calloc(1, sizeof *job);
    if (!job) {
        refuse(env, "out of memory");
        return NULL;
    }
    size_t len = 0;
    job->count = count;
    job->named = calloc(count + 1, sizeof *job->named);
    job->refs = calloc(count + 1, sizeof *job->refs);
    if (!job->named || !job->refs) {
        refuse(env, "out of memory");
        goto broken;
    }
    job->name = text_of(env, argv[0], &len);
    if (!job->name) goto broken;
    job->request = text_of(env, argv[1], &job->request_len);
    if (!job->request) goto broken;
    for (uint32_t i = 0; i < count; i++) {
        napi_value name, handle;
        if (napi_get_element(env, argv[2], i, &name) != napi_ok ||
            napi_get_element(env, argv[3], i, &handle) != napi_ok) {
            failed(env);
            goto broken;
        }
        job->named[i].name = text_of(env, name, &len);
        if (!job->named[i].name) goto broken;
        Held *held = held_in(env, handle, OBJECT);
        if (!held) goto broken;
        job->named[i].object = held->pointer;
        if (napi_create_reference(env, handle, 1, &job->refs[i]) != napi_ok) {
            failed(env);
            goto broken;
        }
    }
    return job;
broken:
    job_free(env, job);
    return NULL;
}

static void run(Job *job) {
    job->reply = pixl_call(job->name, (const uint8_t *)job->request, job->request_len, job->named,
                           job->count);
}

static napi_value call_sync(napi_env env, napi_callback_info info) {
    Job *job = job_of(env, info);
    if (!job) return NULL;
    run(job);
    napi_value made = take_reply(env, job->reply);
    job_free(env, job);
    return made;
}

static void execute(napi_env env, void *data) {
    (void)env;
    run(data);
}

static void complete(napi_env env, napi_status status, void *data) {
    Job *job = data;
    napi_value made = NULL;
    if (status == napi_ok) {
        made = take_reply(env, job->reply);
    } else {
        pixl_reply_free(job->reply);
        napi_throw_error(env, NULL, "the call was not run");
    }
    if (made) {
        napi_resolve_deferred(env, job->deferred, made);
    } else {
        napi_value error;
        if (napi_get_and_clear_last_exception(env, &error) == napi_ok) {
            napi_reject_deferred(env, job->deferred, error);
        }
    }
    job_free(env, job);
}

// The call on a worker thread; a promise of its reply.
static napi_value call(napi_env env, napi_callback_info info) {
    Job *job = job_of(env, info);
    if (!job) return NULL;
    napi_value promise, resource;
    if (napi_create_string_utf8(env, "pixl", NAPI_AUTO_LENGTH, &resource) != napi_ok ||
        napi_create_async_work(env, NULL, resource, execute, complete, job, &job->work) != napi_ok ||
        napi_create_promise(env, &job->deferred, &promise) != napi_ok ||
        napi_queue_async_work(env, job->work) != napi_ok) {
        job_free(env, job);
        return failed(env);
    }
    return promise;
}

static napi_value call_cancels(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    size_t len = 0;
    char *name = text_of(env, argv[0], &len);
    if (!name) return NULL;
    bool cancels = pixl_call_cancels(name);
    free(name);
    return boolean(env, cancels);
}

// ── Data ───────────────────────────────────────────────────────────────────

// A Uint8Array or a Float32Array copied into an object of its kind.
static napi_value object_of(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    napi_typedarray_type type;
    size_t len = 0;
    void *data = NULL;
    bool typed = false;
    CHECK(env, napi_is_typedarray(env, argv[0], &typed));
    if (typed) {
        CHECK(env, napi_get_typedarray_info(env, argv[0], &type, &len, &data, NULL, NULL));
        if (type == napi_uint8_array) return hold(env, OBJECT, pixl_object_from_bytes(data, len));
        if (type == napi_float32_array) return hold(env, OBJECT, pixl_object_from_floats(data, len));
    }
    return refuse(env, "takes a Uint8Array or a Float32Array");
}

static napi_value copied(napi_env env, napi_typedarray_type type, const void *data, size_t len,
                         size_t size) {
    napi_value buffer, made;
    void *into = NULL;
    CHECK(env, napi_create_arraybuffer(env, len * size, &into, &buffer));
    if (len) memcpy(into, data, len * size);
    CHECK(env, napi_create_typedarray(env, type, len, buffer, 0, &made));
    return made;
}

// A bytes or a floats object's data, copied; null for another kind.
static napi_value data_of(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    Held *held = held_in(env, argv[0], OBJECT);
    if (!held) return NULL;
    size_t len = 0;
    const uint8_t *bytes = pixl_object_bytes(held->pointer, &len);
    if (bytes) return copied(env, napi_uint8_array, bytes, len, 1);
    const float *floats = pixl_object_floats(held->pointer, &len);
    if (floats) return copied(env, napi_float32_array, floats, len, sizeof *floats);
    return null(env);
}

static napi_value cancel(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    Held *held = held_in(env, argv[0], OBJECT);
    return held ? boolean(env, pixl_cancel(held->pointer)) : NULL;
}

static napi_value progress(napi_env env, napi_callback_info info) {
    napi_value argv[1], made;
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    Held *held = held_in(env, argv[0], OBJECT);
    if (!held) return NULL;
    uint64_t done = 0, total = 0;
    if (!pixl_progress(held->pointer, &done, &total)) return null(env);
    CHECK(env, napi_create_object(env, &made));
    if (!set_number(env, made, "done", (double)done) ||
        !set_number(env, made, "total", (double)total)) {
        return failed(env);
    }
    return made;
}

// ── A decoder's frames ─────────────────────────────────────────────────────
// The engine asks from its own threads; the decoder, a JavaScript function,
// answers on Node's. The asking thread waits for it.

typedef struct Source {
    napi_threadsafe_function answer;
    size_t planes;
    uint64_t rows[PIXL_MAX_PLANES], row_bytes[PIXL_MAX_PLANES];
    atomic_int owners;  // the engine and Node, each lets go once
    atomic_bool closed; // Node has finalised `answer`
} Source;

typedef enum State { ASKED, GIVEN, REFUSED } State;

typedef struct Ask {
    const Source *source;
    int64_t ticks;
    uint32_t timescale;
    PixlFrameMemory *out;
    char *error;
    size_t error_len;
    uv_mutex_t lock;
    uv_cond_t answered;
    State state;
} Ask;

static void say(char *error, size_t error_len, const char *why) {
    snprintf(error, error_len, "%s", why);
}

static void answer(Ask *ask, State state) {
    uv_mutex_lock(&ask->lock);
    ask->state = state;
    uv_cond_signal(&ask->answered);
    uv_mutex_unlock(&ask->lock);
}

// The {planes, strides} a decoder returned, packed into memory of its own.
static State take_frame(napi_env env, napi_value frame, Ask *ask) {
    const Source *s = ask->source;
    napi_value planes, strides;
    const uint8_t *from[PIXL_MAX_PLANES];
    int64_t stride[PIXL_MAX_PLANES];
    size_t total = 0;
    if (napi_get_named_property(env, frame, "planes", &planes) != napi_ok ||
        napi_get_named_property(env, frame, "strides", &strides) != napi_ok) {
        say(ask->error, ask->error_len, "the decoder returned no {planes, strides}");
        return REFUSED;
    }
    for (size_t i = 0; i < s->planes; i++) {
        napi_value plane, step;
        napi_typedarray_type type;
        size_t len = 0;
        void *data = NULL;
        size_t row = (size_t)s->row_bytes[i];
        if (napi_get_element(env, planes, (uint32_t)i, &plane) != napi_ok ||
            napi_get_element(env, strides, (uint32_t)i, &step) != napi_ok ||
            napi_get_value_int64(env, step, &stride[i]) != napi_ok ||
            napi_get_typedarray_info(env, plane, &type, &len, &data, NULL, NULL) != napi_ok ||
            type != napi_uint8_array || stride[i] < (int64_t)row || len < row ||
            (len - row) / (size_t)stride[i] < s->rows[i] - 1) {
            snprintf(ask->error, ask->error_len,
                     "plane %zu is not a Uint8Array of %llu rows of %zu bytes at its stride", i,
                     (unsigned long long)s->rows[i], row);
            return REFUSED;
        }
        from[i] = data;
        total += row * (size_t)s->rows[i];
    }
    uint8_t *held = malloc(total);
    if (!held) {
        say(ask->error, ask->error_len, "out of memory");
        return REFUSED;
    }
    uint8_t *to = held;
    for (size_t i = 0; i < s->planes; i++) {
        size_t row = (size_t)s->row_bytes[i];
        ask->out->planes[i] = to;
        ask->out->strides[i] = row;
        for (size_t y = 0; y < s->rows[i]; y++, to += row) {
            memcpy(to, from[i] + y * (size_t)stride[i], row);
        }
    }
    ask->out->held = held;
    return GIVEN;
}

// On Node's thread. `env` is null when Node is closing.
static void ask_decoder(napi_env env, napi_value decode, void *context, void *data) {
    (void)context;
    Ask *ask = data;
    if (!env) {
        say(ask->error, ask->error_len, "Node is closing");
        answer(ask, REFUSED);
        return;
    }
    State state = REFUSED;
    napi_value argv[2], global, frame, thrown;
    say(ask->error, ask->error_len, "the decoder could not be asked");
    if (napi_create_int64(env, ask->ticks, &argv[0]) == napi_ok &&
        napi_create_uint32(env, ask->timescale, &argv[1]) == napi_ok &&
        napi_get_global(env, &global) == napi_ok &&
        napi_call_function(env, global, decode, 2, argv, &frame) == napi_ok) {
        state = take_frame(env, frame, ask);
    }
    // What the decoder threw is the engine's reason; left pending it would end
    // the process.
    bool pending = false;
    if (napi_is_exception_pending(env, &pending) == napi_ok && pending &&
        napi_get_and_clear_last_exception(env, &thrown) == napi_ok) {
        napi_value text;
        size_t len = 0;
        if (napi_coerce_to_string(env, thrown, &text) == napi_ok) {
            napi_get_value_string_utf8(env, text, ask->error, ask->error_len, &len);
        } else {
            napi_get_and_clear_last_exception(env, &thrown);
        }
    }
    answer(ask, state);
}

static bool source_frame(void *user, int64_t ticks, uint32_t timescale, PixlFrameMemory *out,
                         char *error, size_t error_len) {
    Source *s = user;
    Ask ask = {.source = s, .ticks = ticks, .timescale = timescale, .out = out,
               .error = error, .error_len = error_len, .state = ASKED};
    if (uv_mutex_init(&ask.lock)) {
        say(error, error_len, "no lock");
        return false;
    }
    if (uv_cond_init(&ask.answered)) {
        uv_mutex_destroy(&ask.lock);
        say(error, error_len, "no condition variable");
        return false;
    }
    if (atomic_load(&s->closed) ||
        napi_call_threadsafe_function(s->answer, &ask, napi_tsfn_blocking) != napi_ok) {
        say(error, error_len, "Node is closing");
        ask.state = REFUSED;
    } else {
        uv_mutex_lock(&ask.lock);
        while (ask.state == ASKED) uv_cond_wait(&ask.answered, &ask.lock);
        uv_mutex_unlock(&ask.lock);
    }
    uv_cond_destroy(&ask.answered);
    uv_mutex_destroy(&ask.lock);
    return ask.state == GIVEN;
}

static void source_done(void *user, PixlFrameMemory *frame) {
    (void)user;
    free(frame->held);
}

static void source_drop(Source *s) {
    if (atomic_fetch_sub(&s->owners, 1) == 1) free(s);
}

// The engine's `release`, on any thread.
static void source_release(void *user) {
    Source *s = user;
    if (!atomic_load(&s->closed)) napi_release_threadsafe_function(s->answer, napi_tsfn_release);
    source_drop(s);
}

static void source_closed(napi_env env, void *data, void *hint) {
    (void)env, (void)hint;
    Source *s = data;
    atomic_store(&s->closed, true);
    source_drop(s);
}

// (spec JSON, decode, the engine's plane sizes) as a reply.
static napi_value frame_source(napi_env env, napi_callback_info info) {
    napi_value argv[3], resource;
    if (!arguments(env, info, 3, argv, NULL)) return NULL;
    napi_valuetype type;
    CHECK(env, napi_typeof(env, argv[1], &type));
    if (type != napi_function) return refuse(env, "the decoder is not a function");
    uint32_t planes = 0;
    CHECK(env, napi_get_array_length(env, argv[2], &planes));
    if (planes > PIXL_MAX_PLANES) return refuse(env, "too many planes");
    Source sizes = {.planes = planes};
    for (uint32_t i = 0; i < planes; i++) {
        napi_value size, rows, row_bytes;
        int64_t r = 0, b = 0;
        CHECK(env, napi_get_element(env, argv[2], i, &size));
        CHECK(env, napi_get_named_property(env, size, "rows", &rows));
        CHECK(env, napi_get_named_property(env, size, "row_bytes", &row_bytes));
        CHECK(env, napi_get_value_int64(env, rows, &r));
        CHECK(env, napi_get_value_int64(env, row_bytes, &b));
        if (r < 1 || b < 1) return refuse(env, "an empty plane");
        sizes.rows[i] = (uint64_t)r;
        sizes.row_bytes[i] = (uint64_t)b;
    }
    size_t len = 0;
    char *spec = text_of(env, argv[0], &len);
    if (!spec) return NULL;
    Source *s = malloc(sizeof *s);
    if (!s) {
        free(spec);
        return refuse(env, "out of memory");
    }
    *s = sizes;
    atomic_init(&s->owners, 2);
    atomic_init(&s->closed, false);
    if (napi_create_string_utf8(env, "pixl frames", NAPI_AUTO_LENGTH, &resource) != napi_ok ||
        napi_create_threadsafe_function(env, argv[1], NULL, resource, 0, 1, s, source_closed, NULL,
                                        ask_decoder, &s->answer) != napi_ok) {
        free(s);
        free(spec);
        return failed(env);
    }
    // A source held keeps no process alive; a call that asks it does.
    napi_unref_threadsafe_function(env, s->answer);
    PixlFrameSource source = {sizeof source, s, source_frame, source_done, source_release, false};
    PixlReply *reply = pixl_frame_source(&source, (const uint8_t *)spec, len);
    free(spec);
    return take_reply(env, reply);
}

// ── Sound ──────────────────────────────────────────────────────────────────

static napi_value program_take(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    Held *held = held_in(env, argv[0], OBJECT);
    if (!held) return NULL;
    PixlProgram *program = pixl_program_take(held->pointer);
    return program ? hold(env, PROGRAM, program) : null(env);
}

// A program no player has taken; null with an exception.
static Held *program_in(napi_env env, napi_value value) {
    Held *held = held_in(env, value, PROGRAM);
    if (held && !held->pointer) {
        refuse(env, "the program was already used");
        return NULL;
    }
    return held;
}

static napi_value player_new(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    if (!arguments(env, info, 1, argv, NULL)) return NULL;
    Held *program = program_in(env, argv[0]);
    if (!program) return NULL;
    PixlPlayer *player = pixl_player_new(program->pointer);
    program->pointer = NULL;
    return hold(env, PLAYER, player);
}

// The player in the first of `count` arguments.
static PixlPlayer *player_of(napi_env env, napi_callback_info info, size_t count, napi_value *argv,
                             void **data) {
    if (!arguments(env, info, count, argv, data)) return NULL;
    Held *held = held_in(env, argv[0], PLAYER);
    return held ? held->pointer : NULL;
}

typedef void (*Transport)(PixlPlayer *);
static Transport PLAY = pixl_player_play;
static Transport STOP = pixl_player_stop;
static Transport CLEAR_LOOP = pixl_player_clear_loop;

static napi_value transport(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    void *data = NULL;
    PixlPlayer *player = player_of(env, info, 1, argv, &data);
    if (player) (*(Transport *)data)(player);
    return NULL;
}

static napi_value seek(napi_env env, napi_callback_info info) {
    napi_value argv[2];
    PixlPlayer *player = player_of(env, info, 2, argv, NULL);
    if (!player) return NULL;
    int64_t at = 0;
    CHECK(env, napi_get_value_int64(env, argv[1], &at));
    pixl_player_seek(player, at);
    return NULL;
}

static napi_value set_loop(napi_env env, napi_callback_info info) {
    napi_value argv[3];
    PixlPlayer *player = player_of(env, info, 3, argv, NULL);
    if (!player) return NULL;
    int64_t start = 0, end = 0;
    CHECK(env, napi_get_value_int64(env, argv[1], &start));
    CHECK(env, napi_get_value_int64(env, argv[2], &end));
    return boolean(env, pixl_player_loop(player, start, end));
}

static napi_value player_state(napi_env env, napi_callback_info info) {
    napi_value argv[1], made;
    PixlPlayer *player = player_of(env, info, 1, argv, NULL);
    if (!player) return NULL;
    CHECK(env, napi_create_object(env, &made));
    if (!set_number(env, made, "position", (double)pixl_player_position(player)) ||
        !set_number(env, made, "latency", (double)pixl_player_latency(player)) ||
        !set_number(env, made, "channels", pixl_player_channels(player))) {
        return failed(env);
    }
    return made;
}

// Whether the player took the program; it stays the caller's when not.
static napi_value swap(napi_env env, napi_callback_info info) {
    napi_value argv[3];
    PixlPlayer *player = player_of(env, info, 3, argv, NULL);
    if (!player) return NULL;
    Held *program = program_in(env, argv[1]);
    if (!program) return NULL;
    uint32_t fade = 0;
    CHECK(env, napi_get_value_uint32(env, argv[2], &fade));
    program->pointer = pixl_player_swap(player, program->pointer, fade);
    return boolean(env, !program->pointer);
}

static napi_value retired(napi_env env, napi_callback_info info) {
    napi_value argv[1];
    PixlPlayer *player = player_of(env, info, 1, argv, NULL);
    if (!player) return NULL;
    PixlProgram *program = pixl_player_retired(player);
    return program ? hold(env, PROGRAM, program) : null(env);
}

static bool field(napi_env env, napi_value object, const char *key, napi_value *value) {
    return napi_get_named_property(env, object, key, value) == napi_ok;
}

// Every field is stated. False for one that is missing or no number.
static bool event_of(napi_env env, napi_value value, PixlEvent *event) {
    napi_value at, kind, amount, channel, key;
    uint32_t channel_number = 0, key_number = 0;
    double number = 0;
    if (!field(env, value, "at", &at) || napi_get_value_uint32(env, at, &event->at) != napi_ok ||
        !field(env, value, "kind", &kind) ||
        napi_get_value_uint32(env, kind, &event->kind) != napi_ok ||
        !field(env, value, "value", &amount) ||
        napi_get_value_double(env, amount, &number) != napi_ok ||
        !field(env, value, "channel", &channel) ||
        napi_get_value_uint32(env, channel, &channel_number) != napi_ok ||
        !field(env, value, "key", &key) ||
        napi_get_value_uint32(env, key, &key_number) != napi_ok || channel_number > UINT8_MAX ||
        key_number > UINT8_MAX) {
        return false;
    }
    event->value = (float)number;
    event->channel = (uint8_t)channel_number;
    event->key = (uint8_t)key_number;
    return true;
}

static bool floats_in(napi_env env, napi_value value, float **data, size_t *len) {
    napi_typedarray_type type;
    void *found = NULL;
    if (napi_get_typedarray_info(env, value, &type, len, &found, NULL, NULL) != napi_ok ||
        type != napi_float32_array) {
        return false;
    }
    *data = found;
    return true;
}

// (player, input or null, its channels, events, output): the next block into
// `output`, whose length says how many frames.
static napi_value process(napi_env env, napi_callback_info info) {
    napi_value argv[5];
    PixlPlayer *player = player_of(env, info, 5, argv, NULL);
    if (!player) return NULL;
    float *input = NULL, *output = NULL;
    size_t input_len = 0, output_len = 0;
    uint32_t input_channels = 0, count = 0;
    napi_valuetype type;
    size_t channels = pixl_player_channels(player);
    if (!floats_in(env, argv[4], &output, &output_len) || output_len % channels) {
        return refuse(env, "output is not a Float32Array of whole frames");
    }
    size_t frames = output_len / channels;
    CHECK(env, napi_get_value_uint32(env, argv[2], &input_channels));
    CHECK(env, napi_typeof(env, argv[1], &type));
    if (type != napi_null) {
        if (input_channels > UINT16_MAX || !floats_in(env, argv[1], &input, &input_len) ||
            (input_channels && input_len / input_channels < frames)) {
            return refuse(env, "input is not a Float32Array of the output's frames");
        }
        // The engine reads one while it writes the other.
        if (input < output + output_len && output < input + input_len) {
            return refuse(env, "input and output overlap");
        }
    }
    CHECK(env, napi_get_array_length(env, argv[3], &count));
    // One past the most a block takes is enough for the engine to refuse it.
    PixlEvent events[PIXL_MAX_EVENTS + 1];
    if (count > PIXL_MAX_EVENTS + 1) count = PIXL_MAX_EVENTS + 1;
    for (uint32_t i = 0; i < count; i++) {
        napi_value event;
        CHECK(env, napi_get_element(env, argv[3], i, &event));
        if (!event_of(env, event, &events[i])) {
            return refuse(env, "an event is not {at, kind, value, channel, key}");
        }
    }
    return boolean(env, pixl_player_process(player, input, (uint16_t)input_channels, events, count,
                                            output, frames));
}

static napi_value abi_version(napi_env env, napi_callback_info info) {
    (void)info;
    if (!pixl_abi_version) return null(env);
    napi_value made;
    CHECK(env, napi_create_uint32(env, pixl_abi_version(), &made));
    return made;
}

static napi_value version(napi_env env, napi_callback_info info) {
    (void)info;
    if (!pixl_version) return null(env);
    napi_value made;
    CHECK(env, napi_create_string_utf8(env, pixl_version(), NAPI_AUTO_LENGTH, &made));
    return made;
}

NAPI_MODULE_INIT() {
    static const struct {
        const char *name;
        napi_callback run;
        void *data;
    } FUNCTIONS[] = {
        {"abiVersion", abi_version, NULL},
        {"version", version, NULL},
        {"call", call, NULL},
        {"callSync", call_sync, NULL},
        {"callCancels", call_cancels, NULL},
        {"object", object_of, NULL},
        {"data", data_of, NULL},
        {"cancel", cancel, NULL},
        {"progress", progress, NULL},
        {"frameSource", frame_source, NULL},
        {"programTake", program_take, NULL},
        {"playerNew", player_new, NULL},
        {"play", transport, &PLAY},
        {"stop", transport, &STOP},
        {"clearLoop", transport, &CLEAR_LOOP},
        {"seek", seek, NULL},
        {"loop", set_loop, NULL},
        {"playerState", player_state, NULL},
        {"swap", swap, NULL},
        {"retired", retired, NULL},
        {"process", process, NULL},
    };
    for (size_t i = 0; i < sizeof FUNCTIONS / sizeof *FUNCTIONS; i++) {
        napi_value made;
        CHECK(env, napi_create_function(env, FUNCTIONS[i].name, NAPI_AUTO_LENGTH, FUNCTIONS[i].run,
                                        FUNCTIONS[i].data, &made));
        CHECK(env, napi_set_named_property(env, exports, FUNCTIONS[i].name, made));
    }
    return exports;
}
