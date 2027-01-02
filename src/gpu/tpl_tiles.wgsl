// A run of layers laid on the output in one dispatch, the entry point the
// stamps, the paths and `Boxes` share: records laid in the run's order, the pixel's
// running colour held in a register in place of the output. The template before
// it gives `head_at()`, `RECORD_WORDS`, `lay_record(r, below, x, y)` and
// `start_at(i, x, y)`, the colour and alpha the run starts from where the header
// states none (`spec::RUN_GROUND`: words 22 to 24 an opaque colour, word 25 one).
//
// One thread a pixel of each 32 × 32 tile that any record touches, and p[0] is
// their count. The words from `head_at()`: the records' count, the tiles'
// count, the records, the tiles (their place in the picture, row by row), where
// each tile's entries start (one more than the tiles), and the entries:
// records, in order (`device::Recorder::queue_run` writes them).

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let t = thread_index(gid, groups);
    if (t >= p[0]) {
        return;
    }
    let d = out_desc();
    let records = p[head_at()];
    let tiles = p[head_at() + 1u];
    let records_at = head_at() + 2u;
    let tiles_at = records_at + records * RECORD_WORDS;
    let starts_at = tiles_at + tiles;
    let entries_at = starts_at + tiles + 1u;
    let k = t / 1024u;
    let tile = p[tiles_at + k];
    let across = (d.w + 31u) / 32u;
    let here = block_pixel(t % 1024u, 32u, vec2<u32>(16u, 16u));
    let px = (tile % across) * 32u + here.x;
    let py = (tile / across) * 32u + here.y;
    if (px >= d.w || py >= d.h) {
        return;
    }
    let i = py * d.w + px;
    let x = d.x + i32(px);
    let y = d.y + i32(py);
    var held = vec4<f32>(word(22u), word(23u), word(24u), 1.0);
    if (p[25] == 0u) {
        held = start_at(i, x, y);
    }
    for (var e = p[starts_at + k]; e < p[starts_at + k + 1u]; e++) {
        held = lay_record(records_at + p[entries_at + e] * RECORD_WORDS, held, x, y);
    }
    put_rgb(i, held.xyz);
    put_alpha(i, held.w);
}
