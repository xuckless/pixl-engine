
// The reduction template: a thread takes `REDUCE_RUN` elements (`element(k)`,
// u32::MAX for none, of the `elements()` there are; p[0] is the runs' count)
// and puts the least of them, if any, into the counter the body names with
// `atomicMin`. Its answer is the least element whatever order the threads
// finish in; where there is none, which is nearly always, nothing is written.
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>) {
    let run = thread_index(gid, groups);
    if (run >= p[0]) {
        return;
    }
    var least = 0xffffffffu;
    for (var k = run * REDUCE_RUN; k < min((run + 1u) * REDUCE_RUN, elements()); k++) {
        least = min(least, element(k));
    }
    if (least != 0xffffffffu) {
        atomicMin(&flags[counter()], least);
    }
}
