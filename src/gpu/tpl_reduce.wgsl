
// The reduction template: one thread an element (`element(k)`, u32::MAX for
// none), the workgroup's least found in a fixed tree (halving strides, the
// same pairs on every run), then one `atomicMin` a group into the counter
// the body names. Its answer is the least element whatever the order the
// groups finish in.
var<workgroup> least: array<u32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) groups: vec3<u32>, @builtin(local_invocation_index) lane: u32) {
    let i = thread_index(gid, groups);
    var v = 0xffffffffu;
    if (i < p[0]) {
        v = element(i);
    }
    least[lane] = v;
    workgroupBarrier();
    for (var stride = 128u; stride > 0u; stride = stride / 2u) {
        if (lane < stride) {
            least[lane] = min(least[lane], least[lane + stride]);
        }
        workgroupBarrier();
    }
    if (lane == 0u && least[0] != 0xffffffffu) {
        atomicMin(&flags[counter()], least[0]);
    }
}
