
// One pass of `ahd::median_refine`: the 3 x 3 medians of R - G (src0) and
// B - G (src1), mirrored at the area's edges, applied to dst's picture; a
// photosite keeps its own sample.
var<private> sorted: array<i32, 9>;

// `f32::total_cmp`'s order as an integer, its own inverse.
fn order_key(bits: i32) -> i32 {
    return bits ^ i32(u32(bits >> 31u) >> 1u);
}

fn exchange(a: u32, b: u32) {
    let lo = min(sorted[a], sorted[b]);
    let hi = max(sorted[a], sorted[b]);
    sorted[a] = lo;
    sorted[b] = hi;
}

// The area's own edge is one photosite away at most.
fn mirror(i: i32, n: i32) -> i32 {
    if (n == 1) {
        return 0;
    }
    if (i < 0) {
        return -i;
    }
    return select(i, 2 * (n - 1) - i, i >= n);
}

// `median9`: Paeth's 19 exchanges.
fn median(k: u32, row: i32, col: i32) -> f32 {
    for (var j = 0; j < 9; j++) {
        let y = mirror(row + j / 3 - 1, i32(mosaic_h()));
        let x = mirror(col + j % 3 - 1, i32(mosaic_w()));
        sorted[j] = order_key(bitcast<i32>(src_word(k, u32(y) * mosaic_w() + u32(x))));
    }
    exchange(1u, 2u);
    exchange(4u, 5u);
    exchange(7u, 8u);
    exchange(0u, 1u);
    exchange(3u, 4u);
    exchange(6u, 7u);
    exchange(1u, 2u);
    exchange(4u, 5u);
    exchange(7u, 8u);
    exchange(0u, 3u);
    exchange(5u, 8u);
    exchange(4u, 7u);
    exchange(3u, 6u);
    exchange(1u, 4u);
    exchange(2u, 5u);
    exchange(4u, 7u);
    exchange(4u, 2u);
    exchange(6u, 4u);
    exchange(4u, 2u);
    return bitcast<f32>(order_key(sorted[4]));
}

fn kernel(i: u32) {
    let d = out_desc();
    let col = d.x + i32(i % d.w);
    let row = d.y + i32(i / d.w);
    let red = median(0u, row, col);
    let blue = median(1u, row, col);
    var c = get_rgb(i);
    switch colour(row, col) {
        case 0u: {
            c.y = c.x - red;
            c.z = c.y + blue;
        }
        case 2u: {
            c.y = c.z - blue;
            c.x = c.y + red;
        }
        default: {
            c.x = c.y + red;
            c.z = c.y + blue;
        }
    }
    put_rgb(i, c);
}
