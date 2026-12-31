//! rawcmp a.raw b.raw <channels> <u8|u16>: how far apart two decodes are.
//! Prints, per channel, the largest and the mean |a − b| and the share of
//! samples that differ, in 16-bit codes (u8 samples are scaled by 257), and
//! how many samples are more than 1, 64, 256 and 1024 codes apart.
//! Built by compare.sh with rustc alone; no crate.
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (x, y) = (std::fs::read(&a[1]).unwrap(), std::fs::read(&a[2]).unwrap());
    let ch: usize = a[3].parse().unwrap();
    let wide = a[4] == "u16";
    if x.len() != y.len() {
        println!("SIZES DIFFER: {} and {} bytes", x.len(), y.len());
        std::process::exit(1);
    }
    let get = |v: &[u8], i: usize| -> i64 {
        if wide {
            u16::from_le_bytes([v[2 * i], v[2 * i + 1]]) as i64
        } else {
            v[i] as i64 * 257
        }
    };
    let n = if wide { x.len() / 2 } else { x.len() };
    let (mut max, mut sum, mut differ) = (vec![0i64; ch], vec![0f64; ch], vec![0u64; ch]);
    let mut over = [0u64; 4];
    for i in 0..n {
        let d = (get(&x, i) - get(&y, i)).abs();
        let c = i % ch;
        if d > 0 {
            differ[c] += 1;
            sum[c] += d as f64;
            max[c] = max[c].max(d);
        }
        for (k, t) in [1, 64, 256, 1024].iter().enumerate() {
            if d > *t {
                over[k] += 1;
            }
        }
    }
    let px = (n / ch) as f64;
    let mean: Vec<f64> = sum.iter().map(|s| (s / px * 100.0).round() / 100.0).collect();
    let share: Vec<f64> = differ.iter().map(|d| (*d as f64 / px * 1e4).round() / 1e4).collect();
    println!("max {max:?} mean {mean:?} differing {share:?} over 1/64/256/1024 {over:?} of {n}");
}
