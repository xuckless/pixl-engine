//! ycc ref.raw dec.raw width height: a decode against its reference, both
//! raw RGB u8, in BT.601 full-range Y/Cb/Cr: the mean |Δ| of each over every
//! pixel and over the reference's fine detail (luma gradient > 24 codes),
//! and how much of the reference's gradient energy the decode keeps.
//! Built by device-render.sh with rustc alone; no crate.
fn ycc(p: &[u8]) -> (f32, f32, f32) {
    let (r, g, b) = (p[0] as f32, p[1] as f32, p[2] as f32);
    let y = 0.299 * r + 0.587 * g + 0.114 * b;
    (y, 0.564 * (b - y), 0.713 * (r - y))
}
fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (x, z) = (std::fs::read(&a[1]).unwrap(), std::fs::read(&a[2]).unwrap());
    let (w, h): (usize, usize) = (a[3].parse().unwrap(), a[4].parse().unwrap());
    assert_eq!(x.len(), w * h * 3);
    assert_eq!(z.len(), w * h * 3);
    let at = |v: &[u8], i: usize, j: usize| ycc(&v[(j * w + i) * 3..(j * w + i) * 3 + 3]);
    let (mut all, mut det) = ([0f64; 3], [0f64; 3]);
    let (mut nd, mut gr, mut gd, mut cr, mut cd) = (0f64, 0f64, 0f64, 0f64, 0f64);
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let (r0, r1, r2) = (at(&x, i, j), at(&x, i + 1, j), at(&x, i, j + 1));
            let (d0, d1, d2) = (at(&z, i, j), at(&z, i + 1, j), at(&z, i, j + 1));
            let e = [(r0.0 - d0.0).abs(), (r0.1 - d0.1).abs(), (r0.2 - d0.2).abs()];
            let g = (r1.0 - r0.0).abs() + (r2.0 - r0.0).abs();
            for c in 0..3 {
                all[c] += e[c] as f64;
            }
            if g > 24.0 {
                nd += 1.0;
                for c in 0..3 {
                    det[c] += e[c] as f64;
                }
            }
            gr += g as f64;
            gd += ((d1.0 - d0.0).abs() + (d2.0 - d0.0).abs()) as f64;
            cr += ((r1.1 - r0.1).abs() + (r2.1 - r0.1).abs() + (r1.2 - r0.2).abs() + (r2.2 - r0.2).abs()) as f64;
            cd += ((d1.1 - d0.1).abs() + (d2.1 - d0.1).abs() + (d1.2 - d0.2).abs() + (d2.2 - d0.2).abs()) as f64;
        }
    }
    let n = ((w - 1) * (h - 1)) as f64;
    println!(
        "all |dY| {:.3} |dCb| {:.3} |dCr| {:.3}   detail ({:.1}% of pixels) |dY| {:.3} |dCb| {:.3} |dCr| {:.3}   gradient kept: luma {:.3} chroma {:.3}",
        all[0] / n, all[1] / n, all[2] / n, 100.0 * nd / n, det[0] / nd, det[1] / nd, det[2] / nd, gd / gr, cd / cr
    );
}
