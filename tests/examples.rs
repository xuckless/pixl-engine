//! The port examples (`examples/port_*.rs`) run, and what each writes holds
//! the values worked out by hand here. Each one's `main` is the program's,
//! unused here.

use std::path::PathBuf;

#[allow(dead_code)]
#[path = "../examples/port_decoder.rs"]
mod port_decoder;
#[allow(dead_code)]
#[path = "../examples/port_effect.rs"]
mod port_effect;
#[allow(dead_code)]
#[path = "../examples/port_encoder.rs"]
mod port_encoder;
#[allow(dead_code)]
#[path = "../examples/port_maker.rs"]
mod port_maker;
#[allow(dead_code)]
#[path = "../examples/port_model.rs"]
mod port_model;

fn scratch() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("pixl-examples-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn the_decoders_frames_come_out_in_the_order_asked() {
    let dir = scratch();
    port_decoder::run(&dir).unwrap();
    // BT.709 limited range: grey is (Y − 16) / 219 of white.
    let grey = |y: u32| (f64::from(y - 16) / 219.0 * 255.0).round() as u8;
    let mut want = b"P6 8 16 255\n".to_vec();
    for y in [235, 16, 162, 89] {
        want.extend([grey(y); 8 * 4 * 3]);
    }
    assert_eq!(std::fs::read(dir.join("port_decoder.ppm")).unwrap(), want);
}

#[test]
fn the_encoder_gets_each_frame_and_its_sound() {
    let dir = scratch();
    port_encoder::run(&dir).unwrap();
    let mut want = b"YUV4MPEG2 W64 H36 F25:1 Ip A1:1 C420mpeg2\n".to_vec();
    for i in 0..5 {
        // Linear i/4, BT.709's gamma of 2.4, limited range; no colour.
        let y = (16.0 + 219.0 * (f64::from(i) / 4.0).powf(1.0 / 2.4)).round() as u8;
        want.extend_from_slice(b"FRAME\n");
        want.extend([y; 64 * 36]);
        want.extend([128; 2 * 32 * 18]);
    }
    assert_eq!(std::fs::read(dir.join("port_encoder.y4m")).unwrap(), want);
    let wav = std::fs::read(dir.join("port_encoder.wav")).unwrap();
    // Five frames of 1920 samples, 16 bits each, after a 44-byte header.
    assert_eq!(wav.len(), 44 + 5 * 1920 * 2);
    let want: Vec<u8> = (0..5 * 1920)
        .flat_map(|i| {
            let half: i16 = if i / 24 % 2 == 0 { 16384 } else { -16384 };
            half.to_le_bytes()
        })
        .collect();
    assert_eq!(wav[44..], want);
}

#[test]
fn the_effects_red_is_two_pixels_along() {
    let dir = scratch();
    port_effect::run(&dir).unwrap();
    let pfm = std::fs::read(dir.join("port_effect.pfm")).unwrap();
    let samples = pfm.strip_prefix(b"PF\n16 4\n-1.0\n").unwrap();
    assert_eq!(samples.len(), 16 * 4 * 3 * 4);
    let ramp = |x: usize| x as f32 / 16.0;
    for (i, pixel) in samples.as_chunks::<12>().0.iter().enumerate() {
        let x = i % 16;
        let want = [ramp((x + 2).min(15)), ramp(x), ramp(x)];
        for (v, want) in pixel.as_chunks::<4>().0.iter().zip(want) {
            let got = f32::from_le_bytes([v[0], v[1], v[2], v[3]]);
            assert!((got - want).abs() < 1e-6, "pixel {i}: {got}, want {want}");
        }
    }
}

#[test]
fn the_models_mask_is_the_light_square() {
    let dir = scratch();
    port_model::run(&dir).unwrap();
    let file = std::fs::File::open(dir.join("port_model.png")).unwrap();
    let mut reader = png::Decoder::new(std::io::BufReader::new(file))
        .read_info()
        .unwrap();
    let mut data = vec![0; reader.output_buffer_size().unwrap()];
    reader.next_frame(&mut data).unwrap();
    let inside = |v: usize| (16..48).contains(&v);
    let want: Vec<u8> = (0..64 * 64)
        .flat_map(|i| {
            let on = inside(i % 64) && inside(i / 64);
            [if on { 255 } else { 0 }; 2]
        })
        .collect();
    assert_eq!(data, want);
}

#[test]
fn the_makers_layers_are_placed_and_edited() {
    let dir = scratch();
    port_maker::run(&dir).unwrap();
    // White at half weight over black is 0.5 linear, in sRGB's curve.
    let half = ((1.055 * 0.5f64.powf(1.0 / 2.4) - 0.055) * 255.0).round() as u8;
    let mut want = b"P6 8 8 255\n".to_vec();
    let within = |v: usize, from: usize, to: usize| (from..to).contains(&v);
    for i in 0..64 {
        let (x, y) = (i % 8, i / 8);
        let code = if within(x, 3, 5) && within(y, 3, 5) {
            half
        } else if within(x, 2, 6) && within(y, 2, 6) {
            255
        } else {
            0
        };
        want.extend([code; 3]);
    }
    assert_eq!(std::fs::read(dir.join("port_maker.ppm")).unwrap(), want);
}
