//! The packers of the nodes that make a picture from pictures: the frame
//! effects, the keys, and what blends or picks between frames. A table the
//! CPU makes in f64 or 64-bit words (a noise's cells, a glitch's rows) is made
//! here by the same function and uploaded.

use super::kernels::{
    Basis, Buf, GpuCx, GpuKernel, GpuWork, Layout, Shape, Step, cut, cut_layout, cut_of, i32_of,
    painted, step, table,
};
use super::spec::{
    BLUR_IMAGE, FOCUS_STACK, FRACTAL_NOISE, GLITCH, GLOW, GREY, KEYER, LENS_FLARE, LIGHT_RAYS,
    MERGE_HDR, TEMPORAL_DENOISE,
};
use crate::color::detail::gaussian_reach;
use crate::color::pixlrgb;
use crate::error::PixlError;
use crate::expr::{hash64, mix};
use crate::graph::nodes::effects::{
    FrameEffect,
    fractal_noise::{FractalNoise, cell},
    glitch::Glitch,
    glow::Glow,
    lens_flare::LensFlare,
    light_rays::LightRays,
};
use crate::graph::nodes::motion::{chroma_key::ChromaKey, keyer::Keyer};
use crate::graph::nodes::multi::{focus_stack::FocusStack, merge_hdr::MergeHdr};
use crate::graph::nodes::pipeline::{channels::Channels, plane_image::PlaneImage};
use crate::graph::nodes::time::temporal_denoise::TemporalDenoise;
use crate::graph::{ColourState, Referred};
use crate::keying::{KeyerParams, dominant};

/// The frame an effect states its fractions of.
fn frame_of(cx: &GpuCx) -> Result<crate::graph::Rect, PixlError> {
    cx.plan
        .input_extent(0)
        .ok_or_else(|| PixlError::invariant(cx.field, "no image"))
}

pub(crate) fn channels(c: &Channels, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, ch, _, _) = cx.image(0)?;
    if ch == c.channels {
        return cut_of(cx, 0);
    }
    if ch != 1 {
        return Err(PixlError::invalid(
            "inputs",
            "a colour picture reduced to grey is a conversion — state pixel.channels for the picture's own colour channels",
        ));
    }
    let output = match cut_layout(s, cx.out) {
        Layout::Image {
            alpha,
            colour,
            basis,
            ..
        } => Layout::Image {
            channels: 3,
            alpha,
            colour,
            basis,
        },
        plane @ Layout::Plane { .. } => plane,
    };
    let grey = step(
        &GREY,
        Buf::Output,
        [Some(Buf::Input(k)), None, None],
        GREY.pack(),
    )?;
    Ok(GpuWork::one(output, grey))
}

pub(crate) fn plane_image(_: &PlaneImage, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s) = cx.plane(0)?;
    let output = Layout::Image {
        channels: 1,
        alpha: cx.out.intersect(s.rect) != cx.out,
        colour: ColourState {
            headroom_nits: None,
            referred: Referred::Display,
            unbounded: false,
        },
        basis: Basis::WORKING,
    };
    let grey = step(
        &GREY,
        Buf::Output,
        [Some(Buf::Input(k)), None, None],
        GREY.pack(),
    )?;
    Ok(GpuWork::one(output, grey))
}

/// `clipfx::chroma_key` alone, or under the keyer's stack.
enum Stack {
    Key,
    Keyer,
}

fn key(p: &KeyerParams, stack: Stack, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, s, _, _, colour) = cx.image(0)?;
    let output = painted(colour, true);
    let (background, wrap) = p
        .light_wrap
        .map_or(([0.0; 3], 0.0), |w| (w.background, w.strength));
    let passes = match stack {
        Stack::Key => 1,
        Stack::Keyer => 2,
    };
    let mut steps = Vec::new();
    for pass in 0..passes {
        let fields = KEYER
            .pack()
            .u("pass", pass)
            .u("stack", passes - 1)
            .v3("key", p.key_colour)
            .u("dominant", dominant(p.key_colour) as u32)
            .f("tolerance", p.tolerance)
            .f("softness", p.softness)
            .f("spill", p.spill_suppression)
            .f("cleanup", p.edge_cleanup)
            .v3("background", background)
            .f("wrap", wrap)
            .f("grain", p.grain_sigma)
            .u("seed", p.seed);
        let from = (pass == 0).then_some(Buf::Input(k));
        steps.push(Step::Kernel(step(
            &KEYER,
            Buf::Work(0),
            [from, None, None],
            fields,
        )?));
    }
    steps.push(Step::Kernel(cut(Buf::Work(0), Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![Shape {
            rect: s.rect,
            layout: output,
        }],
        scratch: s.rect.pixels() as u64,
        steps,
        ..GpuWork::of(output)
    }))
}

pub(crate) fn chroma_key(c: &ChromaKey, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let p = KeyerParams {
        key_colour: c.key,
        tolerance: c.tolerance,
        softness: c.softness,
        spill_suppression: 0.0,
        edge_cleanup: 0.0,
        light_wrap: None,
        grain_sigma: 0.0,
        seed: 0,
    };
    key(&p, Stack::Key, cx)
}

pub(crate) fn keyer(k: &Keyer, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    key(&k.settings.params(), Stack::Keyer, cx)
}

pub(crate) fn temporal_denoise(t: &TemporalDenoise, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (now, s, ch, _, _) = cx.image(0)?;
    let (was, _, before, _, _) = cx.image(1)?;
    if ch != before {
        return Err(PixlError::invalid(
            "inputs",
            "the frames differ in channel count",
        ));
    }
    let output = match cut_layout(s, cx.out) {
        Layout::Image {
            channels,
            alpha,
            colour,
            ..
        } => Layout::Image {
            channels,
            alpha,
            colour,
            basis: Basis::WORKING,
        },
        plane @ Layout::Plane { .. } => plane,
    };
    let fields = TEMPORAL_DENOISE
        .pack()
        .f("strength", t.strength)
        .f("variance", t.sigma * t.sigma);
    Ok(GpuWork::one(
        output,
        step(
            &TEMPORAL_DENOISE,
            Buf::Output,
            [Some(Buf::Input(now)), Some(Buf::Input(was)), None],
            fields,
        )?,
    ))
}

/// The frames on port 0, one rectangle and channel count (`channels`, or
/// the first's).
fn frames(cx: &GpuCx, channels: Option<u8>) -> Result<(Shape, Vec<(usize, Shape)>), PixlError> {
    let all: Vec<(usize, Shape)> = cx
        .inputs
        .iter()
        .enumerate()
        .filter(|(_, (p, _))| *p == 0)
        .map(|(k, (_, s))| (k, *s))
        .collect();
    let Some(&(_, first)) = all.first() else {
        return Err(PixlError::invariant(cx.field, "no frames"));
    };
    let want = channels.map_or(first.layout.channels(), u32::from);
    for (k, (_, s)) in all.iter().enumerate() {
        let field = format!("frames[{k}]");
        if s.rect != first.rect {
            return Err(PixlError::invalid(
                &field,
                "every frame has frame 0's rectangle",
            ));
        }
        if s.layout.channels() != want {
            return Err(PixlError::invalid(
                &field,
                format!(
                    "has {} channels; this node needs {want}",
                    s.layout.channels()
                ),
            ));
        }
    }
    Ok((first, all))
}

pub(crate) fn merge_hdr(m: &MergeHdr, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (_, all) = frames(cx, Some(3))?;
    let pass = |pass: u32, [x, y]: [i32; 2], ev: f32, from: Option<Buf>| {
        // A shift past any canvas reads nothing; the bound keeps the
        // subtraction in 32 bits.
        let held = |v: i32| v.clamp(-(1 << 30), 1 << 30);
        step(
            &MERGE_HDR,
            Buf::Output,
            [from, None, None],
            MERGE_HDR
                .pack()
                .u("pass", pass)
                .i("shift_x", held(x))
                .i("shift_y", held(y))
                .f("inverse_exposure", f32::powf(0.5, ev)),
        )
        .map(Step::Kernel)
    };
    let mut steps = vec![pass(0, [0; 2], 0.0, None)?];
    for ((k, _), f) in all.iter().zip(&m.frames) {
        steps.push(pass(1, f.shift_px, f.exposure_ev, Some(Buf::Input(*k)))?);
    }
    steps.push(pass(2, [0; 2], 0.0, None)?);
    let colour = ColourState {
        headroom_nits: Some(m.headroom_nits),
        referred: Referred::Scene,
        unbounded: true,
    };
    Ok(GpuKernel::Work(GpuWork {
        scratch: 6 * cx.out.pixels() as u64,
        steps,
        ..GpuWork::of(painted(colour, false))
    }))
}

pub(crate) fn focus_stack(_: &FocusStack, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (first, all) = frames(cx, None)?;
    let output = match first.layout {
        Layout::Image {
            channels, colour, ..
        } => Layout::Image {
            channels,
            alpha: all.iter().any(|(_, s)| s.layout.has_alpha()),
            colour,
            basis: Basis::WORKING,
        },
        plane @ Layout::Plane { .. } => plane,
    };
    let mut steps = Vec::new();
    for (n, (k, _)) in all.iter().enumerate() {
        for pass in 0..2 {
            steps.push(Step::Kernel(step(
                &FOCUS_STACK,
                Buf::Work(0),
                [Some(Buf::Input(*k)), None, None],
                FOCUS_STACK
                    .pack()
                    .u("pass", pass)
                    .u("first", u32::from(n == 0))
                    .v3("luma", pixlrgb::luma()),
            )?));
        }
    }
    steps.push(Step::Kernel(cut(Buf::Work(0), Buf::Output)?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![Shape {
            rect: first.rect,
            layout: output,
        }],
        scratch: 2 * first.rect.pixels() as u64,
        steps,
        ..GpuWork::of(output)
    }))
}

pub(crate) fn fractal_noise(f: &FractalNoise, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let f = f.at(cx.plan.scale);
    let (k, _, _, alpha, colour) = cx.image(0)?;
    let frame = frame_of(cx)?;
    let seeds = f.seeds(cx.plan.at);
    let amps: Vec<f64> = (0..seeds.len())
        .scan(1.0, |a, _| {
            let now = *a;
            *a *= f64::from(f.gain);
            Some(now)
        })
        .collect();
    let norm: f64 = amps.iter().sum();
    let mut list: Vec<u32> = amps.iter().map(|a| ((a / norm) as f32).to_bits()).collect();
    let mut frequency = 1.0f64;
    for seed in &seeds {
        let place = |v: i64| cell(v as f64 / f64::from(f.scale) * frequency);
        let mut put = |keys: [u64; 2], fade: f64| {
            list.extend(keys.iter().flat_map(|h| [*h as u32, (*h >> 32) as u32]));
            list.push((fade as f32).to_bits());
        };
        for x in 0..i64::from(cx.out.width) {
            let (i, u) = place(cx.out.x + x - frame.x);
            let h = |i: i64| mix(&[*seed, i as u64]);
            put([h(i), h(i.wrapping_add(1))], u);
        }
        for y in 0..i64::from(cx.out.height) {
            let (j, v) = place(cx.out.y + y - frame.y);
            put([hash64(j as u64), hash64(j.wrapping_add(1) as u64)], v);
        }
        frequency *= 2.0;
    }
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &FRACTAL_NOISE,
            Buf::Output,
            [Some(Buf::Input(k)), Some(Buf::Upload(0)), None],
            FRACTAL_NOISE.pack().u("octaves", seeds.len() as u32),
        )?)],
        ..GpuWork::of(painted(colour, alpha))
    }))
}

pub(crate) fn glitch(g: &Glitch, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, _, _, alpha, colour) = cx.image(0)?;
    let frame = frame_of(cx)?;
    let (split, rows) = g.rows(cx.out, frame);
    let list = rows
        .iter()
        .flat_map(|r| [u32::from(r.is_some()), r.unwrap_or(0) as i32 as u32])
        .collect();
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(list),
        steps: vec![Step::Kernel(step(
            &GLITCH,
            Buf::Output,
            [Some(Buf::Input(k)), Some(Buf::Upload(0)), None],
            GLITCH
                .pack()
                .i("split", i32_of(split)?)
                .i("frame_x", i32_of(frame.x)?)
                .i("frame_w", i32_of(frame.width.into())?),
        )?)],
        ..GpuWork::of(painted(colour, alpha))
    }))
}

pub(crate) fn light_rays(l: &LightRays, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let l = l.at(cx.plan.scale);
    let (k, _, _, alpha, colour) = cx.image(0)?;
    let (taps, by) = l.taps();
    let fields = LIGHT_RAYS
        .pack()
        .u("taps", taps as u32)
        .v2("step", by.map(|v| v as f32))
        .f("strength", l.strength);
    Ok(GpuWork::one(
        painted(colour, alpha),
        step(
            &LIGHT_RAYS,
            Buf::Output,
            [Some(Buf::Input(k)), None, None],
            fields,
        )?,
    ))
}

pub(crate) fn lens_flare(l: &LensFlare, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let (k, _, _, alpha, colour) = cx.image(0)?;
    let frame = frame_of(cx)?;
    let (x, y) = l.light_pixel(frame);
    let discs = l.discs(frame);
    let fields = LENS_FLARE
        .pack()
        .u("ghosts", discs.len() as u32)
        .i("light_x", i32_of(x)?)
        .i("light_y", i32_of(y)?)
        .i("frame_x", i32_of(frame.x)?)
        .i("frame_y", i32_of(frame.y)?)
        .v3("luma", pixlrgb::luma());
    Ok(GpuKernel::Work(GpuWork {
        uploads: table(
            discs
                .iter()
                .flatten()
                .map(|v| (*v as f32).to_bits())
                .collect(),
        ),
        steps: vec![Step::Kernel(step(
            &LENS_FLARE,
            Buf::Output,
            [Some(Buf::Input(k)), Some(Buf::Upload(0)), None],
            fields,
        )?)],
        ..GpuWork::of(painted(colour, alpha))
    }))
}

/// `detail::blurred` of `from` into `to` through `by`, three buffers of one
/// shape.
pub(super) fn blur(sigma: f32, [from, by, to]: [Buf; 3]) -> Result<[Step; 2], PixlError> {
    let r = gaussian_reach(sigma) as i64;
    let s2 = 2.0 * f64::from(sigma) * f64::from(sigma);
    let total: f64 = (-r..=r).map(|j| (-((j * j) as f64) / s2).exp()).sum();
    let along = |axis: u32, from: Buf, to: Buf| {
        step(
            &BLUR_IMAGE,
            to,
            [Some(from), None, None],
            BLUR_IMAGE
                .pack()
                .u("axis", axis)
                .i("radius", r as i32)
                .f("two_sigma_squared", s2 as f32)
                .f("total", total as f32),
        )
        .map(Step::Kernel)
    };
    Ok([along(0, from, by.clone())?, along(1, by, to)?])
}

pub(crate) fn glow(g: &Glow, cx: &GpuCx) -> Result<GpuKernel, PixlError> {
    let g = g.at(cx.plan.scale);
    let (k, s, _, alpha, colour) = cx.image(0)?;
    let mut steps = Vec::from(blur(g.radius, [Buf::Input(k), Buf::Work(0), Buf::Work(1)])?);
    steps.push(Step::Kernel(step(
        &GLOW,
        Buf::Output,
        [Some(Buf::Input(k)), Some(Buf::Work(1)), None],
        GLOW.pack()
            .f("strength", g.strength)
            .u("tinted", u32::from(g.colour.is_some()))
            .v3("colour", g.colour.unwrap_or([0.0; 3]))
            .v3("luma", pixlrgb::luma()),
    )?));
    Ok(GpuKernel::Work(GpuWork {
        buffers: vec![s, s],
        steps,
        ..GpuWork::of(painted(colour, alpha))
    }))
}
