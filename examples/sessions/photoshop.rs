//! What is done to a picture or a page: a mask painted, a layer moved, faded
//! and reblended, liquify, the heal and clone brushes, smudge and type.

use super::*;

/// The 24 MP photo as it is edited: fitted to the screen.
const FITTED: [u32; 2] = [2160, 1440];

/// The layers of the two pages.
const LAYERS: [u32; 2] = [10, 50];

/// The photo, fitted at uid [`FIRST`], then `rows` from `FIRST + 1`.
fn photo<const N: usize>(rows: [Json; N]) -> Res<Graph> {
    let fit = json!([{"Resample": {"width": FITTED[0], "height": FITTED[1],
        "resampler": "Lanczos3"}}, [["image", A]]]);
    nodes(Json::Array([fit].into_iter().chain(rows).collect()))
}

/// The `nth` node of the kind `is` names.
fn uid_of(graph: &Graph, nth: usize, is: fn(&NodeKind) -> bool) -> Res<Uid> {
    graph
        .nodes
        .iter()
        .filter(|n| is(&n.kind))
        .nth(nth)
        .map(|n| n.uid)
        .ok_or_else(|| PixlError::invalid("row", "no such node"))
}

/// A row over the 24 MP photo.
fn photo_row(b: &mut Bench, session: &'static str, ready: fn(Host) -> Res<Ready>) -> Res<()> {
    let res = with_pictures(resources()?, PHOTO[0], PHOTO[1]);
    for &mode in b.modes {
        let host = b.host(mode, CACHE, res.clone());
        b.row(
            session,
            format!("24 MP fitted to {}x{}", FITTED[0], FITTED[1]),
            mode,
            REALTIME,
            move || ready(host),
        );
    }
    Ok(())
}

/// Dab `i` of a hand going round the frame without lifting.
fn dab(i: usize) -> Dab {
    let t = i as f32 * 0.02;
    Dab {
        x: 0.5 + 0.35 * (t * 1.3).sin(),
        y: 0.5 + 0.3 * (t * 3.1).sin(),
        radius: 0.02,
        pressure: 1.0,
    }
}

// ── A mask painted ───────────────────────────────────────────────────────────

/// A masked grade over the photo, its mask's one stroke a dab longer each
/// frame.
fn mask_frames(host: Host) -> Res<Ready> {
    let grade = json!({"Adjustment": {"layer": {"name": "grade", "enabled": true, "mask": null,
        "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"},
        "stages": [{"space": srgb(), "ops": [{"Tone": {"highlights": -0.4, "shadows": 0.5,
            "whites": 0.0, "blacks": 0.0, "smoothing": null, "base": null}}]}]},
        "opacity": 1.0, "blend": {"mode": "Normal", "space": "LinearWorking"}}});
    let strokes = json!({"MaskStrokes": {"strokes": {"strokes": [
        {"dabs": [dab(0)], "softness": 0.4, "flow": 0.8}]}}});
    let graph = photo([
        json!([strokes, [["frame", FIRST]]]),
        json!([grade, [["backdrop", FIRST], ["mask", FIRST + 1]]]),
    ])?;
    let uid = Uid((FIRST + 1).into());
    let grow = Change::Edits(Arc::new(move |i: usize| {
        let dabs: Vec<Dab> = (0..=i).map(dab).collect();
        vec![set(uid, "/strokes/strokes/0/dabs", json!(dabs))]
    }));
    frames(host, graph, grow)
}

pub(super) fn mask_paint(b: &mut Bench) -> Res<()> {
    photo_row(b, "mask_paint", mask_frames)
}

// ── A layer in the middle of a page ──────────────────────────────────────────

/// `count` layers of fills and strokes; the middle one is a large shape a
/// pixel off its place, so it has a transform to move.
fn page(count: u32) -> Res<Graph> {
    let [w, h] = PAGE.map(|v| v as f32);
    let layers = (0..count)
        .map(|k| {
            if k == count / 2 {
                let shape = path(vec![blob(0.5 * w, 0.5 * h, 500.0)]);
                return layer(
                    json!({"Vector": {"path": shape, "fill": {"Solid": [0.9, 0.3, 0.1]},
                        "stroke": null}}),
                    json!({"transform": placed([1.0, 0.0], 1.0, 0.0)}),
                );
            }
            let x = (k % 7) as f32 / 7.0 * w + 200.0;
            let y = (k / 7) as f32 / 7.0 * h + 150.0;
            let shape = path(vec![blob(x, y, 260.0)]);
            match k % 3 {
                0 => layer(
                    json!({"Gradient": {"from": [0.9, 0.7, 0.4], "to": [0.1, 0.2, 0.5],
                        "start": [0.0, 0.0], "end": [1.0, 1.0]}}),
                    json!({"opacity": 0.3}),
                ),
                1 => layer(
                    json!({"Vector": {"path": shape, "fill": {"Solid": [0.8, 0.1, 0.5]},
                        "stroke": null}}),
                    blend("Multiply"),
                ),
                _ => layer(
                    json!({"Vector": {"path": shape, "fill": null, "stroke": stroke(12.0)}}),
                    json!({}),
                ),
            }
        })
        .collect();
    document(PAGE[0], PAGE[1], layers)
}

/// What is done to the middle layer of a page of `count`.
type LayerGesture = fn(&Graph, u32) -> Res<Change>;

/// The composite of the middle layer: a layer makes one each, bottom first.
fn middle(graph: &Graph, count: u32) -> Res<Uid> {
    uid_of(graph, (count / 2) as usize, |k| {
        matches!(k, NodeKind::Composite(_))
    })
}

fn pages(b: &mut Bench, session: &'static str, gesture: LayerGesture) -> Res<()> {
    for count in LAYERS {
        for &mode in b.modes {
            let host = b.host(mode, CACHE, resources()?);
            b.row(
                session,
                format!("{count} layers {}x{}", PAGE[0], PAGE[1]),
                mode,
                REALTIME,
                move || {
                    let graph = page(count)?;
                    let change = gesture(&graph, count)?;
                    frames(host, graph, change)
                },
            );
        }
    }
    Ok(())
}

pub(super) fn layer_move(b: &mut Bench) -> Res<()> {
    pages(b, "layer_move", |graph, _| {
        let uid = uid_of(graph, 0, |k| matches!(k, NodeKind::Transform3(_)))?;
        Ok(slider(uid, "/translate/0", 1.0, 5.0))
    })
}

pub(super) fn layer_opacity(b: &mut Bench) -> Res<()> {
    pages(b, "layer_opacity", |graph, count| {
        Ok(slider(middle(graph, count)?, "/opacity", 0.3, 0.015))
    })
}

/// The mode picked from a list; the opacity is nudged with it, so a mode
/// picked again is still a new picture.
pub(super) fn layer_blend(b: &mut Bench) -> Res<()> {
    const MODES: [&str; 6] = [
        "Multiply",
        "Screen",
        "Overlay",
        "SoftLight",
        "Darken",
        "Difference",
    ];
    pages(b, "layer_blend", |graph, count| {
        let uid = middle(graph, count)?;
        Ok(Change::Edits(Arc::new(move |i: usize| {
            vec![
                set(
                    uid,
                    "/blend",
                    json!({"mode": MODES[i % MODES.len()], "space": srgb()}),
                ),
                set(uid, "/opacity", json!(0.9 + 0.1 * place(i))),
            ]
        })))
    })
}

// ── Liquify ──────────────────────────────────────────────────────────────────

/// One push in the middle of the photo, half a pixel longer each frame, cut
/// back to the canvas as a document cuts it.
fn liquify_frames(host: Host) -> Res<Ready> {
    let push = |i: usize| [2.0 + 0.5 * i as f32, 1.0 + 0.25 * i as f32];
    let graph = photo([
        json!([{"Liquify": {"strokes": [{"dabs": [{"x": 0.5, "y": 0.5, "radius": 0.25,
            "push": push(0)}]}], "resampler": "Bilinear"}}, [["image", FIRST]]]),
        json!([{"Crop": {"rect": {"x": 0, "y": 0, "width": FITTED[0], "height": FITTED[1]}}},
            [["image", FIRST + 1]]]),
    ])?;
    let uid = Uid((FIRST + 1).into());
    let grow = Change::Edits(Arc::new(move |i: usize| {
        vec![set(uid, "/strokes/0/dabs/0/push", json!(push(i)))]
    }));
    frames(host, graph, grow)
}

pub(super) fn liquify(b: &mut Bench) -> Res<()> {
    photo_row(b, "liquify", liquify_frames)
}

// ── The heal and clone brushes ───────────────────────────────────────────────

/// Frames between one spot being set down and the next.
const SPOT_EVERY: usize = 16;

/// Retouch steps of kind `step`: the spots set down so far, and the one being
/// placed, which moves each frame.
fn spot_frames(host: Host, step: &'static str) -> Res<Ready> {
    let spot = move |x: f64, y: f64| {
        json!({ (step): {"shape": {"Circle": {"centre": {"x": x, "y": y}, "radius": 0.02}},
            "source_offset": {"x": 0.08, "y": 0.0},
            "feather": {"radius": 0.01, "edge": "Zero"}, "refine": null, "opacity": 1.0}})
    };
    let steps = move |i: usize| -> Vec<Json> {
        (0..i / SPOT_EVERY)
            .map(|k| {
                spot(
                    0.1 + 0.12 * (k % 6) as f64,
                    0.15 + 0.15 * (k / 6 % 4) as f64,
                )
            })
            .chain([spot(0.1 + 0.7 * place(i), 0.8)])
            .collect()
    };
    let graph = photo([json!([{"Retouch": {"channels": 3,
        "retouch": {"space": "LinearWorking", "steps": steps(0)}}}, [["image", FIRST]]])])?;
    let uid = Uid((FIRST + 1).into());
    let brush = Change::Edits(Arc::new(move |i: usize| {
        vec![set(uid, "/retouch/steps", Json::Array(steps(i)))]
    }));
    frames(host, graph, brush)
}

pub(super) fn heal_brush(b: &mut Bench) -> Res<()> {
    photo_row(b, "heal_brush", |host| spot_frames(host, "Heal"))
}

pub(super) fn clone_brush(b: &mut Bench) -> Res<()> {
    photo_row(b, "clone_brush", |host| spot_frames(host, "Clone"))
}

// ── Smudge ───────────────────────────────────────────────────────────────────

/// One dab a frame on a live smudge over the photo, its picture pinned on
/// the smudge node and the rectangle it changed rendered.
fn smudge_frames(mut host: Host) -> Res<Ready> {
    let normal = json!({"mode": "Normal", "space": "LinearWorking"});
    let graph = photo([
        json!([{"Smudge": {"canvas": FITTED, "strength": 0.5, "strokes": {"strokes": [
            {"dabs": [dab(0)], "softness": 0.4, "flow": 0.8}]}}}, [["backdrop", FIRST]]]),
        json!([{"Composite": {"blend": normal, "opacity": 1.0}},
            [["under", FIRST], ["over", FIRST + 1]]]),
    ])?;
    let uid = Uid((FIRST + 1).into());
    let Some(node) = graph.nodes.iter().find_map(|n| match &*n.kind {
        NodeKind::Smudge(s) => Some(s.clone()),
        _ => None,
    }) else {
        return Err(PixlError::invalid("smudge", "no smudge node"));
    };
    // The brush picks its colour up from the photo, in host memory.
    let mut fitted = graph.clone();
    fitted.outputs[0].from = Uid(FIRST.into());
    let report = host.render(
        &Arc::new(fitted),
        &["out".to_string()],
        Time::ZERO,
        None,
        &[],
    )?;
    let Some((_, Value::Image(backdrop))) = report.outputs.into_iter().next() else {
        return Err(PixlError::invalid("smudge", "no picture under the brush"));
    };
    let device = match &host.session {
        None => LiveDevice::Cpu,
        Some(session) => LiveDevice::Gpu(session.clone()),
    };
    let threads = Threads::Scoped(host.threads);
    let brush = LiveBrush::Smudge { node, backdrop };
    let mut stroke = LiveStroke::begin(brush, 0.4, 0.8, &device, None, &threads)?;
    let cache = host.cache.clone();
    let graph = host.held(graph);
    let step: Step = Box::new(move |i| {
        let update = stroke.stamp(&[dab(i)], &[], &threads, None)?;
        if update.dirty.is_empty() {
            return Ok(Vec::new());
        }
        host.cache.pin(uid, Value::Image(Arc::new(update.image)));
        host.frame(&graph, Time::ZERO, Some(update.dirty))
    });
    Ok(Ready {
        step,
        cache: Some(cache),
        heard: None,
    })
}

pub(super) fn smudge(b: &mut Bench) -> Res<()> {
    photo_row(b, "smudge", smudge_frames)
}

// ── Type ─────────────────────────────────────────────────────────────────────

/// A paragraph over the photo, a letter longer each frame.
fn type_frames(host: Host) -> Res<Ready> {
    // The made font has "A", "B" and a space.
    let typed = |i: usize| -> String { "BABA ABAB ".chars().cycle().take(i + 1).collect() };
    let at = [120.0, 120.0];
    let mut kind = text_kind(typed(0), at, 64.0);
    kind["Text"]["frames"] = json!([{"rect": [at[0], at[1], 1900.0, 1200.0], "align": "Left"}]);
    let mut graph = document(FITTED[0], FITTED[1], vec![layer(kind, json!({}))])?;
    // The layer lies over the photo, not over the document's blank canvas.
    graph.nodes.extend(photo([])?.nodes);
    let over = uid_of(&graph, 0, |k| matches!(k, NodeKind::Composite(_)))?;
    for input in graph
        .nodes
        .iter_mut()
        .filter(|n| n.uid == over)
        .flat_map(|n| &mut n.inputs)
        .filter(|input| input.port == "under")
    {
        input.from = Uid(FIRST.into());
    }
    let uid = uid_of(&graph, 0, |k| matches!(k, NodeKind::TextShape(_)))?;
    let typing = Change::Edits(Arc::new(move |i: usize| {
        vec![set(uid, "/spans/0/text", json!(typed(i)))]
    }));
    frames(host, graph, typing)
}

pub(super) fn type_text(b: &mut Bench) -> Res<()> {
    photo_row(b, "type_text", type_frames)
}
