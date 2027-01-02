//! 3D: a scene worked on through a viewport's camera, and 3D as a comp has
//! it, layers posed in depth and played under a moving camera.

use pixl_engine::graph::Curve;
use pixl_engine::graph::lower::comp::{CompOptions, graph_from_comp_with};
use pixl_engine::{Camera, LayerOrdering};

use super::*;

/// A mesh of the `k`th of three shapes, about `size` from its middle.
fn shape(k: u64, size: f64) -> Json {
    let side = 1.6 * size;
    match k % 3 {
        0 => json!({"Sphere": {"radius": size, "segments": 32, "rings": 17}}),
        1 => json!({"Box": {"size": [side, side, side]}}),
        _ => json!({"Cylinder": {"radius": size, "height": side, "segments": 32}}),
    }
}

/// `count` lit meshes, `columns` wide, turned and eight units ahead of the
/// camera. Mesh `m`'s transform is uid `FIRST + 2 + 2m`, the mesh the next.
fn meshes([w, h]: [u32; 2], count: u64, columns: u64) -> Res<Graph> {
    let down = count.div_ceil(columns);
    let mut things = Vec::new();
    let mut merged = Vec::new();
    for m in 0..count {
        let x = (m % columns) as f64 - (columns - 1) as f64 / 2.0;
        let y = (m / columns) as f64 - (down - 1) as f64 / 2.0;
        let moved = FIRST + 2 + 2 * m;
        things.push(still_transform(
            [x, y, AHEAD[2]],
            [25.0, 40.0, 0.0],
            1.0,
            [0.0; 3],
        ));
        things.push(mesh(shape(m, 0.4), moved));
        merged.push(moved + 1);
    }
    scene(w, h, things, &merged, ["None", "None"].map(Json::from))
}

// ── A scene built ────────────────────────────────────────────────────────────

/// Where the camera looks: the middle of the meshes.
const AHEAD: [f64; 3] = [0.0, 0.0, -8.0];
/// The mesh moved and recoloured: one near the middle.
const HELD: u64 = 24;
/// The first uid of the meshes added.
const ADDED: u64 = 10_000;

/// `(the row, what is done to the scene each frame)`.
type Gesture = (&'static str, fn(&Graph) -> Res<Change>);

const GESTURES: [Gesture; 4] = [
    ("orbit", |_| {
        Ok(Change::Edits(Arc::new(|i: usize| {
            let camera = Uid(FIRST.into());
            vec![
                set(camera, "/translate", json!(AHEAD)),
                set(camera, "/anchor", json!(AHEAD)),
                set(camera, "/rotate/1", json!(0.7 * (i + 1) as f64)),
            ]
        })))
    }),
    ("move a mesh", |_| {
        Ok(Change::Edits(Arc::new(|i: usize| {
            let to = json!([-4.0 + 8.0 * place(i), 0.0, -6.5]);
            vec![set(Uid((FIRST + 2 + 2 * HELD).into()), "/translate", to)]
        })))
    }),
    ("drag a colour", |_| {
        Ok(Change::Edits(Arc::new(|i: usize| {
            let to = json!([place(i), 0.3, 1.0 - place(i)]);
            let held = Uid((FIRST + 3 + 2 * HELD).into());
            vec![set(held, "/material/base_colour", to)]
        })))
    }),
    // One more each frame, in front of the others, by the edits an app makes.
    ("add a mesh", |graph| {
        let missing = || PixlError::invalid("row", "no such node");
        let node = |uid: u64| {
            let found = graph.nodes.iter().find(|n| n.uid == Uid(uid.into()));
            found.cloned().ok_or_else(missing)
        };
        let pose = node(FIRST + 2)?;
        let shapes = [node(FIRST + 3)?, node(FIRST + 5)?, node(FIRST + 7)?];
        let merge = graph
            .nodes
            .iter()
            .find(|n| matches!(*n.kind, NodeKind::SceneMerge(_)))
            .cloned()
            .ok_or_else(missing)?;
        Ok(Change::Edits(Arc::new(move |i: usize| {
            let uid = |j: usize| Uid((ADDED + 2 * j as u64).into());
            let solid = |j: usize| Uid((ADDED + 2 * j as u64 + 1).into());
            let mut moved = pose.clone();
            moved.uid = uid(i);
            let mut added = shapes[i % shapes.len()].clone();
            added.uid = solid(i);
            added.inputs = vec![Input {
                port: "transform".into(),
                from: uid(i),
            }];
            let mut with = merge.clone();
            with.inputs.extend((0..=i).map(|j| Input {
                port: "scenes".into(),
                from: solid(j),
            }));
            let at = [
                -3.0 + 0.75 * (i % 9) as f64,
                -1.5 + (i / 9 % 4) as f64,
                -7.4 + 0.2 * (i / 36) as f64,
            ];
            vec![
                Edit::AddNode {
                    node: moved,
                    index: 0,
                },
                set(uid(i), "/translate", json!(at)),
                set(uid(i), "/scale", json!([0.5, 0.5, 0.5])),
                Edit::AddNode {
                    node: added,
                    index: 0,
                },
                Edit::ReplaceNode {
                    uid: with.uid,
                    node: with,
                },
            ]
        })))
    }),
];

pub(super) fn scene_build(b: &mut Bench) -> Res<()> {
    for (name, gesture) in GESTURES {
        for &mode in b.modes {
            let host = b.host(mode, CACHE, resources()?);
            b.row(
                "scene_build",
                format!("50 meshes {}x{}, {name}", HD[0], HD[1]),
                mode,
                REALTIME,
                move || {
                    let graph = meshes(HD, 50, 10)?;
                    let change = gesture(&graph)?;
                    frames(host, graph, change)
                },
            );
        }
    }
    Ok(())
}

// ── 3D in a comp ─────────────────────────────────────────────────────────────

/// `graph` with the camera pose `pose` swinging about `from` by `by` on each
/// axis, as sines of the time.
fn drifting(graph: &Graph, pose: Uid, from: [f64; 3], by: [f64; 3]) -> Res<Graph> {
    let edits: Vec<Edit> = [2.1, 1.3, 0.9]
        .into_iter()
        .enumerate()
        .map(|(axis, rate)| Edit::SetCurve {
            uid: pose,
            path: format!("/translate/{axis}"),
            curve: Some(Curve::Expr {
                source: format!("{} + {} * sin(time * {rate})", from[axis], by[axis]),
                seed: 0,
                inputs: Vec::new(),
            }),
        })
        .collect();
    Ok(apply_edits(graph, &edits)?.0)
}

/// A comp's `transform4` (column-major): turned `degrees` about the upright
/// line at `x`, that line `depth` into the screen.
fn swung(x: f32, depth: f32, degrees: f32) -> [f32; 16] {
    let (s, c) = degrees.to_radians().sin_cos();
    [
        c,
        0.0,
        -s,
        0.0, // column 0
        0.0,
        1.0,
        0.0,
        0.0, // column 1
        s,
        0.0,
        c,
        0.0, // column 2
        x * (1.0 - c),
        0.0,
        depth + s * x,
        1.0, // column 3
    ]
}

/// A layer of a comp: where it is in the canvas (`change`, as [`layer`]
/// takes it), where it is in depth and how far it moves in two seconds.
struct Posed {
    kind: Json,
    change: Json,
    depth: Option<f32>,
    transform4: Option<[f32; 16]>,
    moves: Option<[f32; 2]>,
}

/// Pictures, shapes and text posed in depth on a canvas of `size`, bottom
/// first, through a camera that drifts.
fn posed(size: [u32; 2], ordering: LayerOrdering) -> Res<Graph> {
    let [w, h] = size.map(|v| v as f32);
    let picture = json!({"Image": {"source": {"PngBytes": png()?}, "resampler": "Bilinear"}});
    let vector = |x: f32, y: f32, r: f32, colour: [f32; 3]| {
        json!({"Vector": {"path": path(vec![blob(x, y, r)]), "fill": {"Solid": colour},
            "stroke": stroke(h / 100.0)}})
    };
    let at_depth = |kind: Json, depth: f32, moves: [f32; 2]| Posed {
        kind,
        change: json!({}),
        depth: Some(depth),
        transform4: None,
        moves: Some(moves),
    };
    let turned = |kind: Json, transform4: [f32; 16]| Posed {
        kind,
        change: json!({}),
        depth: None,
        transform4: Some(transform4),
        moves: None,
    };
    let ground = json!({"Gradient": {"from": [0.1, 0.1, 0.2], "to": [0.4, 0.3, 0.2],
        "start": [0.0, 0.0], "end": [1.0, 1.0]}});
    let layers = [
        // Behind everything, grown so its edges stay out of sight.
        Posed {
            kind: ground,
            change: json!({"transform": placed([-0.2 * w, -0.2 * h], 1.4, 0.0)}),
            depth: Some(0.5 * h),
            transform4: None,
            moves: None,
        },
        Posed {
            change: json!({"transform": placed([0.08 * w, 0.12 * h], w / 1200.0, -6.0)}),
            ..at_depth(picture.clone(), 0.2 * h, [0.1 * w, 0.0])
        },
        turned(
            vector(0.7 * w, 0.4 * h, 0.3 * h, [0.8, 0.1, 0.3]),
            swung(0.7 * w, 0.1 * h, 35.0),
        ),
        Posed {
            change: json!({"transform": placed([0.5 * w, 0.5 * h], w / 1600.0, 8.0)}),
            ..at_depth(picture, -0.05 * h, [-0.1 * w, -0.1 * h])
        },
        turned(
            vector(0.3 * w, 0.65 * h, 0.22 * h, [0.1, 0.6, 0.8]),
            swung(0.3 * w, -0.1 * h, -35.0),
        ),
        at_depth(
            vector(0.55 * w, 0.75 * h, 0.12 * h, [0.9, 0.8, 0.1]),
            -0.15 * h,
            [0.2 * w, -0.2 * h],
        ),
        turned(
            text_kind("AB BA AB".into(), [0.15 * w, 0.1 * h], 0.12 * h),
            swung(0.4 * w, -0.2 * h, 20.0),
        ),
        at_depth(
            text_kind("BABA ABAB".into(), [0.1 * w, 0.85 * h], 0.06 * h),
            -0.25 * h,
            [0.25 * w, 0.0],
        ),
    ];
    let layers: Vec<Json> = layers
        .into_iter()
        .enumerate()
        .map(|(k, p)| {
            let offset = p.moves.map(|to| moving(json!([0.0, 0.0]), json!(to)));
            json!({"name": format!("layer{k}"), "kind": {"Document": layer(p.kind, p.change)},
                "parent": null, "matte": null, "depth": p.depth, "transform4": p.transform4,
                "animation": {"opacity": null, "offset": offset, "scale": null,
                    "rotation_degrees": null},
                "expressions": [], "motion_blur": null, "enabled": true})
        })
        .collect();
    let comp: Comp = stated(json!({"name": "posed", "width": size[0], "height": size[1],
        "layers": layers, "ordering": ordering}))?;
    let focal = 1.5 * h;
    let options = CompOptions {
        camera: Some(Camera {
            focal_px: focal,
            position: [0.0; 3],
            rotation_degrees: None,
            depth_of_field: None,
            animation: None,
        }),
        audio: None,
        master: None,
        cuts: None,
        shadows: None,
    };
    let graph = out_of(
        graph_from_comp_with(&comp, &CompLibrary::default(), Uid(0), &options)?,
        "image",
    );
    let pose = graph
        .nodes
        .iter()
        .find(|n| matches!(*n.kind, NodeKind::Camera(_)))
        .and_then(|n| n.inputs.first())
        .ok_or_else(|| PixlError::invalid("row", "no camera"))?
        .from;
    let [w, h] = size.map(f64::from);
    // The eye in the world: in front of the canvas's middle, y up.
    let eye = [w / 2.0, -h / 2.0, f64::from(focal)];
    drifting(&graph, pose, eye, [0.08 * w, 0.05 * h, 0.2 * h])
}

/// The uid of the composite that lays the meshes over a comp.
const OVER: u64 = 5000;

/// Six lit meshes under a drifting camera of their own, laid over `comp`: a
/// comp has no layer for a scene, so it is done in the graph.
fn under_meshes(mut comp: Graph, size: [u32; 2]) -> Res<Graph> {
    let solid = meshes(size, 6, 3)?;
    let solid = drifting(&solid, Uid(FIRST.into()), [0.0; 3], [0.8, 0.5, 1.0])?;
    let mut inputs = Vec::new();
    for (port, graph) in [("under", &comp), ("over", &solid)] {
        inputs.extend(graph.outputs.iter().map(|o| Input {
            port: port.into(),
            from: o.from,
        }));
    }
    let over = Uid(OVER.into());
    comp.nodes.extend(solid.nodes);
    comp.nodes.push(Node {
        uid: over,
        name: String::new(),
        kind: stated(
            json!({"Composite": {"blend": {"mode": "Normal", "space": "LinearWorking"},
            "opacity": 1.0}}),
        )?,
        curves: Vec::new(),
        inputs,
    });
    for output in &mut comp.outputs {
        output.from = over;
    }
    Ok(comp)
}

/// `(the row, how the layers cover each other, whether a mesh scene lies
/// over them)`.
const COMPS: [(&str, LayerOrdering, bool); 3] = [
    ("painter", LayerOrdering::Painter, false),
    ("depth sorted", LayerOrdering::DepthSorted, false),
    ("painter, lit meshes", LayerOrdering::Painter, true),
];

pub(super) fn comp_3d(b: &mut Bench) -> Res<()> {
    // 1080p is held to 30 frames a second, not playback's 60.
    for (size, spec) in [(HD, budgeted(HZ30)), (UHD, playback(UHD))] {
        for (name, ordering, lit) in COMPS {
            for &mode in b.modes {
                let host = b.host(mode, CACHE, resources()?);
                b.row(
                    "comp_3d",
                    format!("{}x{} {name}", size[0], size[1]),
                    mode,
                    spec,
                    move || {
                        let mut graph = posed(size, ordering)?;
                        if lit {
                            graph = under_meshes(graph, size)?;
                        }
                        frames(host, graph, Change::Play { first: 0, fps: 30 })
                    },
                );
            }
        }
    }
    Ok(())
}
