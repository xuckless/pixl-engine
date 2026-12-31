//! Shadings as pictures (ISO 32000-1 §8.7.4.5): every type, each pixel's
//! colour computed at its centre. Axial and radial ones whose ends extend are
//! gradients instead (`ops.rs`), which stay editable.

use super::Mat;
use super::colour::{self, Converter, Cs, Fail};
use crate::cancel::Cancel;
use crate::error::PixlError;
use crate::pdf::function::{Budget, Function};
use crate::pdf::{Dict, Object, PdfFile};

/// The most vertices and patches one mesh may have.
const MAX_VERTICES: usize = 1 << 20;
/// A patch is drawn as this many quadrilaterals each way.
const PATCH_STEPS: usize = 16;
/// How finely a function of one input is tabled; between entries it is linear.
const TABLE: usize = 4096;
/// Rows coloured at once.
const BAND: usize = 32;

/// A point of a mesh, in canvas pixels, and its colour: the shading's
/// components, or its function's one input.
#[derive(Debug, Clone)]
struct Vertex {
    at: [f64; 2],
    colour: Vec<f64>,
}

#[derive(Debug)]
enum Kind {
    /// The function's own plane: canvas to its domain.
    Plane {
        back: Mat,
        domain: [[f64; 2]; 2],
    },
    Axial {
        ends: [[f64; 2]; 2],
    },
    Radial {
        ends: [[f64; 3]; 2],
    },
    Mesh(Vec<[Vertex; 3]>),
}

/// A shading ready to be drawn.
#[derive(Debug)]
pub(super) struct Shading {
    kind: Kind,
    cs: std::rc::Rc<Cs>,
    functions: Vec<Function>,
    /// Of the one input.
    domain: [f64; 2],
    extend: [bool; 2],
    /// Canvas pixels to the shading's space.
    back: Mat,
    /// Nothing is drawn past it, in the shading's space.
    bounds: Option<[f64; 4]>,
    /// What a pattern shows where the shading does not reach.
    background: Option<Vec<f64>>,
}

type Read<T> = Result<Result<T, String>, PixlError>;

/// `a` before `b` undone.
fn inverse(m: Mat) -> Option<Mat> {
    let (d, m) = (m.det(), m.0);
    if d == 0.0 || !d.is_finite() {
        return None;
    }
    let (a, b, c, e) = (m[3] / d, -m[1] / d, -m[2] / d, m[0] / d);
    Some(Mat([
        a,
        b,
        c,
        e,
        -(m[4] * a + m[5] * c),
        -(m[4] * b + m[5] * e),
    ]))
}

impl Shading {
    /// Read the shading `sh`, whose space `m` takes to the canvas. A pattern
    /// has a background; the `sh` operator ignores it.
    pub(super) fn read(
        file: &mut PdfFile,
        sh: &Object,
        m: Mat,
        spaces: &Dict,
        pattern: bool,
    ) -> Read<Shading> {
        let sh = file.resolve(sh)?;
        let Some(d) = sh.dict().cloned() else {
            return Ok(Err("a shading that is not a dictionary".into()));
        };
        let numbers = |file: &mut PdfFile, key: &str| match d.get(key) {
            Some(o) => file.numbers(o),
            None => Ok(Vec::new()),
        };
        let int = |file: &mut PdfFile, key: &str| {
            Ok::<_, PixlError>(file.get_key(&d, key)?.and_then(|o| o.int()).unwrap_or(0))
        };
        let Some(cs) = file.get_key(&d, "ColorSpace")? else {
            return Ok(Err("a shading with no ColorSpace".into()));
        };
        let cs = colour::parse(file, &cs, spaces, 0)?;
        let mut functions = Vec::new();
        let mut budget = Budget::default();
        match file.get_key(&d, "Function")? {
            Some(Object::Array(a)) => {
                if a.len() != 1 && a.len() != cs.components() {
                    return Ok(Err(format!(
                        "a shading of {} functions in a space of {} components",
                        a.len(),
                        cs.components()
                    )));
                }
                for f in &a {
                    functions.push(Function::parse(file, f, &mut budget)?);
                }
            }
            Some(f) => functions.push(Function::parse(file, &f, &mut budget)?),
            None => {}
        }
        if let Some(why) = functions.iter().find_map(Function::unsupported) {
            return Ok(Err(format!("a shading whose function is {why}")));
        }
        let Some(back) = inverse(m) else {
            return Ok(Err("a shading under a transform with no area".into()));
        };
        let domain = numbers(file, "Domain")?;
        let pair = |k: usize| match domain.get(2 * k..2 * k + 2) {
            Some(d) => [d[0], d[1]],
            None => [0.0, 1.0],
        };
        // A mesh states no /Domain: its function is read over the range its
        // /Decode gives the parameter.
        let mut along = pair(0);
        let kind = int(file, "ShadingType")?;
        let takes = if kind == 1 { 2 } else { 1 };
        if functions.iter().any(|f| f.inputs() != takes) || (kind < 4 && functions.is_empty()) {
            return Ok(Err(format!(
                "a shading of type {kind} whose functions do not take {takes} inputs"
            )));
        }
        let coords = numbers(file, "Coords")?;
        let kind = match (kind, coords.as_slice()) {
            (1, _) => {
                let own = numbers(file, "Matrix")?;
                let own = <[f64; 6]>::try_from(own).map_or(Mat::IDENTITY, Mat);
                let Some(back) = inverse(own.then(m)) else {
                    return Ok(Err("a shading under a transform with no area".into()));
                };
                Kind::Plane {
                    back,
                    domain: [pair(0), pair(1)],
                }
            }
            (2, [a, b, c, d]) => Kind::Axial {
                ends: [[*a, *b], [*c, *d]],
            },
            (3, [a, b, r, c, d, s]) => Kind::Radial {
                ends: [[*a, *b, *r], [*c, *d, *s]],
            },
            (4..=7, _) => {
                let Object::Stream(s) = &sh else {
                    return Ok(Err("a mesh shading that is not a stream".into()));
                };
                let bits = [
                    int(file, "BitsPerCoordinate")?,
                    int(file, "BitsPerComponent")?,
                    int(file, "BitsPerFlag")?,
                ];
                let decode = numbers(file, "Decode")?;
                let row = int(file, "VerticesPerRow")?;
                let components = if functions.is_empty() {
                    cs.components()
                } else {
                    1
                };
                if let (false, Some(&[a, b])) = (functions.is_empty(), decode.get(4..6)) {
                    along = [a, b];
                }
                let data = file.stream_bytes(s)?;
                match mesh(&data, kind, bits, &decode, components, row, m) {
                    Ok(t) => Kind::Mesh(t),
                    Err(why) => return Ok(Err(why)),
                }
            }
            (2 | 3, _) => return Ok(Err("a shading with the wrong number of /Coords".into())),
            (n, _) => return Ok(Err(format!("a shading of type {n}"))),
        };
        let extend = match file.get_key(&d, "Extend")? {
            Some(Object::Array(a)) => {
                let on = |k: usize| matches!(a.get(k), Some(Object::Bool(true)));
                [on(0), on(1)]
            }
            _ => [false; 2],
        };
        Ok(Ok(Shading {
            kind,
            functions,
            domain: along,
            extend,
            back,
            bounds: <[f64; 4]>::try_from(numbers(file, "BBox")?).ok(),
            background: Some(numbers(file, "Background")?)
                .filter(|b| pattern && b.len() == cs.components() && !b.is_empty()),
            cs,
        }))
    }

    /// The ends of an axial shading (radius 0) or a radial one from a point
    /// outwards, when a gradient that goes on past both ends draws it
    /// exactly under `m`: circles and right angles stay what they are.
    pub(super) fn gradient(&self, m: Mat) -> Option<([f64; 2], [f64; 2], f64)> {
        let [a, b, c, d, ..] = m.0;
        let size = a.hypot(b).max(c.hypot(d));
        let even = (a.hypot(b) - c.hypot(d)).abs() < 1e-6 * size
            && (a * c + b * d).abs() < 1e-6 * size * size;
        if !even || self.extend != [true; 2] || self.bounds.is_some() || self.background.is_some() {
            return None;
        }
        match &self.kind {
            Kind::Axial { ends: [from, to] } => Some((m.apply(*from), m.apply(*to), 0.0)),
            Kind::Radial { ends: [from, to] }
                if from[2] == 0.0 && from[..2] == to[..2] && to[2] > 0.0 =>
            {
                let at = m.apply([to[0], to[1]]);
                Some((at, at, to[2] * m.scale_mag()))
            }
            Kind::Radial { .. } | Kind::Plane { .. } | Kind::Mesh(_) => None,
        }
    }

    /// The colours along the one input, `steps + 1` of them in linear PixlRGB.
    pub(super) fn ramp(&self, conv: &Converter, steps: usize) -> Result<Vec<f32>, Fail> {
        let mut comps = Vec::new();
        for i in 0..=steps {
            let t = self.domain[0] + (self.domain[1] - self.domain[0]) * i as f64 / steps as f64;
            for f in &self.functions {
                comps.extend(f.eval(&[t]));
            }
        }
        self.linear(conv, &comps, steps + 1)
    }

    fn linear(&self, conv: &Converter, comps: &[f64], n: usize) -> Result<Vec<f32>, Fail> {
        if comps.len() != n * self.cs.components() {
            return Err(Fail::Skip(
                "a shading whose function does not make its colour space's components".into(),
            ));
        }
        conv.linear_many(&self.cs, comps, n)
    }

    /// Straight RGBA in linear PixlRGB over a `w × h` canvas.
    pub(super) fn draw(
        &self,
        (w, h): (u32, u32),
        conv: &Converter,
        cancel: Cancel,
    ) -> Result<Vec<f32>, Fail> {
        let (w, h) = (w as usize, h as usize);
        // What a pixel's colour is given by, and whether it has one.
        let k = match &self.kind {
            Kind::Plane { .. } => 2,
            Kind::Axial { .. } | Kind::Radial { .. } => 1,
            Kind::Mesh(t) => t.first().map_or(1, |t| t[0].colour.len()),
        };
        let table = match &self.kind {
            Kind::Plane { .. } => None,
            Kind::Axial { .. } | Kind::Radial { .. } | Kind::Mesh(_)
                if !self.functions.is_empty() =>
            {
                Some(self.ramp(conv, TABLE)?)
            }
            Kind::Axial { .. } | Kind::Radial { .. } | Kind::Mesh(_) => None,
        };
        let ground = match &self.background {
            Some(c) => {
                let c = self.linear(conv, c, 1)?;
                [c[0], c[1], c[2], 1.0]
            }
            None => [0.0; 4],
        };
        let mut out: Vec<f32> = ground.repeat(w * h);
        for (band, rows) in out.chunks_mut(BAND * w * 4).enumerate() {
            cancel.check("pdf import").map_err(Fail::Refuse)?;
            let first = band * BAND;
            let n = rows.len() / 4;
            let mut by = vec![0f64; n * k];
            let mut has = vec![false; n];
            match &self.kind {
                Kind::Mesh(triangles) => {
                    for t in triangles {
                        fill(t, (w, first, n / w), &mut by, &mut has);
                    }
                }
                Kind::Plane { .. } | Kind::Axial { .. } | Kind::Radial { .. } => {
                    for i in 0..n {
                        let at = [(i % w) as f64 + 0.5, (first + i / w) as f64 + 0.5];
                        if let Some(v) = self.input(at) {
                            by[i * k..(i + 1) * k].copy_from_slice(&v[..k]);
                            has[i] = true;
                        }
                    }
                }
            }
            if let Some([x0, y0, x1, y1]) = self.bounds {
                for (i, has) in has.iter_mut().enumerate() {
                    let p = [(i % w) as f64 + 0.5, (first + i / w) as f64 + 0.5];
                    let [x, y] = self.back.apply(p);
                    *has &=
                        x >= x0.min(x1) && x <= x0.max(x1) && y >= y0.min(y1) && y <= y0.max(y1);
                }
            }
            let mine: Vec<usize> = (0..n).filter(|i| has[*i]).collect();
            if mine.is_empty() {
                continue;
            }
            let colours = match &table {
                Some(table) => mine
                    .iter()
                    .flat_map(|i| {
                        let [t0, t1] = self.domain;
                        let t = if t1 == t0 {
                            0.0
                        } else {
                            (by[*i] - t0) / (t1 - t0)
                        };
                        let e = t.clamp(0.0, 1.0) * TABLE as f64;
                        let at = (e as usize).min(TABLE - 1);
                        let f = (e - at as f64) as f32;
                        [0, 1, 2].map(|c| table[at * 3 + c] * (1.0 - f) + table[at * 3 + 3 + c] * f)
                    })
                    .collect(),
                None => {
                    let mut comps = Vec::with_capacity(mine.len() * self.cs.components());
                    for i in &mine {
                        let v = &by[i * k..(i + 1) * k];
                        if self.functions.is_empty() {
                            comps.extend_from_slice(v);
                        }
                        for f in &self.functions {
                            comps.extend(f.eval(v));
                        }
                    }
                    self.linear(conv, &comps, mine.len())?
                }
            };
            for (i, c) in mine.iter().zip(colours.as_chunks::<3>().0) {
                rows[i * 4..i * 4 + 3].copy_from_slice(c);
                rows[i * 4 + 3] = 1.0;
            }
        }
        Ok(out)
    }

    /// What colours the canvas point `at`: the function's inputs.
    fn input(&self, at: [f64; 2]) -> Option<[f64; 2]> {
        let along = |s: f64| self.domain[0] + s * (self.domain[1] - self.domain[0]);
        // Held to an end that extends, nothing past one that does not.
        let hold = |s: f64| match (s < 0.0, s > 1.0) {
            (true, _) => self.extend[0].then_some(0.0),
            (_, true) => self.extend[1].then_some(1.0),
            _ => Some(s),
        };
        match &self.kind {
            Kind::Plane { back, domain } => {
                let p = back.apply(at);
                let inside = (0..2).all(|c| p[c] >= domain[c][0] && p[c] <= domain[c][1]);
                inside.then_some(p)
            }
            Kind::Axial { ends: [a, b] } => {
                let p = self.back.apply(at);
                let d = [b[0] - a[0], b[1] - a[1]];
                let n = d[0] * d[0] + d[1] * d[1];
                if n == 0.0 {
                    return None;
                }
                let s = ((p[0] - a[0]) * d[0] + (p[1] - a[1]) * d[1]) / n;
                Some([along(hold(s)?), 0.0])
            }
            Kind::Radial { ends: [a, b] } => {
                // The circle of the largest s through p: |p − c(s)| = r(s).
                let p = self.back.apply(at);
                let (dx, dy, dr) = (b[0] - a[0], b[1] - a[1], b[2] - a[2]);
                let (px, py) = (p[0] - a[0], p[1] - a[1]);
                let qa = dx * dx + dy * dy - dr * dr;
                let qb = px * dx + py * dy + a[2] * dr;
                let qc = px * px + py * py - a[2] * a[2];
                let roots = if qa.abs() < 1e-12 * (dx * dx + dy * dy + dr * dr) {
                    if qb == 0.0 {
                        return None;
                    }
                    [qc / (2.0 * qb); 2]
                } else {
                    let inside = qb * qb - qa * qc;
                    if inside < 0.0 {
                        return None;
                    }
                    let root = inside.sqrt();
                    let (s, t) = ((qb + root) / qa, (qb - root) / qa);
                    [s.max(t), s.min(t)]
                };
                roots
                    .into_iter()
                    .filter(|s| a[2] + s * dr >= 0.0)
                    .find_map(hold)
                    .map(|s| [along(s), 0.0])
            }
            Kind::Mesh(_) => None,
        }
    }
}

/// `t` over the pixels of `rows` rows from `first` on whose centres it holds.
fn fill(
    t: &[Vertex; 3],
    (w, first, rows): (usize, usize, usize),
    by: &mut [f64],
    has: &mut [bool],
) {
    let [a, b, c] = [&t[0], &t[1], &t[2]];
    let cross = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| {
        (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0])
    };
    let area = cross(a.at, b.at, c.at);
    if area == 0.0 || !area.is_finite() {
        return;
    }
    let span = |k: usize, from: usize, to: usize| {
        let v = [a.at[k], b.at[k], c.at[k]];
        let low = v.iter().copied().fold(f64::MAX, f64::min) - 0.5;
        let high = v.iter().copied().fold(f64::MIN, f64::max) + 0.5;
        let on = |v: f64| (v.max(0.0) as usize).clamp(from, to);
        on(low.floor())..on(high.ceil())
    };
    let k = a.colour.len();
    for y in span(1, first, first + rows) {
        for x in span(0, 0, w) {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let u = cross(b.at, c.at, p) / area;
            let v = cross(c.at, a.at, p) / area;
            let s = 1.0 - u - v;
            // A hair past the edge, so that neighbours leave no seam.
            if u < -1e-9 || v < -1e-9 || s < -1e-9 {
                continue;
            }
            let i = (y - first) * w + x;
            has[i] = true;
            for j in 0..k {
                by[i * k + j] = u * a.colour[j] + v * b.colour[j] + s * c.colour[j];
            }
        }
    }
}

/// Values packed bit by bit.
struct Packed<'a> {
    data: &'a [u8],
    at: usize,
}

impl Packed<'_> {
    fn next(&mut self, n: i64) -> Option<u64> {
        let end = self.at + n as usize;
        if end > self.data.len() * 8 {
            return None;
        }
        let v = (self.at..end).fold(0u64, |v, i| {
            v << 1 | u64::from(self.data[i / 8] >> (7 - i % 8) & 1)
        });
        self.at = end;
        Some(v)
    }
}

/// The triangles of a mesh of type 4 to 7.
fn mesh(
    data: &[u8],
    kind: i64,
    [coordinate, component, flag]: [i64; 3],
    decode: &[f64],
    components: usize,
    row: i64,
    m: Mat,
) -> Result<Vec<[Vertex; 3]>, String> {
    if !(1..=32).contains(&coordinate)
        || !(1..=16).contains(&component)
        || (kind != 5 && !(1..=8).contains(&flag))
        || decode.len() < 4 + 2 * components
        || components == 0
    {
        return Err("a mesh shading whose bits or /Decode do not fit it".into());
    }
    let mut bits = Packed { data, at: 0 };
    let decoded = |v: u64, n: i64, k: usize| {
        let (lo, hi) = (decode[2 * k], decode[2 * k + 1]);
        lo + v as f64 * (hi - lo) / ((1u64 << n) - 1) as f64
    };
    let point = |bits: &mut Packed| {
        let x = decoded(bits.next(coordinate)?, coordinate, 0);
        let y = decoded(bits.next(coordinate)?, coordinate, 1);
        Some(m.apply([x, y]))
    };
    let colour = |bits: &mut Packed| {
        (0..components)
            .map(|k| Some(decoded(bits.next(component)?, component, 2 + k)))
            .collect::<Option<Vec<f64>>>()
    };
    let vertex = |bits: &mut Packed| {
        let at = point(bits)?;
        let colour = colour(bits)?;
        bits.at = bits.at.next_multiple_of(8);
        Some(Vertex { at, colour })
    };
    let mut out: Vec<[Vertex; 3]> = Vec::new();
    let full = || "a mesh shading of too many vertices".to_string();
    match kind {
        4 => {
            while let Some(f) = bits.next(flag) {
                let Some(new) = vertex(&mut bits) else { break };
                let next = match (f & 3, out.last()) {
                    (1, Some([_, b, c])) => [b.clone(), c.clone(), new],
                    (2, Some([a, _, c])) => [a.clone(), c.clone(), new],
                    _ => {
                        let mut more = || {
                            bits.next(flag)?;
                            vertex(&mut bits)
                        };
                        let (Some(b), Some(c)) = (more(), more()) else {
                            break;
                        };
                        [new, b, c]
                    }
                };
                out.push(next);
                if out.len() > MAX_VERTICES {
                    return Err(full());
                }
            }
        }
        5 => {
            let row = usize::try_from(row).ok().filter(|n| *n >= 2);
            let row = row.ok_or("a lattice shading with no /VerticesPerRow")?;
            let mut all = Vec::new();
            while let Some(v) = vertex(&mut bits) {
                all.push(v);
                if all.len() > MAX_VERTICES {
                    return Err(full());
                }
            }
            let rows: Vec<&[Vertex]> = all.chunks_exact(row).collect();
            for &[above, below] in rows.array_windows() {
                quads(above, below, &mut out);
            }
        }
        _ => {
            let points = if kind == 6 { 12 } else { 16 };
            #[allow(clippy::type_complexity)]
            let mut last: Option<([[f64; 2]; 16], [Vec<f64>; 4])> = None;
            let mut patches = 0;
            while let Some(f) = bits.next(flag) {
                let mut p = [[0.0; 2]; 16];
                let mut c: [Vec<f64>; 4] = Default::default();
                // An edge of the patch before is this one's first.
                let shared = match (f as usize & 3, &last) {
                    (n @ 1..=3, Some((q, d))) => {
                        for k in 0..4 {
                            p[k] = q[(3 * n + k) % 12];
                        }
                        c[0] = d[n].clone();
                        c[1] = d[(n + 1) % 4].clone();
                        true
                    }
                    _ => false,
                };
                let whole = (|| {
                    for p in &mut p[if shared { 4 } else { 0 }..points] {
                        *p = point(&mut bits)?;
                    }
                    for c in &mut c[if shared { 2 } else { 0 }..] {
                        *c = colour(&mut bits)?;
                    }
                    Some(())
                })();
                if whole.is_none() {
                    break;
                }
                bits.at = bits.at.next_multiple_of(8);
                patches += 1;
                if patches * PATCH_STEPS * PATCH_STEPS > MAX_VERTICES {
                    return Err(full());
                }
                patch(&p, points == 12, &c, &mut out);
                last = Some((p, c));
            }
        }
    }
    Ok(out)
}

/// The quadrilaterals between two rows of vertices, two triangles each.
fn quads(above: &[Vertex], below: &[Vertex], out: &mut Vec<[Vertex; 3]>) {
    for ([a0, a1], [b0, b1]) in above.array_windows().zip(below.array_windows()) {
        out.push([a0.clone(), a1.clone(), b0.clone()]);
        out.push([a1.clone(), b1.clone(), b0.clone()]);
    }
}

/// Where each stated control point lies on the 4 × 4 net, by row and column.
const NET: [(usize, usize); 16] = [
    (0, 0),
    (0, 1),
    (0, 2),
    (0, 3),
    (1, 3),
    (2, 3),
    (3, 3),
    (3, 2),
    (3, 1),
    (3, 0),
    (2, 0),
    (1, 0),
    (1, 1),
    (1, 2),
    (2, 2),
    (2, 1),
];

/// A tensor-product patch (or a Coons one, whose inner points follow from its
/// edges) as triangles.
fn patch(
    points: &[[f64; 2]; 16],
    coons: bool,
    colours: &[Vec<f64>; 4],
    out: &mut Vec<[Vertex; 3]>,
) {
    let mut p = [[[0.0f64; 2]; 4]; 4];
    for (at, (i, j)) in points.iter().zip(NET) {
        p[i][j] = *at;
    }
    if coons {
        for (i, j) in [(1, 1), (1, 2), (2, 1), (2, 2)] {
            // The near corner and the far one, along each side.
            let (n, f) = (if i == 1 { 0 } else { 3 }, if i == 1 { 3 } else { 0 });
            let (m, g) = (if j == 1 { 0 } else { 3 }, if j == 1 { 3 } else { 0 });
            p[i][j] = [0, 1].map(|c| {
                (-4.0 * p[n][m][c] + 6.0 * (p[n][j][c] + p[i][m][c])
                    - 2.0 * (p[n][g][c] + p[f][m][c])
                    + 3.0 * (p[f][j][c] + p[i][g][c])
                    - p[f][g][c])
                    / 9.0
            });
        }
    }
    let weights = |t: f64| {
        let s = 1.0 - t;
        [s * s * s, 3.0 * t * s * s, 3.0 * t * t * s, t * t * t]
    };
    let line = |a: usize| -> Vec<Vertex> {
        let u = a as f64 / PATCH_STEPS as f64;
        let bu = weights(u);
        (0..=PATCH_STEPS)
            .map(|b| {
                let v = b as f64 / PATCH_STEPS as f64;
                let bv = weights(v);
                let mut at = [0.0; 2];
                for i in 0..4 {
                    for j in 0..4 {
                        for c in 0..2 {
                            at[c] += bu[i] * bv[j] * p[i][j][c];
                        }
                    }
                }
                let corner = [(1.0 - u) * (1.0 - v), (1.0 - u) * v, u * v, u * (1.0 - v)];
                let colour = (0..colours[0].len())
                    .map(|k| (0..4).map(|c| corner[c] * colours[c][k]).sum())
                    .collect();
                Vertex { at, colour }
            })
            .collect()
    };
    let lines: Vec<Vec<Vertex>> = (0..=PATCH_STEPS).map(line).collect();
    for [above, below] in lines.array_windows() {
        quads(above, below, out);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// An array of functions is one, or one a component of the space (§8.7.4.5).
    #[test]
    fn a_shading_takes_one_function_a_component() -> Result<(), PixlError> {
        let one = b"<</FunctionType 2/Domain[0 1]/N 1>>";
        let mut file = PdfFile::open(&crate::pdf::file::tests::built(&[one]))?;
        for (functions, read) in [(1, true), (3, true), (2, false), (1000, false)] {
            let text = format!(
                "<</ShadingType 2/ColorSpace/DeviceRGB/Coords[0 0 1 0]/Function[{}]>>",
                "2 0 R ".repeat(functions)
            );
            let sh = crate::pdf::Lexer::new(text.as_bytes(), 0).object(true, 0)?;
            let got = Shading::read(&mut file, &sh, Mat::IDENTITY, &Dict::default(), false)?;
            let counted = got.err().is_none_or(|why| !why.contains("components"));
            assert_eq!(counted, read, "{functions}");
        }
        Ok(())
    }
}
