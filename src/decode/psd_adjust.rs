//! Photoshop's adjustment layers read as grade operations, from the tagged
//! blocks the Adobe Photoshop File Formats Specification lays out ("Additional
//! Layer Information").
//!
//! Taken: Levels (`levl`), Curves (`curv`), Exposure without an offset or a
//! gamma (`expA`), Invert (`nvrt`), Posterize (`post`), Threshold (`thrs`),
//! Gradient Map (`grdm`), Channel Mixer (`mixr`) and Selective Color
//! (`selc`). The rest are named and left out: Adobe publishes no formula for
//! them, and an adjustment that only resembles the file's is not the file's.

use super::psd::Reader;
use crate::color::grade::{
    Cdl, ChannelMixer, Curve, CurvePoint, Curves, GradeOp, GradientMap, GradientStop, Levels,
    Posterize, Rgb, SelectiveAdjustment, SelectiveColor, SelectiveColour, Threshold,
};
use crate::error::PixlError;

/// An adjustment's operations and what its numbers are of.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum PsdAdjust {
    /// Of the document's own encoded values.
    Encoded(Vec<GradeOp>),
    /// Of linear light.
    Light(Vec<GradeOp>),
}

/// The adjustment in the tagged block `key`: `None` when the block is none,
/// `Some(Err)` names one that is not read.
pub(super) fn read(
    key: &[u8; 4],
    data: &[u8],
) -> Result<Option<Result<PsdAdjust, String>>, PixlError> {
    let mut r = Reader::new(data);
    let ops = match key {
        b"levl" => levels(&mut r)?,
        b"curv" => curves(&mut r)?,
        b"expA" => {
            r.skip(2, "an exposure's version")?;
            let mut float = || Ok::<_, PixlError>(f32::from_bits(r.u32("an exposure value")?));
            let (stops, offset, gamma) = (float()?, float()?, float()?);
            if offset != 0.0 || gamma != 1.0 || !(-20.0..=20.0).contains(&stops) {
                return Ok(Some(Err("Exposure with an offset or a gamma".into())));
            }
            let slope = stops.exp2();
            return Ok(Some(Ok(PsdAdjust::Light(vec![linear(
                [slope; 3], [0.0; 3],
            )]))));
        }
        b"nvrt" => Ok(vec![tables([
            [0, 1].map(|x| 1.0 - x as f32).to_vec(),
            vec![],
            vec![],
        ])]),
        b"post" => Ok(vec![GradeOp::Posterize(Posterize {
            levels: u32::from(r.u16("a posterize level")?).max(2),
        })]),
        b"thrs" => Ok(vec![GradeOp::Threshold(Threshold {
            level: f32::from(r.u16("a threshold level")?.min(255)) / 255.0,
        })]),
        b"grdm" => gradient_map(&mut r)?,
        b"mixr" => mixer(&mut r)?,
        b"selc" => selective(&mut r)?,
        b"brit" | b"CgEd" => Err("Brightness/Contrast"),
        b"hue " | b"hue2" => Err("Hue/Saturation"),
        b"blnc" => Err("Color Balance"),
        b"blwh" => Err("Black & White"),
        b"vibA" => Err("Vibrance"),
        b"phfl" => Err("Photo Filter"),
        b"clrL" => Err("Color Lookup"),
        b"SoCo" => Err("a solid colour fill"),
        b"GdFl" => Err("a gradient fill"),
        b"PtFl" => Err("a pattern fill"),
        _ => return Ok(None),
    };
    Ok(Some(ops.map(PsdAdjust::Encoded).map_err(String::from)))
}

type Ops = Result<Vec<GradeOp>, &'static str>;

/// `v × slope + offset` per channel.
fn linear(slope: [f32; 3], offset: [f32; 3]) -> GradeOp {
    let rgb = |[r, g, b]: [f32; 3]| Rgb { r, g, b };
    GradeOp::Cdl(Cdl {
        slope: rgb(slope),
        offset: rgb(offset),
        power: rgb([1.0; 3]),
        saturation: 1.0,
    })
}

/// Red, green and blue through a table each, its entries evenly spaced over
/// `0..=1`; an empty table is as the first.
fn tables(of: [Vec<f32>; 3]) -> GradeOp {
    let curve = |t: &Vec<f32>| {
        let t = if t.is_empty() { &of[0] } else { t };
        let last = (t.len() - 1) as f32;
        let points = t.iter().enumerate().map(|(i, y)| CurvePoint {
            x: i as f32 / last,
            y: *y,
        });
        Some(Curve {
            points: points.collect(),
        })
    };
    GradeOp::Curves(Curves {
        master: None,
        red: curve(&of[0]),
        green: curve(&of[1]),
        blue: curve(&of[2]),
        luma_vs_saturation: None,
        hue_vs_saturation: None,
        hue_vs_hue: None,
        hue_vs_luma: None,
        saturation_vs_saturation: None,
        refine_saturation: None,
    })
}

/// Each channel's own table, then the composite's, at the 256 codes.
fn over_all(channels: [&dyn Fn(f64) -> f64; 3], all: &dyn Fn(f64) -> f64) -> GradeOp {
    tables(channels.map(|own| {
        let at = |i: i32| all(own(f64::from(i) / 255.0)).clamp(0.0, 1.0) as f32;
        (0..256).map(at).collect()
    }))
}

fn levels(r: &mut Reader<'_>) -> Result<Ops, PixlError> {
    r.skip(2, "a levels version")?;
    // The composite, then red, green and blue: input black and white, output
    // black and white, and a hundred times the gamma.
    let mut sets = [[0.0f64; 5]; 4];
    for set in &mut sets {
        for v in set.iter_mut() {
            *v = f64::from(r.u16("a levels value")?);
        }
        if set[1] <= set[0] || set[4] <= 0.0 {
            return Ok(Err("Levels whose white is not above its black"));
        }
    }
    const NONE: [f64; 5] = [0.0, 255.0, 0.0, 255.0, 100.0];
    let [all, ..] = sets;
    if sets[1..].iter().all(|s| *s == NONE) && all[2..4] == NONE[2..4] {
        return Ok(Ok(vec![GradeOp::Levels(Levels {
            black: (all[0] / 255.0) as f32,
            white: (all[1] / 255.0) as f32,
            gamma: (all[4] / 100.0) as f32,
        })]));
    }
    let maps = sets.map(|[black, white, low, high, gamma]| {
        move |v: f64| {
            let t = ((v * 255.0 - black) / (white - black)).clamp(0.0, 1.0);
            (low + t.powf(100.0 / gamma) * (high - low)) / 255.0
        }
    });
    let [all, red, green, blue] = &maps;
    Ok(Ok(vec![over_all([red, green, blue], all)]))
}

fn curves(r: &mut Reader<'_>) -> Result<Ops, PixlError> {
    let as_map = r.u8("a curves kind")? != 0;
    let version = r.u16("a curves version")?;
    let count = r.u32("a curves count")?;
    // Version 1 has a bit per channel, version 4 a count from the composite on.
    let present = match version {
        1 => count,
        4 => 1u32.checked_shl(count).map_or(u32::MAX, |b| b - 1),
        _ => return Ok(Err("Curves of another version than 1 and 4")),
    };
    let mut maps: [Vec<f64>; 4] = [0; 4].map(|_| (0..256).map(|i| f64::from(i) / 255.0).collect());
    for (_, map) in (0..4)
        .zip(&mut maps)
        .filter(|(bit, _)| (present >> bit) & 1 == 1)
    {
        if as_map {
            let bytes = r.bytes(256, "a curve's map")?;
            *map = bytes.iter().map(|b| f64::from(*b) / 255.0).collect();
            continue;
        }
        let n = r.u16("a curve's point count")?;
        let mut points = Vec::new();
        for _ in 0..n.min(256) {
            let y = f64::from(r.u16("a curve point")?) / 255.0;
            let x = f64::from(r.u16("a curve point")?) / 255.0;
            points.push([x, y]);
        }
        if points.len() < 2 || points.windows(2).any(|p| p[1][0] <= p[0][0]) {
            return Ok(Err("Curves whose points do not run left to right"));
        }
        *map = spline(&points);
    }
    // Between two codes the line joins them.
    let maps = maps.map(|map| {
        move |v: f64| {
            let at = v.clamp(0.0, 1.0) * 255.0;
            let i = (at as usize).min(254);
            map[i] + (map[i + 1] - map[i]) * (at - i as f64)
        }
    });
    let [all, red, green, blue] = &maps;
    Ok(Ok(vec![over_all([red, green, blue], all)]))
}

/// The natural cubic spline through `points` at the 256 codes, flat outside
/// them and held to `0..=1`.
fn spline(points: &[[f64; 2]]) -> Vec<f64> {
    let n = points.len();
    let gap = |i: usize| points[i + 1][0] - points[i][0];
    let rise = |i: usize| (points[i + 1][1] - points[i][1]) / gap(i);
    // The second derivatives, zero at both ends (the tridiagonal system by
    // elimination).
    let (mut c, mut d) = (vec![0.0; n], vec![0.0; n]);
    for i in 1..n - 1 {
        let (a, b) = (gap(i - 1), 2.0 * (gap(i - 1) + gap(i)));
        let m = b - a * c[i - 1];
        c[i] = gap(i) / m;
        d[i] = (6.0 * (rise(i) - rise(i - 1)) - a * d[i - 1]) / m;
    }
    for i in (1..n - 1).rev() {
        d[i] -= c[i] * d[i + 1];
    }
    let at = |x: f64| {
        let i = match points.iter().rposition(|p| p[0] <= x) {
            None => return points[0][1],
            Some(i) if i == n - 1 => return points[i][1],
            Some(i) => i,
        };
        let h = gap(i);
        let (a, b) = ((points[i + 1][0] - x) / h, (x - points[i][0]) / h);
        a * points[i][1]
            + b * points[i + 1][1]
            + ((a * a * a - a) * d[i] + (b * b * b - b) * d[i + 1]) * h * h / 6.0
    };
    (0..256)
        .map(|i| at(f64::from(i) / 255.0).clamp(0.0, 1.0))
        .collect()
}

fn gradient_map(r: &mut Reader<'_>) -> Result<Ops, PixlError> {
    if r.u16("a gradient map's version")? != 1 {
        return Ok(Err("a Gradient Map of another version than 1"));
    }
    let reversed = r.u8("a gradient map's direction")? != 0;
    r.skip(1, "a gradient map's dither")?;
    let name = r.u32("a gradient's name")? as usize;
    r.skip(name.saturating_mul(2), "a gradient's name")?;
    let count = r.u16("a gradient's stops")?;
    // Position, colour, and where the mix to the next stop is half.
    let mut read: Vec<(f32, [f32; 3], f32)> = Vec::new();
    for _ in 0..count {
        let position = r.u32("a gradient stop")?.min(4096) as f32 / 4096.0;
        let middle = r.u32("a gradient stop")?.min(100) as f32 / 100.0;
        let mode = r.u16("a gradient stop")?;
        let mut colour = [0.0; 4];
        for c in &mut colour {
            *c = f32::from(r.u16("a gradient stop")?) / 65535.0;
        }
        r.skip(2, "a gradient stop")?;
        if mode != 0 {
            return Ok(Err("a Gradient Map with a stop that is not RGB"));
        }
        read.push((position, [colour[0], colour[1], colour[2]], middle));
    }
    // The stop before each, its middle where that is not half way.
    let mut stops: Vec<(f32, [f32; 3])> = Vec::new();
    for (i, (position, colour, _)) in read.iter().enumerate() {
        if let Some((before, from, middle)) = i.checked_sub(1).map(|b| read[b])
            && middle != 0.5
        {
            let half = [0, 1, 2].map(|c| (from[c] + colour[c]) / 2.0);
            stops.push((before + (position - before) * middle, half));
        }
        stops.push((*position, *colour));
    }
    if reversed {
        stops.reverse();
        for s in &mut stops {
            s.0 = 1.0 - s.0;
        }
    }
    stops.dedup_by(|next, kept| next.0 <= kept.0);
    let (Some(first), Some(last)) = (stops.first().copied(), stops.last().copied()) else {
        return Ok(Err("a Gradient Map with no stops"));
    };
    // The ends hold to black and to white.
    if first.0 > 0.0 {
        stops.insert(0, (0.0, first.1));
    }
    if last.0 < 1.0 {
        stops.push((1.0, last.1));
    }
    Ok(Ok(vec![GradeOp::GradientMap(GradientMap {
        stops: stops
            .into_iter()
            .map(|(position, [r, g, b])| GradientStop {
                position,
                colour: Rgb { r, g, b },
            })
            .collect(),
    })]))
}

fn mixer(r: &mut Reader<'_>) -> Result<Ops, PixlError> {
    r.skip(2, "a channel mixer's version")?;
    let mono = r.u16("a channel mixer's kind")? != 0;
    // Per output: the four inputs and a constant, in percent.
    let mut rows = [[0.0f32; 5]; 3];
    let stated = if mono { 1 } else { 3 };
    for row in &mut rows[..stated] {
        for v in row.iter_mut() {
            *v = f32::from(r.i16("a channel mixer value")?) / 100.0;
        }
    }
    if mono {
        rows = [rows[0]; 3];
    }
    let [red, green, blue] = rows.map(|[r, g, b, ..]| Rgb { r, g, b });
    let mut ops = vec![GradeOp::ChannelMixer(ChannelMixer { red, green, blue })];
    let constant = rows.map(|row| row[4]);
    if constant != [0.0; 3] {
        ops.push(linear([1.0; 3], constant));
    }
    Ok(Ok(ops))
}

fn selective(r: &mut Reader<'_>) -> Result<Ops, PixlError> {
    r.skip(2, "a selective colour's version")?;
    let relative = r.u16("a selective colour's method")? == 0;
    r.skip(8, "a selective colour's reserved record")?;
    let mut adjustments = Vec::new();
    for colour in [
        SelectiveColour::Reds,
        SelectiveColour::Yellows,
        SelectiveColour::Greens,
        SelectiveColour::Cyans,
        SelectiveColour::Blues,
        SelectiveColour::Magentas,
        SelectiveColour::Whites,
        SelectiveColour::Neutrals,
        SelectiveColour::Blacks,
    ] {
        let mut ink = || {
            let v = r.i16("a selective colour value")?;
            Ok::<_, PixlError>((f32::from(v) / 100.0).clamp(-1.0, 1.0))
        };
        adjustments.push(SelectiveAdjustment {
            colour,
            cyan: ink()?,
            magenta: ink()?,
            yellow: ink()?,
            black: ink()?,
        });
    }
    Ok(Ok(vec![GradeOp::SelectiveColor(SelectiveColor {
        adjustments,
        relative,
    })]))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn curve_of(ops: PsdAdjust) -> Vec<CurvePoint> {
        match ops {
            PsdAdjust::Encoded(ops) => match &ops[..] {
                [GradeOp::Curves(c)] => c.red.clone().unwrap().points,
                other => panic!("{other:?}"),
            },
            PsdAdjust::Light(_) => panic!("not of light"),
        }
    }

    /// Red's output held to 51..=204 (a fifth to four fifths), and a curve
    /// through (0, 0), (½, ½), (1, 1), which a natural spline leaves straight.
    #[test]
    fn levels_and_curves_as_the_file_states_them() {
        let mut levl = vec![0, 2];
        for v in [
            0, 255, 0, 255, 100, 0, 255, 51, 204, 100, 0, 255, 0, 255, 100, 0, 255, 0, 255, 100u16,
        ] {
            levl.extend(v.to_be_bytes());
        }
        let p = curve_of(read(b"levl", &levl).unwrap().unwrap().unwrap());
        assert!((p[0].y - 0.2).abs() < 1e-6 && (p[255].y - 0.8).abs() < 1e-6);

        let mut curv = vec![0, 0, 1, 0, 0, 0, 1, 0, 3];
        for v in [0, 0, 128, 128, 255, 255u16] {
            curv.extend(v.to_be_bytes());
        }
        let p = curve_of(read(b"curv", &curv).unwrap().unwrap().unwrap());
        assert!(p.iter().all(|p| (p.x - p.y).abs() < 1e-6));
    }
}
