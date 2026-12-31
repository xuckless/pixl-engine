//! A mesh in another shape: morph targets weighed in, then its skeleton's
//! pose (glTF 2.0, "Morph Targets" and "Skins").

use super::shade::{point, unit};
use crate::error::PixlError;
use crate::graph::value::MeshGeometry;

/// `mesh` with target `k` at `weights[k]`, refused by `morph` when it has
/// another number of them.
pub(crate) fn morph(mesh: &MeshGeometry, weights: &[f64]) -> Result<MeshGeometry, PixlError> {
    if weights.len() != mesh.targets.len() {
        return Err(PixlError::invalid(
            "morph",
            format!(
                "{} weights for {} morph targets",
                weights.len(),
                mesh.targets.len()
            ),
        ));
    }
    let mut out = mesh.clone();
    out.targets.clear();
    for (target, w) in mesh.targets.iter().zip(weights) {
        if *w == 0.0 {
            continue;
        }
        let w = *w as f32;
        for (to, by) in [
            (&mut out.positions, &target.positions),
            (&mut out.normals, &target.normals),
        ] {
            for (p, d) in to.iter_mut().zip(by) {
                *p = [0, 1, 2].map(|c| p[c] + d[c] * w);
            }
        }
    }
    straighten(&mut out);
    Ok(out)
}

/// Whether `m` turns a mesh inside out: a negative determinant reverses its
/// triangles' winding (glTF 2.0, "Instantiation").
pub(crate) fn mirrored(m: &[f64; 16]) -> bool {
    m[0] * (m[5] * m[10] - m[6] * m[9]) - m[4] * (m[1] * m[10] - m[2] * m[9])
        + m[8] * (m[1] * m[6] - m[2] * m[5])
        < 0.0
}

/// `mesh` posed: each vertex by its joints' matrices (bind pose → world).
/// Refused by `skin` when the mesh has no skeleton or names a joint past
/// `joints`.
pub(crate) fn pose(mesh: &MeshGeometry, joints: &[[f64; 16]]) -> Result<MeshGeometry, PixlError> {
    if mesh.skin.is_empty() && !mesh.positions.is_empty() {
        return Err(PixlError::invalid("skin", "the mesh has no skeleton"));
    }
    let past = |v: &crate::graph::value::SkinVertex| {
        (0..4).any(|k| v.weights[k] != 0.0 && usize::from(v.joints[k]) >= joints.len())
    };
    if mesh.skin.iter().any(past) {
        return Err(PixlError::invalid(
            "skin",
            format!("a vertex follows a joint past the {} given", joints.len()),
        ));
    }
    let mut out = mesh.clone();
    out.skin.clear();
    let mut flips = vec![false; mesh.skin.len()];
    for (i, v) in mesh.skin.iter().enumerate() {
        let mut m = [0.0f64; 16];
        for k in 0..4 {
            if v.weights[k] == 0.0 {
                continue;
            }
            for (m, j) in m.iter_mut().zip(&joints[usize::from(v.joints[k])]) {
                *m += f64::from(v.weights[k]) * j;
            }
        }
        flips[i] = mirrored(&m);
        out.positions[i] = point(&m, mesh.positions[i].map(f64::from)).map(|c| c as f32);
        let n = super::raster::normal_matrix(&m);
        let d = mesh.normals[i].map(f64::from);
        out.normals[i] =
            [0, 1, 2].map(|r| (n[r * 3] * d[0] + n[r * 3 + 1] * d[1] + n[r * 3 + 2] * d[2]) as f32);
    }
    // A triangle takes its first vertex's side.
    for t in out.indices.as_chunks_mut::<3>().0 {
        if flips.get(t[0] as usize) == Some(&true) {
            t.swap(1, 2);
        }
    }
    straighten(&mut out);
    Ok(out)
}

fn straighten(mesh: &mut MeshGeometry) {
    for n in &mut mesh.normals {
        *n = unit(n.map(f64::from)).map(|c| c as f32);
    }
}
