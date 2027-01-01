//! The parity harness: one graph rendered on the CPU (the oracle) and on a
//! GPU placement, every raster output compared, each against the bar of the
//! loosest node the GPU ran (the graph's budget, from [`TOLERANCES`]).
//!
//! [`TOLERANCES`]: super::spec::TOLERANCES

use super::spec::{ParityClass, Tolerance};
use crate::error::PixlError;
use crate::graph::{NodeDevice, Placement, RenderRequest, Value, render};

/// One output's comparison.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub enum OutputParity {
    /// A raster output's error over its every sample (colour and alpha):
    /// absolute at or below 1.0, relative to the CPU's value above it.
    Raster {
        /// The output's name.
        name: String,
        /// How many samples were compared.
        samples: u64,
        /// The largest error of any sample.
        max_error: f64,
        /// The mean error over the samples.
        mean_error: f64,
        /// Whether both are within the budget's F32 bar.
        within: bool,
    },
    /// The two renders made rasters of different shapes.
    Mismatched {
        /// The output's name.
        name: String,
        /// How the two shapes differ.
        detail: String,
    },
    /// Not a raster (a scalar, geometry, an encoded file): made on the CPU
    /// either way, not compared.
    NotRaster {
        /// The output's name.
        name: String,
    },
}

/// What [`parity`] found.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct ParityReport {
    /// The loosest parity class among the nodes the GPU ran.
    pub budget: ParityClass,
    /// The bar of that class.
    pub tolerance: Tolerance,
    /// Each requested output's comparison.
    pub outputs: Vec<OutputParity>,
    /// Every raster output within the budget, and none mismatched.
    pub within: bool,
}

/// Render `request` (its placement ignored) on `Placement::Cpu` and on
/// `gpu`, and compare every requested output. `gpu`'s `device_outputs` are
/// read back for the comparison.
pub fn parity(request: RenderRequest, gpu: Placement) -> Result<ParityReport, PixlError> {
    let on_cpu = RenderRequest {
        graph: request.graph.clone(),
        outputs: request.outputs.clone(),
        at: request.at,
        span: request.span,
        roi: request.roi,
        scale: request.scale,
        placement: Placement::Cpu,
        threads: request.threads.clone(),
        limits: request.limits,
        cancel: request.cancel.clone(),
        cache: None,
        resources: request.resources.clone(),
    };
    let on_gpu = RenderRequest {
        placement: gpu,
        cache: None,
        ..request
    };
    let cpu = render(on_cpu)?;
    let gpu = render(on_gpu)?;
    let budget = gpu
        .nodes
        .iter()
        .filter(|n| n.device == NodeDevice::Gpu)
        .map(|n| n.parity)
        .max()
        .unwrap_or(ParityClass::Exact);
    let tolerance = budget.tolerance();
    let mut outputs = Vec::with_capacity(cpu.outputs.len());
    for ((name, c), (_, g)) in cpu.outputs.iter().zip(&gpu.outputs) {
        outputs.push(compare(name, c, g, &tolerance)?);
    }
    let within = outputs.iter().all(|o| match o {
        OutputParity::Raster { within, .. } => *within,
        OutputParity::Mismatched { .. } => false,
        OutputParity::NotRaster { .. } => true,
    });
    Ok(ParityReport {
        budget,
        tolerance,
        outputs,
        within,
    })
}

/// A raster value's samples on the CPU (a device output read back).
fn samples(v: &Value) -> Result<Option<(crate::graph::Rect, Vec<f32>)>, PixlError> {
    let read = |p: &crate::graph::Pixels| -> Result<Vec<f32>, PixlError> {
        match p {
            crate::graph::Pixels::Cpu(v) => Ok(v.clone()),
            crate::graph::Pixels::Gpu(g) => g.read_back(),
        }
    };
    Ok(match v {
        Value::Image(img) => {
            let mut s = read(&img.rgb)?;
            if let Some(a) = &img.alpha {
                s.extend(read(a)?);
            }
            Some((img.rect, s))
        }
        Value::Plane(p) => Some((p.rect, p.data.clone())),
        _ => None,
    })
}

fn compare(name: &str, cpu: &Value, gpu: &Value, t: &Tolerance) -> Result<OutputParity, PixlError> {
    let name = name.to_string();
    let (Some((cr, c)), Some((gr, g))) = (samples(cpu)?, samples(gpu)?) else {
        return Ok(OutputParity::NotRaster { name });
    };
    if cr != gr || c.len() != g.len() {
        return Ok(OutputParity::Mismatched {
            name,
            detail: format!(
                "CPU {:?} with {} samples, GPU {:?} with {}",
                cr,
                c.len(),
                gr,
                g.len()
            ),
        });
    }
    let (mut max, mut sum) = (0f64, 0f64);
    for (a, b) in c.iter().zip(&g) {
        let (a, b) = (f64::from(*a), f64::from(*b));
        let e = if a.abs() > 1.0 {
            (b - a).abs() / a.abs()
        } else {
            (b - a).abs()
        };
        let e = if e.is_nan() { f64::INFINITY } else { e };
        max = max.max(e);
        sum += e;
    }
    let mean = if c.is_empty() {
        0.0
    } else {
        sum / c.len() as f64
    };
    Ok(OutputParity::Raster {
        name,
        samples: c.len() as u64,
        max_error: max,
        mean_error: mean,
        within: max <= t.max_f32 && mean <= t.mean_f32,
    })
}
