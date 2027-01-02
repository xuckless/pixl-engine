//! The engine's values as JSON and objects.

use std::any::Any;
use std::mem;
use std::sync::Arc;

use serde::Serialize;
use serde_json::{Value as Json, json};

use pixl_engine::graph::{ImageValue, Pixels, RenderReport, Value};
use pixl_engine::{
    AlignReport, ConceptSegmentReport, FaceReport, FocusReport, FrameUseReport, HealSourceReport,
    ImageStats, LateralCaReport, LookAlikeReport, MaskMeasureReport, Meta, MotionBlurReport,
    PixlError, PreflightReport, PromptEmbedding, PromptSegmentReport, RawNoiseReport,
    SegmentReport, TextMetricsReport, UprightReport,
};

use crate::Reply;
use crate::objects::Object;

pub(crate) fn to_json<T: Serialize>(value: &T) -> Result<Json, PixlError> {
    serde_json::to_value(value).map_err(|e| PixlError::Invariant {
        stage: "report".to_string(),
        detail: e.to_string(),
    })
}

impl Reply {
    /// Put `object` among the objects and give back its name, for the JSON.
    pub(crate) fn hold(&mut self, name: String, object: Object) -> Json {
        self.objects.push((name.clone(), object));
        Json::String(name)
    }

    fn floats(&mut self, name: String, samples: Vec<f32>) -> Json {
        self.hold(name, Object::Floats(Arc::new(samples)))
    }

    fn bytes(&mut self, name: String, bytes: Vec<u8>) -> Json {
        self.hold(name, Object::Bytes(Arc::new(bytes)))
    }

    /// A picture: its shape as JSON, its colour and its alpha as floats at
    /// `at/rgb` and `at/alpha` (`null` when opaque).
    pub(crate) fn picture(&mut self, at: &str, image: ImageValue) -> Result<Json, PixlError> {
        let samples = |p: Pixels| match p {
            Pixels::Cpu(v) => Ok(v),
            Pixels::Gpu(g) => g.read_back(),
        };
        let colour = to_json(&image.colour)?;
        let rgb = self.floats(format!("{at}/rgb"), samples(image.rgb)?);
        let alpha = match image.alpha {
            Some(a) => self.floats(format!("{at}/alpha"), samples(a)?),
            None => Json::Null,
        };
        Ok(json!({
            "type": "Image",
            "rect": to_json(&image.rect)?,
            "channels": image.channels,
            "colour": colour,
            "rgb": rgb,
            "alpha": alpha,
        }))
    }

    /// One output of a render under `at`.
    fn value(&mut self, at: &str, value: Value) -> Result<Json, PixlError> {
        Ok(match value {
            Value::Image(image) => {
                let image = Arc::try_unwrap(image).unwrap_or_else(|shared| (*shared).clone());
                self.picture(at, image)?
            }
            Value::Plane(plane) => {
                let (rect, role) = (to_json(&plane.rect)?, to_json(&plane.role)?);
                let data = Arc::try_unwrap(plane)
                    .map_or_else(|shared| shared.data.clone(), |own| own.data);
                json!({
                    "type": "Plane",
                    "rect": rect,
                    "role": role,
                    "data": self.floats(format!("{at}/data"), data),
                })
            }
            Value::Geometry(path) => json!({ "type": "Geometry", "path": to_json(&**path)? }),
            Value::Transform(m) => json!({ "type": "Transform", "value": m }),
            Value::Scalar(v) => json!({ "type": "Scalar", "value": v }),
            Value::Vector(v) => json!({ "type": "Vector", "value": v }),
            Value::Audio(sound) => json!({
                "type": "Audio",
                "rate": sound.rate,
                "channels": sound.channels,
                "start": to_json(&sound.start)?,
                "sound": self.hold(format!("{at}/sound"), Object::Sound(sound)),
            }),
            Value::Encoded(bytes) => json!({
                "type": "Encoded",
                "bytes": self.hold(format!("{at}/bytes"), Object::Bytes(bytes)),
            }),
            Value::Plates(plates) => json!({
                "type": "Plates",
                "rect": to_json(&plates.rect)?,
                "count": plates.plates.len(),
                "pxpl": self.bytes(format!("{at}/pxpl"), plates.encode()),
            }),
            Value::Measurement(m) => json!({
                "type": "Measurement",
                "report": self.measurement(at, m)?,
            }),
            // Nothing outside the engine reads these; `keep` holds them.
            Value::Mosaic(_) => json!({ "type": "Mosaic" }),
            Value::Scene(_) => json!({ "type": "Scene" }),
            Value::Camera(_) => json!({ "type": "Camera" }),
            Value::Glyphs(_) => json!({ "type": "Glyphs" }),
            Value::Deep(_) => json!({ "type": "Deep" }),
        })
    }

    /// A measurement's report; `null` for one only the engine's own nodes
    /// read.
    fn measurement(&mut self, at: &str, m: Arc<dyn Any + Send + Sync>) -> Result<Json, PixlError> {
        if let Some(json) = PLAIN.iter().find_map(|read| read(&*m)) {
            return json;
        }
        if let Some(r) = m.downcast_ref::<SegmentReport>() {
            let mut r = r.clone();
            for (i, p) in r.planes.iter_mut().enumerate() {
                self.bytes(format!("{at}/planes/{i}/png"), mem::take(&mut p.png));
            }
            return to_json(&r);
        }
        if let Some(r) = m.downcast_ref::<PromptSegmentReport>() {
            return self.prompt(&format!("{at}/planes"), r.clone());
        }
        if let Some(meta) = m.downcast_ref::<Meta>() {
            for (name, block) in [
                ("exif", &meta.exif),
                ("icc", &meta.icc),
                ("xmp", &meta.xmp),
                ("iptc", &meta.iptc),
            ] {
                if let Some(b) = block {
                    self.bytes(format!("{at}/{name}"), b.clone());
                }
            }
            return Ok(json!({
                "cicp": to_json(&meta.cicp)?,
                "peak_nits": meta.peak_nits,
                "frame_average_nits": meta.frame_average_nits,
            }));
        }
        match m.downcast::<PromptEmbedding>() {
            Ok(e) => self.embedding(format!("{at}/embedding"), e),
            Err(_) => Ok(Json::Null),
        }
    }

    pub(crate) fn embedding(
        &mut self,
        name: String,
        e: Arc<PromptEmbedding>,
    ) -> Result<Json, PixlError> {
        let (provenance, report) = (to_json(&e.provenance())?, to_json(&e.report())?);
        let name = self.hold(name, Object::Embedding(e));
        Ok(json!({ "embedding": name, "provenance": provenance, "report": report }))
    }

    /// Each candidate's mask goes at `<at>/<i>/png`, its logits beside it.
    pub(crate) fn prompt(
        &mut self,
        at: &str,
        mut r: PromptSegmentReport,
    ) -> Result<Json, PixlError> {
        for (i, p) in r.planes.iter_mut().enumerate() {
            self.bytes(format!("{at}/{i}/png"), mem::take(&mut p.png));
            self.floats(format!("{at}/{i}/logits"), mem::take(&mut p.logits));
        }
        to_json(&r)
    }

    /// The instances' masks go at `instances/<i>/png`.
    pub(crate) fn concept(&mut self, mut r: ConceptSegmentReport) -> Result<Json, PixlError> {
        for (i, p) in r.instances.iter_mut().enumerate() {
            self.bytes(format!("instances/{i}/png"), mem::take(&mut p.png));
        }
        to_json(&r)
    }

    /// A render: its outputs at `outputs/<name>`, those in `keep` as they
    /// are, and what it did.
    pub(crate) fn render(
        &mut self,
        report: RenderReport,
        keep: &[String],
    ) -> Result<Json, PixlError> {
        let mut outputs = serde_json::Map::new();
        for (name, value) in report.outputs {
            let at = format!("outputs/{name}");
            let json = if keep.contains(&name) {
                json!({ "type": "Kept", "value": self.hold(at, Object::Value(value)) })
            } else {
                self.value(&at, value)?
            };
            outputs.insert(name, json);
        }
        Ok(json!({
            "outputs": outputs,
            "nodes": to_json(&report.nodes)?,
            "checks": to_json(&report.checks)?,
            "transfers": to_json(&report.transfers)?,
            "region": to_json(&report.region)?,
        }))
    }
}

type Read = fn(&(dyn Any + Send + Sync)) -> Option<Result<Json, PixlError>>;

fn plain<T: Serialize + 'static>(m: &(dyn Any + Send + Sync)) -> Option<Result<Json, PixlError>> {
    m.downcast_ref::<T>().map(to_json)
}

/// The reports that are JSON as they stand.
const PLAIN: [Read; 16] = [
    plain::<ImageStats>,
    plain::<FaceReport>,
    plain::<UprightReport>,
    plain::<LateralCaReport>,
    plain::<HealSourceReport>,
    plain::<MaskMeasureReport>,
    plain::<RawNoiseReport>,
    plain::<PreflightReport>,
    plain::<AlignReport>,
    plain::<FrameUseReport>,
    plain::<FocusReport>,
    plain::<MotionBlurReport>,
    plain::<LookAlikeReport>,
    plain::<TextMetricsReport>,
    // A planar track's corners, and a waveform's peaks.
    plain::<Vec<[[f32; 2]; 4]>>,
    plain::<Vec<(f32, f32)>>,
];
