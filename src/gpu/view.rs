//! A host's window: its picture kept in the window's own pixels, and only what
//! differs from the last frame rendered and written. No whole float picture of
//! the window is made or kept for a part of it.

use std::sync::{Arc, Weak};

use super::GpuSession;
use super::texture::{GpuTexel, GpuTexture, GpuTextureSpec, TextureSignal};
use crate::error::PixlError;
use crate::graph::render::{NodeReport, RenderRequest, render_view};
use crate::graph::{Held, Host, Rect, Redrawn, RenderCache, Value, around};
use crate::request::Dither;

/// A window on a session: the picture it shows, as its texture holds it.
pub struct GpuView {
    session: Arc<GpuSession>,
    spec: GpuTextureSpec,
    signal: TextureSignal,
    /// What the window shows.
    picture: GpuTexture,
    /// What a scroll shifts into, made at the first: a texture is not copied
    /// onto itself.
    spare: Option<GpuTexture>,
    /// What `picture` is of, and the cache that named its resources. `None`:
    /// the next frame is drawn whole.
    held: Option<(Held, Weak<RenderCache>)>,
    /// Names the resources of a request that states no cache; it keeps no
    /// value.
    names: Arc<RenderCache>,
}

/// What a frame of a [`GpuView`] drew.
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct Shown {
    /// What of the window was drawn, in canvas pixels.
    pub drawn: Redrawn,
    /// The nodes of the renders made for it, as `render` reports them: each
    /// part's in turn, none where nothing was rendered.
    pub nodes: Vec<NodeReport>,
}

/// Where canvas pixel `rect`'s corner lies in a texture showing `window`, which
/// holds it.
fn texel(rect: Rect, window: Rect) -> [u32; 2] {
    [(rect.x - window.x) as u32, (rect.y - window.y) as u32]
}

impl GpuView {
    /// A view of `spec`'s size on `session`, written as `signal`; it holds one
    /// texture, and a second from the first scroll. Refused by
    /// `texture.width` or `texture.height` at 0 or past the device's textures,
    /// and by `texture.sample` for [`TextureSignal::Working`] into bytes.
    pub fn new(
        session: Arc<GpuSession>,
        spec: GpuTextureSpec,
        signal: TextureSignal,
    ) -> Result<GpuView, PixlError> {
        let picture = GpuTexture::kept(session.clone(), spec)?;
        if signal == TextureSignal::Working {
            picture.float()?;
        }
        Ok(GpuView {
            session,
            spec,
            signal,
            picture,
            spare: None,
            held: None,
            names: RenderCache::new(0),
        })
    }

    /// The view of `request` into `to`: the very bits of `render` of all of
    /// `request.roi` written into an empty texture. `roi` is the window, of the
    /// view's size, its corner the canvas pixel at texel (0, 0).
    ///
    /// Only what differs from the last frame is rendered: what a scroll
    /// shows beside what is held, and where an edit changed it. All of it is
    /// where that is more than half, where the two cannot be compared
    /// (another scale, time or span; a node that measures what it sees, a
    /// pinned node, a fast path), and for a dithered signal unless nothing
    /// differs. A failed call leaves `to` as it was, and the next draws all.
    ///
    /// Refused by `roi`, `outputs` (one, a picture), `placement` (the view's
    /// session), `placement.device_outputs` (naming it) and `to` (the view's
    /// spec and session), and as `render` refuses.
    pub fn show(&mut self, request: &RenderRequest, to: &GpuTexture) -> Result<Shown, PixlError> {
        if !Arc::ptr_eq(to.session(), &self.session) || to.spec() != self.spec {
            return Err(PixlError::invalid(
                "to",
                "is not a texture of the view's spec and session",
            ));
        }
        let GpuTextureSpec { width, height, .. } = self.spec;
        let Some(window) = request
            .roi
            .filter(|r| (r.width, r.height) == (width, height))
        else {
            return Err(PixlError::invalid(
                "roi",
                format!("a view's is the window, {width}x{height}"),
            ));
        };
        let [output] = request.outputs.as_slice() else {
            return Err(PixlError::invalid("outputs", "a view shows one"));
        };
        let Some(target) = request
            .placement
            .target()
            .filter(|t| Arc::ptr_eq(&t.session, &self.session))
        else {
            return Err(PixlError::invalid(
                "placement",
                "is not on the view's session",
            ));
        };
        if !target.device_outputs.contains(output) {
            return Err(PixlError::invalid(
                "placement.device_outputs",
                format!("does not leave {output:?} on the device"),
            ));
        }
        let cache = request.cache.clone().unwrap_or_else(|| self.names.clone());
        let named = Arc::downgrade(&cache);
        // Taken, so that a failure below leaves the next call to draw it all.
        let held = self.held.take().filter(|h| Weak::ptr_eq(&h.1, &named));
        let held = held.map(|h| h.0);
        let shown = held.as_ref().map(|h| h.window);
        // A float sample is its own code: nothing is dithered into it.
        let dithers = matches!(
            self.signal,
            TextureSignal::Display {
                dither: Dither::TriangularNoise { .. },
                ..
            }
        ) && matches!(self.spec.sample, GpuTexel::Rgba8 | GpuTexel::Bgra8);
        let mut host = Host {
            held,
            dithers,
            drawn: Redrawn::Whole,
        };
        let request = RenderRequest {
            graph: request.graph.clone(),
            outputs: request.outputs.clone(),
            at: request.at,
            span: request.span,
            roi: request.roi,
            scale: request.scale,
            placement: request.placement.clone(),
            threads: request.threads.clone(),
            limits: request.limits,
            cancel: request.cancel.clone(),
            cache: Some(cache),
            resources: request.resources.clone(),
        };
        let report = render_view(request, &mut host)?;
        let mut pictures = Vec::with_capacity(report.outputs.len());
        for (_, value) in report.outputs {
            let Value::Image(image) = value else {
                return Err(PixlError::invalid("outputs[0]", "is no picture"));
            };
            pictures.push(image);
        }
        if let (Redrawn::Moved { .. }, Some(shown)) = (&host.drawn, shown) {
            let mut spare = match self.spare.take() {
                Some(spare) => spare,
                None => GpuTexture::kept(self.session.clone(), self.spec)?,
            };
            let both = shown.intersect(window);
            spare.copy_from(
                &self.picture,
                texel(both, shown),
                texel(both, window),
                [both.width, both.height],
            )?;
            std::mem::swap(&mut self.picture, &mut spare);
            self.spare = Some(spare);
        }
        for part in host.drawn.parts(window) {
            let made = pictures
                .iter()
                .find(|p| !p.rect.is_empty() && p.rect.intersect(part) == p.rect);
            // What of the part the picture does not reach is clear.
            let drawn = made.map_or(Rect::new(0, 0, 0, 0), |p| p.rect);
            for clear in around(part, drawn).into_iter().filter(|r| !r.is_empty()) {
                self.picture
                    .clear(texel(clear, window), [clear.width, clear.height])?;
            }
            if let Some(picture) = made {
                self.picture
                    .write_at(picture, [window.x, window.y], &self.signal)?;
            }
        }
        to.copy_from(&self.picture, [0, 0], [0, 0], [width, height])?;
        self.held = host.held.map(|h| (h, named));
        Ok(Shown {
            drawn: host.drawn,
            nodes: report.nodes,
        })
    }
}
