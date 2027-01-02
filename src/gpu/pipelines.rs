//! A session's pipelines, each compiled when work first asks for it, or all of
//! them ahead on the caller's threads ([`GpuSession::prepare`]). One that is
//! asked for while another thread compiles it is waited for, never made twice.
//!
//! [`GpuSession::prepare`]: super::GpuSession::prepare

use std::sync::{Arc, Mutex, OnceLock};

use sha2::{Digest, Sha256};

use super::card::{self, Card};
use super::mirror::Pipe;
use super::spec::{self, Build, GRAPH_SPECS, OpSpec, Template};
use super::{Kernel, Way};
use crate::error::PixlError;
use crate::par::{self, Threads};

/// What is made once: itself, or why it did not build, which is kept (the same
/// source would fail again).
type Slot<T> = OnceLock<Result<T, String>>;

/// What a dispatch runs, named where its work is queued and compiled when that
/// is submitted, all that is missing at once.
#[derive(Debug, Clone, Copy)]
pub(super) enum Runs {
    /// The pixel kernels of this set ([`Kernel::bit`]) in one pass.
    Chain(u128),
    /// A grid kernel's own entry point.
    Grid(Kernel),
    /// A build of a graph spec and one of its entry points.
    Spec(&'static OpSpec, Build, &'static str),
    /// The card pass.
    Card,
}

impl Runs {
    /// Whether both are compiled as one.
    fn is(&self, other: &Runs) -> bool {
        match (self, other) {
            (Runs::Chain(a), Runs::Chain(b)) => a == b,
            (Runs::Grid(a), Runs::Grid(b)) => a == b,
            (Runs::Spec(a, x, _), Runs::Spec(b, y, _)) => std::ptr::eq(*a, *b) && x == y,
            (Runs::Card, Runs::Card) => true,
            (Runs::Chain(_) | Runs::Grid(_) | Runs::Spec(..) | Runs::Card, _) => false,
        }
    }
}

/// What begins the bytes [`GpuSession::compiled`] hands out. After it: the
/// engine's version and a zero, the length of wgpu's bytes (`u64`, little
/// end first), their SHA-256, then wgpu's bytes.
///
/// [`GpuSession::compiled`]: super::GpuSession::compiled
const MAGIC: &[u8] = b"PIXLKRNL";

/// wgpu's bytes inside `compiled`, or `None` where another version of the
/// engine kept them. Refused by `compiled` for bytes that are not ours, are cut
/// short or have changed.
pub(super) fn unframed(compiled: &[u8]) -> Result<Option<&[u8]>, PixlError> {
    let cut = || PixlError::invalid("compiled", "is cut short or changed");
    let rest = compiled
        .strip_prefix(MAGIC)
        .ok_or_else(|| PixlError::invalid("compiled", "is not what GpuSession::compiled gave"))?;
    let end = rest.iter().position(|&b| b == 0).ok_or_else(cut)?;
    let (version, rest) = rest.split_at(end);
    let (length, rest) = rest[1..].split_first_chunk::<8>().ok_or_else(cut)?;
    let (sha, data) = rest.split_first_chunk::<32>().ok_or_else(cut)?;
    if u64::from_le_bytes(*length) != data.len() as u64 || Sha256::digest(data)[..] != sha[..] {
        return Err(cut());
    }
    Ok((version == env!("CARGO_PKG_VERSION").as_bytes()).then_some(data))
}

/// Each family's layout, and which of its bindings are read-only.
pub(super) struct Layouts {
    pub grade: (wgpu::BindGroupLayout, &'static [bool]),
    pub graph: (wgpu::BindGroupLayout, &'static [bool]),
    pub tiles: (wgpu::BindGroupLayout, &'static [bool]),
}

pub(super) struct Pipelines {
    device: wgpu::Device,
    adapter: String,
    pub layouts: Layouts,
    /// The grade family's module, and the pipelines of its entry points: the
    /// chain that runs its pixel kernels, and each grid kernel ([`Kernel::way`]).
    grade: OnceLock<wgpu::ShaderModule>,
    chain: Slot<wgpu::ComputePipeline>,
    /// Chains of some of the pixel kernels ([`Kernel::bit`]), for the renders
    /// before the whole one is there, which takes the driver seconds.
    chains: Mutex<Vec<(u128, Arc<Slot<wgpu::ComputePipeline>>)>>,
    grids: Vec<(Kernel, Slot<wgpu::ComputePipeline>)>,
    /// Each build of each graph spec, its entry points, in [`GRAPH_SPECS`]'
    /// order.
    graph: Vec<Vec<(Build, Slot<Vec<wgpu::ComputePipeline>>)>>,
    card: Slot<Card>,
    /// What the driver compiles, kept where the device has
    /// `PIPELINE_CACHE`; every pipeline names it.
    cache: Option<wgpu::PipelineCache>,
    /// Whether wgpu began `cache` from the caller's bytes.
    pub(super) compiled_used: bool,
    /// The WebGPU test instrument's child, which makes each one too.
    mirror: Option<Arc<Mutex<Pipe>>>,
}

impl Pipelines {
    /// None compiled yet. `compiled` is wgpu's bytes as [`unframed`] gave
    /// them, from `GpuSession::open_compiled`, whose caller promises what they
    /// are.
    pub(super) fn new(
        device: &wgpu::Device,
        adapter: &str,
        layouts: Layouts,
        mirror: Option<Arc<Mutex<Pipe>>>,
        compiled: Option<&[u8]>,
    ) -> Pipelines {
        let keeps = device.features().contains(wgpu::Features::PIPELINE_CACHE);
        let cache = |data, fallback| {
            // SAFETY: `data` is none, or what `compiled` returned: the caller's
            // promise to `open_compiled`, and `unframed` found it whole.
            unsafe {
                device.create_pipeline_cache(&wgpu::PipelineCacheDescriptor {
                    label: Some("pixl"),
                    data,
                    fallback,
                })
            }
        };
        // Without a fallback, wgpu raises an error for bytes of another card or
        // driver, which is how it is known whether it took them.
        let taken = compiled.filter(|_| keeps).and_then(|data| {
            let scope = device.push_error_scope(wgpu::ErrorFilter::Validation);
            let begun = cache(Some(data), false);
            pollster::block_on(scope.pop()).is_none().then_some(begun)
        });
        let compiled_used = taken.is_some();
        Pipelines {
            device: device.clone(),
            adapter: adapter.to_string(),
            layouts,
            grade: OnceLock::new(),
            chain: OnceLock::new(),
            chains: Mutex::new(Vec::new()),
            grids: Kernel::ALL
                .into_iter()
                .filter(|k| k.way() == Way::Grid)
                .map(|k| (k, OnceLock::new()))
                .collect(),
            graph: GRAPH_SPECS
                .iter()
                .map(|s| s.builds().iter().map(|b| (*b, OnceLock::new())).collect())
                .collect(),
            card: OnceLock::new(),
            cache: taken.or_else(|| keeps.then(|| cache(None, false))),
            compiled_used,
            mirror,
        }
    }

    /// The bytes of [`GpuSession::compiled`](super::GpuSession::compiled).
    pub(super) fn compiled(&self) -> Option<Vec<u8>> {
        let data = self.cache.as_ref()?.get_data()?;
        Some(
            [
                MAGIC,
                env!("CARGO_PKG_VERSION").as_bytes(),
                &[0],
                &(data.len() as u64).to_le_bytes(),
                &Sha256::digest(&data),
                &data,
            ]
            .concat(),
        )
    }

    /// What `slot` holds, by `make` where nothing has asked before.
    fn built<'a, T>(
        &self,
        slot: &'a Slot<T>,
        make: impl FnOnce() -> Result<T, PixlError>,
    ) -> Result<&'a T, PixlError> {
        slot.get_or_init(|| {
            // Both kinds a pipeline's making raises, so that neither reaches a
            // host's handler.
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let internal = self.device.push_error_scope(wgpu::ErrorFilter::Internal);
            let made = make();
            let first = pollster::block_on(internal.pop());
            if let Some(e) = first.or(pollster::block_on(scope.pop())) {
                return Err(e.to_string());
            }
            if let Some(m) = &self.mirror {
                let mut pipe = m.lock().unwrap_or_else(|e| e.into_inner());
                pipe.built().map_err(|e| e.to_string())?;
            }
            made.map_err(|e| e.to_string())
        })
        .as_ref()
        .map_err(|e| {
            PixlError::grade(
                "gpu",
                format!("{}: a kernel didn't build ({e})", self.adapter),
            )
        })
    }

    fn module(&self, source: &str, label: &str) -> wgpu::ShaderModule {
        self.device
            .create_shader_module(wgpu::ShaderModuleDescriptor {
                label: Some(label),
                source: wgpu::ShaderSource::Wgsl(source.into()),
            })
    }

    /// `module`'s `entries`, `module` being `source`.
    fn entries(
        &self,
        (layout, read_only): &(wgpu::BindGroupLayout, &'static [bool]),
        (module, source, label): (&wgpu::ShaderModule, &str, &str),
        entries: &[&str],
    ) -> Result<Vec<wgpu::ComputePipeline>, PixlError> {
        let pipeline_layout = self
            .device
            .create_pipeline_layout(&wgpu::PipelineLayoutDescriptor {
                label: None,
                bind_group_layouts: &[Some(layout)],
                immediate_size: 0,
            });
        let made = entries
            .iter()
            .map(|entry| {
                self.device
                    .create_compute_pipeline(&wgpu::ComputePipelineDescriptor {
                        label: Some(entry),
                        layout: Some(&pipeline_layout),
                        module,
                        entry_point: Some(entry),
                        compilation_options: Default::default(),
                        cache: self.cache.as_ref(),
                    })
            })
            .collect::<Vec<_>>();
        if let Some(m) = &self.mirror {
            let mut pipe = m.lock().unwrap_or_else(|e| e.into_inner());
            pipe.module(label, source, read_only, entries, &made)?;
        }
        Ok(made)
    }

    /// Entry point `name` of the grade family.
    fn of_grade<'a>(
        &self,
        slot: &'a Slot<wgpu::ComputePipeline>,
        name: &str,
    ) -> Result<&'a wgpu::ComputePipeline, PixlError> {
        self.built(slot, || {
            let source = spec::grade_module(Kernel::EVERY);
            let label = "pixl grade";
            let module = self.grade.get_or_init(|| self.module(&source, label));
            self.entries(&self.layouts.grade, (module, &source, label), &[name])?
                .pop()
                .ok_or_else(|| PixlError::invariant("gpu", format!("no pipeline {name}")))
        })
    }

    fn whole_chain(&self) -> Result<&wgpu::ComputePipeline, PixlError> {
        self.of_grade(&self.chain, "chain")
    }

    /// A chain that holds `kernels`: one that is there, the whole before one of
    /// some, or one of just these. Each makes the same bits
    /// (`a_chain_of_some_kernels_is_the_whole_one`).
    fn chain(&self, kernels: u128) -> Result<wgpu::ComputePipeline, PixlError> {
        if kernels == Kernel::EVERY || self.chain.get().is_some() {
            return self.whole_chain().cloned();
        }
        let slot = {
            let mut chains = self.chains.lock().unwrap_or_else(|e| e.into_inner());
            let held = chains.iter().find(|(has, slot)| {
                *has == kernels || has & kernels == kernels && slot.get().is_some()
            });
            match held {
                Some((_, slot)) => slot.clone(),
                None => {
                    let slot = Arc::new(OnceLock::new());
                    chains.push((kernels, slot.clone()));
                    slot
                }
            }
        };
        self.built(&slot, || {
            let source = spec::grade_module(kernels);
            let label = "pixl chain";
            let module = self.module(&source, label);
            self.entries(&self.layouts.grade, (&module, &source, label), &["chain"])?
                .pop()
                .ok_or_else(|| PixlError::invariant("gpu", "no pipeline chain"))
        })
        .cloned()
    }

    fn grid(&self, kernel: Kernel) -> Result<&wgpu::ComputePipeline, PixlError> {
        let (_, slot) = self
            .grids
            .iter()
            .find(|(k, _)| *k == kernel)
            .ok_or_else(|| PixlError::invariant("gpu", format!("no pipeline {}", kernel.name())))?;
        self.of_grade(slot, kernel.name())
    }

    fn of_spec(&self, n: usize, k: usize) -> Result<&Vec<wgpu::ComputePipeline>, PixlError> {
        let s = GRAPH_SPECS[n];
        let (build, slot) = &self.graph[n][k];
        self.built(slot, || {
            let layout = match matches!(s.template, Template::Stamps) {
                true => &self.layouts.tiles,
                false => &self.layouts.graph,
            };
            let source = spec::graph_module(s, *build);
            let module = self.module(&source, s.name);
            self.entries(layout, (&module, &source, s.name), s.template.entries())
        })
    }

    fn graph(
        &self,
        spec: &OpSpec,
        build: Build,
        entry: &str,
    ) -> Result<&wgpu::ComputePipeline, PixlError> {
        let missing = || PixlError::invariant("gpu", format!("no pipeline {}::{entry}", spec.name));
        let n = GRAPH_SPECS
            .iter()
            .position(|s| std::ptr::eq(*s, spec))
            .ok_or_else(missing)?;
        let at = spec.template.entries().iter().position(|e| *e == entry);
        let k = self.graph[n].iter().position(|(b, _)| *b == build);
        self.of_spec(n, k.ok_or_else(missing)?)?
            .get(at.ok_or_else(missing)?)
            .ok_or_else(missing)
    }

    pub(super) fn card(&self) -> Result<&Card, PixlError> {
        self.built(&self.card, || {
            let card = Card::new(&self.device, self.cache.as_ref());
            if let Some(m) = &self.mirror {
                m.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .card(card::WGSL)?;
            }
            Ok(card)
        })
    }

    /// The pipeline of a dispatch that runs `of`, compiled if it is not there.
    pub(super) fn of(&self, of: Runs) -> Result<wgpu::ComputePipeline, PixlError> {
        match of {
            Runs::Chain(kernels) => self.chain(kernels),
            Runs::Grid(k) => self.grid(k).cloned(),
            Runs::Spec(spec, build, entry) => self.graph(spec, build, entry).cloned(),
            Runs::Card => Err(PixlError::invariant("gpu", "a card pass is no dispatch")),
        }
    }

    fn is_built(&self, of: Runs) -> bool {
        match of {
            Runs::Chain(kernels) => {
                let chains = self.chains.lock().unwrap_or_else(|e| e.into_inner());
                self.chain.get().is_some()
                    || chains
                        .iter()
                        .any(|(has, slot)| has & kernels == kernels && slot.get().is_some())
            }
            Runs::Grid(k) => self
                .grids
                .iter()
                .any(|(of, slot)| *of == k && slot.get().is_some()),
            Runs::Spec(spec, build, _) => GRAPH_SPECS.iter().zip(&self.graph).any(|(s, builds)| {
                std::ptr::eq(*s, spec)
                    && builds
                        .iter()
                        .any(|(b, slot)| *b == build && slot.get().is_some())
            }),
            Runs::Card => self.card.get().is_some(),
        }
    }

    /// The build of `spec` that a dispatch asking for `build` runs: the first
    /// of its stand-ins that is there, else `build`, to be compiled. Asked as
    /// work is queued: `prepare` still makes what a stand-in stands for.
    pub(super) fn held(&self, spec: &'static OpSpec, build: Build) -> Build {
        let there = |b: &Build| self.is_built(Runs::Spec(spec, *b, "main"));
        let mut stand_ins = spec.stand_ins(build).iter().copied();
        stand_ins.find(there).unwrap_or(build)
    }

    /// Those of `wanted` that are not there, compiled, each thread taking the
    /// next.
    pub(super) fn ready(
        &self,
        wanted: impl IntoIterator<Item = Runs>,
        threads: &Threads,
    ) -> Result<(), PixlError> {
        let mut missing: Vec<Runs> = Vec::new();
        for of in wanted {
            if !missing.iter().any(|m| m.is(&of)) && !self.is_built(of) {
                missing.push(of);
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        par::map_shared(
            &missing,
            missing.len(),
            1,
            threads,
            |of, (): &mut (), _| match *of {
                Runs::Card => self.card().map(drop),
                of @ (Runs::Chain(_) | Runs::Grid(_) | Runs::Spec(..)) => self.of(of).map(drop),
            },
        )
        .into_iter()
        .collect()
    }

    /// Every pipeline nothing has asked for yet, but for the stopgaps
    /// ([`Build::stopgap`]): the longest sources first, which
    /// take the driver longest, so a render beside this waits for its slowest
    /// kernel and not for a queue.
    pub(super) fn all(&self, threads: &Threads) -> Result<(), PixlError> {
        let mut specs: Vec<(&OpSpec, Build)> = GRAPH_SPECS
            .iter()
            .flat_map(|s| s.builds().iter().map(move |b| (*s, *b)))
            .filter(|(_, b)| !b.stopgap())
            .collect();
        specs.sort_by_cached_key(|(s, b)| std::cmp::Reverse(spec::graph_module(s, *b).len()));
        let specs = specs
            .into_iter()
            .map(|(s, b)| Runs::Spec(s, b, s.template.entries()[0]));
        let grids = self.grids.iter().map(|(k, _)| Runs::Grid(*k));
        // Some of the chain is not all of it, so that one is asked for by name.
        let whole = match self.chain.get() {
            Some(_) => None,
            None => Some(Runs::Chain(Kernel::EVERY)),
        };
        let each = whole
            .into_iter()
            .chain([Runs::Card])
            .chain(specs)
            .chain(grids);
        self.ready(each, threads)
    }
}
