//! A session's pipelines, each compiled when work first asks for it, or all of
//! them ahead on the caller's threads ([`GpuSession::prepare`]). One that is
//! asked for while another thread compiles it is waited for, never made twice.
//!
//! [`GpuSession::prepare`]: super::GpuSession::prepare

use std::sync::{Arc, Mutex, OnceLock};

use super::card::{self, Card};
use super::mirror::Pipe;
use super::spec::{self, Build, GRAPH_SPECS, OpSpec, Template};
use super::{Kernel, Way};
use crate::error::PixlError;
use crate::par::{self, Threads};

/// What is made once: itself, or why it did not build, which is kept (the same
/// source would fail again).
type Slot<T> = OnceLock<Result<T, String>>;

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
    /// The WebGPU test instrument's child, which makes each one too.
    mirror: Option<Arc<Mutex<Pipe>>>,
}

impl Pipelines {
    /// None compiled yet.
    pub(super) fn new(
        device: &wgpu::Device,
        adapter: &str,
        layouts: Layouts,
        mirror: Option<Arc<Mutex<Pipe>>>,
    ) -> Pipelines {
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
            mirror,
        }
    }

    /// What `slot` holds, by `make` where nothing has asked before.
    fn built<'a, T>(
        &self,
        slot: &'a Slot<T>,
        make: impl FnOnce() -> Result<T, PixlError>,
    ) -> Result<&'a T, PixlError> {
        slot.get_or_init(|| {
            let scope = self.device.push_error_scope(wgpu::ErrorFilter::Validation);
            let made = make();
            if let Some(e) = pollster::block_on(scope.pop()) {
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
                        cache: None,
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
    pub(super) fn chain(&self, kernels: u128) -> Result<wgpu::ComputePipeline, PixlError> {
        if self.chain.get().is_some() {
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

    pub(super) fn grid(&self, kernel: Kernel) -> Result<&wgpu::ComputePipeline, PixlError> {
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

    pub(super) fn graph(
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
            let card = Card::new(&self.device);
            if let Some(m) = &self.mirror {
                m.lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .card(card::WGSL)?;
            }
            Ok(card)
        })
    }

    /// Every pipeline nothing has asked for yet, each thread taking the next:
    /// the longest sources first, which take the driver longest, so a render
    /// beside this waits for its slowest kernel and not for a queue.
    pub(super) fn all(&self, threads: &Threads) -> Result<(), PixlError> {
        #[derive(Clone, Copy)]
        enum Each {
            Chain,
            Grid(Kernel),
            Spec(usize, usize),
            Card,
        }
        let mut specs: Vec<(usize, usize)> = (0..self.graph.len())
            .flat_map(|n| (0..self.graph[n].len()).map(move |k| (n, k)))
            .collect();
        specs.sort_by_cached_key(|&(n, k)| {
            std::cmp::Reverse(spec::graph_module(GRAPH_SPECS[n], self.graph[n][k].0).len())
        });
        let each: Vec<Each> = [Each::Chain, Each::Card]
            .into_iter()
            .chain(specs.into_iter().map(|(n, k)| Each::Spec(n, k)))
            .chain(self.grids.iter().map(|(k, _)| Each::Grid(*k)))
            .collect();
        par::map_shared(
            &each,
            each.len(),
            1,
            threads,
            |each, (): &mut (), _| match *each {
                Each::Chain => self.whole_chain().map(drop),
                Each::Grid(k) => self.grid(k).map(drop),
                Each::Spec(n, k) => self.of_spec(n, k).map(drop),
                Each::Card => self.card().map(drop),
            },
        )
        .into_iter()
        .collect()
    }
}
