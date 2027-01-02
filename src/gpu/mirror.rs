//! A test instrument (`--features webgpu-mirror`, in no set): with
//! `PIXL_WEBGPU_MIRROR` naming a program (`tools/webgpu/mirror.mjs`, Dawn),
//! a session starts it and gives it everything it gives wgpu, and every
//! readback is the program's. The native work still runs (a caller's textures
//! need it). Without the feature or the variable, no program is ever started.
//!
//! Frames are little-endian: `u32 opcode, u32 length, payload` down the pipe,
//! `u32 status, u32 length, payload` back, and only for [`Op::Hello`],
//! [`Op::Built`] and [`Op::Read`].
//! A batch's items are dispatches, card passes ([`super::card`]) and copies,
//! in order.

use std::collections::HashMap;
use std::io::{BufReader, BufWriter, Read, Write};
use std::process::{Child, ChildStdin, ChildStdout, Command, Stdio};

use super::device::{Pass, Queued};
use super::kernels::Edges;
use crate::error::PixlError;

#[derive(Clone, Copy)]
enum Op {
    Hello = 1,
    Module = 2,
    Built = 3,
    Create = 4,
    Drop = 5,
    Write = 6,
    Clear = 7,
    Batch = 8,
    Read = 9,
    Card = 10,
}

/// A frame's payload being written.
#[derive(Default)]
struct Payload(Vec<u8>);

impl Payload {
    fn u32(&mut self, v: u32) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn u64(&mut self, v: u64) {
        self.0.extend_from_slice(&v.to_le_bytes());
    }

    fn bytes(&mut self, v: &[u8]) {
        self.u32(v.len() as u32);
        self.0.extend_from_slice(v);
    }
}

fn failed(why: impl std::fmt::Display) -> PixlError {
    PixlError::grade("gpu", format!("WebGPU mirror: {why}"))
}

/// The pipe to one session's child, and what the child knows by number.
/// `wgpu`'s handles are keys (they compare by identity), and a held key keeps
/// its buffer alive until [`Pipe::forget`].
// A handle's hash is its identity, which its interior mutability never moves.
#[allow(clippy::mutable_key_type)]
pub(crate) struct Pipe {
    child: Child,
    to: BufWriter<ChildStdin>,
    from: BufReader<ChildStdout>,
    buffers: HashMap<wgpu::Buffer, u32>,
    /// Buffer numbers given so far: a dropped one's is not given again.
    numbered: u32,
    pipelines: HashMap<wgpu::ComputePipeline, u32>,
    /// What the child's device binds, dispatches and aligns to.
    pub(crate) max_binding: u64,
    pub(crate) max_groups: u32,
    pub(crate) offset_align: u64,
    /// The child's adapter.
    pub(crate) name: String,
}

impl Drop for Pipe {
    fn drop(&mut self) {
        // Nothing is owed to a child being thrown away: these only reap it.
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

/// The child `PIXL_WEBGPU_MIRROR` names, started and greeted; `None` without
/// the variable or the `webgpu-mirror` feature.
pub(crate) fn open() -> Result<Option<Pipe>, PixlError> {
    let named = std::env::var_os("PIXL_WEBGPU_MIRROR");
    let Some(program) = named.filter(|_| cfg!(feature = "webgpu-mirror")) else {
        return Ok(None);
    };
    let mut child = Command::new(&program)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .spawn()
        .map_err(|e| failed(format!("{}: {e}", program.display())))?;
    let (Some(to), Some(from)) = (child.stdin.take(), child.stdout.take()) else {
        return Err(PixlError::invariant(
            "gpu",
            "the mirror's child has no pipes",
        ));
    };
    let mut pipe = Pipe {
        child,
        to: BufWriter::new(to),
        from: BufReader::new(from),
        buffers: HashMap::new(),
        numbered: 0,
        pipelines: HashMap::new(),
        max_binding: 0,
        max_groups: 0,
        offset_align: 0,
        name: String::new(),
    };
    let hello = pipe.ask(Op::Hello, &[])?;
    let Some((limits, name)) = hello.split_at_checked(32) else {
        return Err(failed("a short hello"));
    };
    let mut limit = limits
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| u64::from_le_bytes(*c));
    let mut next = || limit.next().ok_or_else(|| failed("a short hello"));
    // maxStorageBufferBindingSize and maxBufferSize: a buffer is bound whole.
    pipe.max_binding = next()?.min(next()?);
    pipe.max_groups = next()? as u32;
    pipe.offset_align = next()?;
    pipe.name = String::from_utf8_lossy(name).into_owned();
    Ok(Some(pipe))
}

impl Pipe {
    /// One frame down the pipe, its payload `head` then `tail` (a large body
    /// is not copied to join them).
    fn send(&mut self, op: Op, head: &[u8], tail: &[u8]) -> Result<(), PixlError> {
        let len = (head.len() + tail.len()) as u32;
        [
            &(op as u32).to_le_bytes()[..],
            &len.to_le_bytes(),
            head,
            tail,
        ]
        .into_iter()
        .try_for_each(|part| self.to.write_all(part))
        .map_err(failed)
    }

    /// A frame that is answered: sent, flushed and its answer read.
    fn ask(&mut self, op: Op, payload: &[u8]) -> Result<Vec<u8>, PixlError> {
        self.send(op, payload, &[])?;
        self.to.flush().map_err(failed)?;
        let mut head = [0u8; 8];
        self.from.read_exact(&mut head).map_err(failed)?;
        let [a, b, c, d, e, f, g, h] = head;
        let mut body = vec![0u8; u32::from_le_bytes([e, f, g, h]) as usize];
        self.from.read_exact(&mut body).map_err(failed)?;
        match u32::from_le_bytes([a, b, c, d]) {
            0 => Ok(body),
            _ => Err(failed(String::from_utf8_lossy(&body))),
        }
    }

    /// A shader module and its entry points, whose bindings are storage
    /// buffers, read-only where `read_only` says; binding 0's offset is
    /// dynamic (`device::open`'s layouts).
    pub(crate) fn module(
        &mut self,
        label: &str,
        source: &str,
        read_only: &[bool],
        entries: &[&str],
        pipelines: &[wgpu::ComputePipeline],
    ) -> Result<(), PixlError> {
        let mut p = Payload::default();
        p.bytes(label.as_bytes());
        p.bytes(source.as_bytes());
        p.u32(read_only.len() as u32);
        p.0.extend(read_only.iter().map(|&r| u8::from(r)));
        p.u32(entries.len() as u32);
        for (entry, pipeline) in entries.iter().zip(pipelines) {
            let id = self.pipelines.len() as u32;
            self.pipelines.insert(pipeline.clone(), id);
            p.u32(id);
            p.bytes(entry.as_bytes());
        }
        self.send(Op::Module, &p.0, &[])
    }

    /// The card pass's modules ([`super::card`], its pipelines there too): the
    /// pass's and the spread's.
    pub(crate) fn card(&mut self, source: &str, spread: &str) -> Result<(), PixlError> {
        let mut p = Payload::default();
        p.bytes(source.as_bytes());
        p.bytes(spread.as_bytes());
        self.send(Op::Card, &p.0, &[])
    }

    /// Wait for every pipeline: refused with every module's errors.
    pub(crate) fn built(&mut self) -> Result<(), PixlError> {
        self.ask(Op::Built, &[]).map(drop)
    }

    /// `buffer`'s number, the child making its own (zeroed, as WebGPU makes
    /// every buffer) the first time it is named.
    fn id(&mut self, buffer: &wgpu::Buffer) -> Result<u32, PixlError> {
        if let Some(&id) = self.buffers.get(buffer) {
            return Ok(id);
        }
        let id = self.numbered;
        self.numbered += 1;
        let mut p = Payload::default();
        p.u32(id);
        p.u64(buffer.size());
        self.send(Op::Create, &p.0, &[])?;
        self.buffers.insert(buffer.clone(), id);
        Ok(id)
    }

    /// `buffer` is gone for good.
    pub(crate) fn forget(&mut self, buffer: &wgpu::Buffer) {
        if let Some(id) = self.buffers.remove(buffer) {
            // Called from a drop: a broken pipe stays broken, and the next
            // frame reports it.
            let _ = self.send(Op::Drop, &id.to_le_bytes(), &[]);
        }
    }

    /// `bytes` into `buffer` from byte `at`.
    pub(crate) fn write(
        &mut self,
        buffer: &wgpu::Buffer,
        at: u64,
        bytes: &[u8],
    ) -> Result<(), PixlError> {
        let mut p = Payload::default();
        p.u32(self.id(buffer)?);
        p.u64(at);
        self.send(Op::Write, &p.0, bytes)
    }

    /// `clears` zeroed, then the queued work in order, its words in `params`.
    pub(super) fn batch(
        &mut self,
        clears: &[wgpu::Buffer],
        params: &[u8],
        queued: &[Queued],
        kernels: &super::pipelines::Pipelines,
    ) -> Result<(), PixlError> {
        for buffer in clears {
            let id = self.id(buffer)?;
            self.send(Op::Clear, &id.to_le_bytes(), &[])?;
        }
        if queued.is_empty() {
            return Ok(());
        }
        let mut p = Payload::default();
        p.bytes(params);
        p.u32(queued.len() as u32);
        for q in queued {
            // 0 a dispatch and its pipeline, 3 a copy, else a card pass and
            // what it draws: 1 with tested edges, 2 with the hardware's.
            match &q.pass {
                Pass::Compute { runs, .. } => {
                    let Some(&pipeline) = self.pipelines.get(&kernels.of(*runs)?) else {
                        return Err(PixlError::invariant(
                            "gpu",
                            "a pipeline the mirror never saw",
                        ));
                    };
                    p.u32(0);
                    p.u32(pipeline);
                }
                Pass::Card { edges, .. } => p.u32(match edges {
                    Edges::Tested => 1,
                    Edges::Hardware => 2,
                }),
                Pass::Copy { from, to, words } => {
                    p.u32(3);
                    p.u32(self.id(from)?);
                    p.u32(self.id(to)?);
                    p.u64(words * 4);
                    continue;
                }
            }
            p.u32(q.binds.len() as u32);
            for buffer in &q.binds {
                let id = self.id(buffer)?;
                p.u32(id);
            }
            p.u32(q.at as u32);
            p.u32(q.bytes as u32);
            match &q.pass {
                Pass::Compute { groups, .. } => {
                    p.u32(groups[0]);
                    p.u32(groups[1]);
                }
                Pass::Card {
                    edges: _,
                    targets,
                    vertices,
                    into,
                    at,
                    stride,
                } => {
                    p.u32(targets.samples);
                    p.u32(targets.size[0]);
                    p.u32(targets.size[1]);
                    p.u32(*vertices);
                    p.u32(self.id(into)?);
                    p.u64(at * 4);
                    p.u32(stride * 4);
                }
                // Written whole above.
                Pass::Copy { .. } => {}
            }
        }
        self.send(Op::Batch, &p.0, &[])
    }

    /// `len` words of each buffer from word `at`, as the child holds them.
    pub(crate) fn read(
        &mut self,
        wants: &[(&wgpu::Buffer, u64, u64)],
    ) -> Result<Vec<Vec<u32>>, PixlError> {
        let mut p = Payload::default();
        p.u32(wants.len() as u32);
        for &(buffer, at, len) in wants {
            p.u32(self.id(buffer)?);
            p.u64(at * 4);
            p.u64(len * 4);
        }
        let body = self.ask(Op::Read, &p.0)?;
        let mut rest = &body[..];
        wants
            .iter()
            .map(|&(_, _, len)| {
                let Some((these, after)) = rest.split_at_checked(len as usize * 4) else {
                    return Err(failed("a short read"));
                };
                rest = after;
                let mut words = vec![0u32; len as usize];
                bytemuck::cast_slice_mut::<u32, u8>(&mut words).copy_from_slice(these);
                Ok(words)
            })
            .collect()
    }
}
