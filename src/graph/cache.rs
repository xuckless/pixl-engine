//! The caller-owned render cache: node outputs by [`NodeKey`], within a
//! stated byte budget, least recently used evicted first; and pinned
//! values (held measurements) by node.

use std::any::Any;
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};
use std::hash::{BuildHasherDefault, Hasher};
use std::ops::Range;
use std::sync::{Arc, Mutex, MutexGuard, Weak};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};
use smallvec::SmallVec;

use super::kind::Written;
use super::plan::{Rows, Trail};
use super::{Rect, RenderSpan, Resources, Uid, Value};
use crate::gpu::exec::{Late, Resident, Slot};
use crate::gpu::spec::ParityClass;
use crate::time::{Rational, Time};

/// A Merkle key over a node instance: SHA-256 of its kind name, its
/// payload's digest ([`super::named`]'s, with each curve's path and sampled
/// bits), what that payload names outside itself
/// ([`RenderCache::outside`]), its inputs' keys (with their ports),
/// its rectangle, the render's scale, and its time only when the node or
/// anything upstream varies with time. Compared in full.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct NodeKey(pub [u8; 32]);

/// Hashes a [`NodeKey`] for a table by its own first bytes: a digest is as even as a
/// hash made of it again.
#[derive(Clone, Copy, Default)]
pub(crate) struct Even(u64);

impl Hasher for Even {
    fn write(&mut self, bytes: &[u8]) {
        for (k, b) in bytes.iter().take(8).enumerate() {
            self.0 ^= u64::from(*b) << (8 * k);
        }
    }

    /// The length said before the bytes, one for every key.
    fn write_usize(&mut self, _: usize) {}

    fn finish(&self) -> u64 {
        self.0
    }
}

/// Multiply-and-shift over what a table's key writes: for a uid or an address,
/// which a table by [`Even`] would put side by side.
#[derive(Clone, Copy, Default)]
pub(crate) struct Mixed(u64);

impl Hasher for Mixed {
    fn write(&mut self, bytes: &[u8]) {
        for chunk in bytes.chunks(8) {
            let mut word = [0; 8];
            word[..chunk.len()].copy_from_slice(chunk);
            self.write_u64(u64::from_le_bytes(word));
        }
    }

    fn write_u64(&mut self, v: u64) {
        self.0 = (self.0.rotate_left(32) ^ v).wrapping_mul(0x9e37_79b9_7f4a_7c15);
    }

    fn write_u128(&mut self, v: u128) {
        self.write_u64(v as u64);
        self.write_u64((v >> 64) as u64);
    }

    fn write_usize(&mut self, v: usize) {
        self.write_u64(v as u64);
    }

    fn finish(&self) -> u64 {
        self.0 ^ (self.0 >> 32)
    }
}

type Keyed<V> = HashMap<NodeKey, V, BuildHasherDefault<Even>>;
pub(crate) type Keys = HashSet<NodeKey, BuildHasherDefault<Even>>;

impl NodeKey {
    #[expect(clippy::too_many_arguments)]
    pub(crate) fn of(
        kind: &str,
        payload: &[u8],
        outside: &[u8],
        inputs: &[(usize, NodeKey)],
        rect: Option<Rect>,
        scale: Rational,
        span: RenderSpan,
        at: Option<Time>,
        device: u64,
        inked: Option<usize>,
    ) -> NodeKey {
        // Every length and what is there first, then the parts end to end: two
        // keys' bytes are the same only where every part is. Most are under
        // three of the digest's blocks.
        let one = Rational::raw(1, 1);
        let parts = [
            (rect.is_some(), 1u8),
            (scale != one, 2),
            (matches!(span, RenderSpan::Interval { .. }), 4),
            (at.is_some(), 8),
            (inked.is_some(), 16),
        ];
        let mut b: SmallVec<[u8; 256]> = SmallVec::new();
        for len in [kind.len(), payload.len(), outside.len(), inputs.len()] {
            b.extend_from_slice(&(len as u64).to_le_bytes()[..6]);
        }
        b.push(parts.iter().filter(|p| p.0).map(|p| p.1).sum());
        // The device that made it: 0 the CPU, else the session's number
        // (a GPU's value is held to a tolerance, not the CPU's bits).
        b.extend_from_slice(&device.to_le_bytes());
        b.extend_from_slice(kind.as_bytes());
        b.extend_from_slice(payload);
        b.extend_from_slice(outside);
        for (port, k) in inputs {
            b.extend_from_slice(&(*port as u32).to_le_bytes());
            b.extend_from_slice(&k.0);
        }
        if let Some(r) = rect {
            b.extend_from_slice(&r.x.to_le_bytes());
            b.extend_from_slice(&r.y.to_le_bytes());
            b.extend_from_slice(&r.width.to_le_bytes());
            b.extend_from_slice(&r.height.to_le_bytes());
        }
        let duration = match span {
            RenderSpan::Instant => None,
            RenderSpan::Interval { duration } => Some(duration.to_rational()),
        };
        let of = [
            Some(scale).filter(|s| *s != one),
            duration,
            at.map(Time::to_rational),
        ];
        for r in of.into_iter().flatten() {
            b.extend_from_slice(&r.num.to_le_bytes());
            b.extend_from_slice(&r.den.to_le_bytes());
        }
        // Made on its ink alone (`Op::ink`), and so many pixels round it:
        // smaller than `rect`.
        if let Some(round) = inked {
            b.extend_from_slice(&(round as u64).to_le_bytes());
        }
        NodeKey(Sha256::digest(&b).into())
    }

    /// The key of a part a node keeps of its own work on device `device` (0
    /// the host), named by all it is made from (`of`, written out) and nothing
    /// else: a scene's tables, and a mesh's share of them.
    pub(crate) fn part(kind: &str, of: &dyn std::fmt::Debug, device: u64) -> NodeKey {
        NodeKey(
            Sha256::new()
                .chain_update(b"part")
                .chain_update((kind.len() as u64).to_le_bytes())
                .chain_update(kind)
                .chain_update(device.to_le_bytes())
                .chain_update(format!("{of:?}"))
                .finalize()
                .into(),
        )
    }

    /// The key a session's shelf of paths' words is kept under
    /// (`gpu::device`), by the session's number.
    #[cfg(feature = "gpu")]
    pub(crate) fn shelf(device: u64) -> NodeKey {
        NodeKey(
            Sha256::new()
                .chain_update(b"paths' shelf")
                .chain_update(device.to_le_bytes())
                .finalize()
                .into(),
        )
    }

    /// The key node `uid`'s last view on device `device` is kept under
    /// (`plan::moved`).
    pub(crate) fn view(uid: Uid, device: u64) -> NodeKey {
        NodeKey(
            Sha256::new()
                .chain_update(b"last view")
                .chain_update(uid.0.to_le_bytes())
                .chain_update(device.to_le_bytes())
                .finalize()
                .into(),
        )
    }

    /// The key under which `Shapes` node `uid`'s last list is noted
    /// (`gpu::kernels`).
    pub(crate) fn listed(uid: Uid) -> NodeKey {
        NodeKey(
            Sha256::new()
                .chain_update(b"last list")
                .chain_update(uid.0.to_le_bytes())
                .finalize()
                .into(),
        )
    }

    /// The key a pinned value stands under: its node and the pin's serial,
    /// so a re-pin invalidates everything computed from the old value.
    fn pinned(uid: Uid, serial: u64) -> NodeKey {
        NodeKey(
            Sha256::new()
                .chain_update(b"pinned")
                .chain_update(uid.0.to_le_bytes())
                .chain_update(serial.to_le_bytes())
                .finalize()
                .into(),
        )
    }
}

/// Node outputs kept between renders, owned by the caller and shared by
/// `Arc`. Nothing in it is a decision: the budget is the caller's, the
/// eviction is least-recently-used (pictures before the small states that
/// make them, up to a quarter of the budget), a pin is the caller's.
pub struct RenderCache {
    budget: usize,
    inner: Mutex<Inner>,
}

struct Inner {
    map: Keyed<Entry>,
    /// Every output and every state, each filed once at a stamp no later than
    /// its `used_at` (a read leaves it where it is; [`Inner::oldest`] files it
    /// again), and the bytes of each class.
    ages: [BTreeMap<u64, NodeKey>; 2],
    of: [usize; 2],
    pins: HashMap<Uid, (Value, NodeKey), BuildHasherDefault<Mixed>>,
    tick: u64,
    serial: u64,
    /// The caller's resources seen in keys, by address: a serial never given
    /// twice. The `Weak` keeps the allocation, so an address held here is
    /// still the same value, and `Arc::get_mut` cannot change it in place.
    seen: HashMap<usize, (u64, Box<dyn Live>), BuildHasherDefault<Mixed>>,
    /// The still keys of what the last layered render asked for
    /// ([`RenderCache::asked`]).
    layered: Keys,
    /// What the last render of a whole request found.
    trail: Option<Arc<Trail>>,
    /// What late renders made, held until their checks are read.
    late: Vec<(Arc<Late>, Filing)>,
}

/// What a render that has passed its checks gives the cache.
pub(crate) struct Filing {
    /// Kept device values it checked.
    pub(crate) passed: Vec<(NodeKey, Resident)>,
    /// Its nodes' outputs.
    pub(crate) outputs: VecDeque<(NodeKey, Slot, Verdict, Said)>,
    /// What nodes keep of their own.
    pub(crate) states: Vec<(NodeKey, Resident)>,
}

/// A `Weak` of any resource type.
trait Live: Send + Sync {
    fn live(&self) -> bool;
}

impl<T: ?Sized + Send + Sync> Live for Weak<T> {
    fn live(&self) -> bool {
        self.strong_count() > 0
    }
}

impl Inner {
    /// Evict until `most` bytes are held: outputs, the least recently used
    /// first, while the states are within [`STATES_SHARE`] of `most`, else the
    /// least recently used of both. A picture is made again from states in a
    /// pass; a state is small and took the host's time.
    fn shrink(&mut self, most: usize) {
        while self.used() > most {
            let [output, state] = [0, 1].map(|c| self.oldest(c));
            let class = match (output, state) {
                (None, None) => break,
                (Some(_), None) => 0,
                (None, Some(_)) => 1,
                (Some(_), Some(_)) if self.of[1] <= most / STATES_SHARE => 0,
                (Some(o), Some(s)) => usize::from(s < o),
            };
            if let Some((_, oldest)) = self.ages[class].pop_first()
                && let Some(e) = self.map.remove(&oldest)
            {
                self.of[class] -= e.bytes;
            }
        }
    }

    fn used(&self) -> usize {
        self.of.iter().sum()
    }

    /// When `class`'s least recently used entry was used, which is then the
    /// first filed. An entry read since it was filed is filed again where it
    /// was read, only now that the order is asked for: no later entry can be
    /// older than the first one found where it says.
    fn oldest(&mut self, class: usize) -> Option<u64> {
        loop {
            let (&filed, &key) = self.ages[class].first_key_value()?;
            let e = self.map.get_mut(&key)?;
            if e.used_at == filed {
                return Some(filed);
            }
            e.filed = e.used_at;
            self.ages[class].remove(&filed);
            self.ages[class].insert(e.filed, key);
        }
    }

    /// What is kept under `key`, now the most recently used: its stamp alone
    /// moves.
    fn held(&mut self, key: &NodeKey) -> Option<Held> {
        let e = self.map.get_mut(key)?;
        self.tick += 1;
        e.used_at = self.tick;
        Some(e.value.clone())
    }

    /// [`RenderCache::keep`] within `budget`.
    fn keep(&mut self, key: NodeKey, value: Held, bytes: usize, budget: usize) {
        if bytes > budget {
            return;
        }
        self.tick += 1;
        let (tick, class) = (self.tick, value.class());
        if let Some(old) = self.map.insert(
            key,
            Entry {
                value,
                bytes,
                used_at: tick,
                filed: tick,
            },
        ) {
            let was = old.value.class();
            self.of[was] -= old.bytes;
            self.ages[was].remove(&old.filed);
        }
        self.ages[class].insert(tick, key);
        self.of[class] += bytes;
        self.shrink(budget);
    }

    /// [`RenderCache::serial`] under the lock.
    fn serial<T: ?Sized + Send + Sync + 'static>(&mut self, value: &Arc<T>) -> u64 {
        let address = Arc::as_ptr(value).cast::<()>() as usize;
        if let Some((serial, _)) = self.seen.get(&address) {
            return *serial;
        }
        self.seen.retain(|_, (_, w)| w.live());
        self.serial += 1;
        let weak = Box::new(Arc::downgrade(value));
        self.seen.insert(address, (self.serial, weak));
        self.serial
    }

    /// Append which resource `map[name]` is, if there is one, tagged by table.
    fn identify<T: ?Sized + Send + Sync + 'static>(
        &mut self,
        table: u8,
        map: &HashMap<String, Arc<T>>,
        name: &str,
        out: &mut Vec<u8>,
    ) {
        let Some(held) = map.get(name) else { return };
        let serial = self.serial(held);
        out.push(table);
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name.as_bytes());
        out.extend_from_slice(&serial.to_le_bytes());
    }

    /// [`Self::identify`] in every table of `res`.
    fn named(&mut self, res: &Resources, s: &str, out: &mut Vec<u8>) {
        self.identify(0, &res.stills, s, out);
        self.identify(1, &res.plugins, s, out);
        self.identify(2, &res.frame_sources, s, out);
        self.identify(3, &res.audio_sources, s, out);
        self.identify(4, &res.files, s, out);
        self.identify(5, &res.fonts, s, out);
        self.identify(6, &res.gpu_frames, s, out);
        self.identify(7, &res.meshes, s, out);
        self.identify(8, &res.pixels, s, out);
    }

    /// [`RenderCache::get`] under the lock.
    fn output(&mut self, key: &NodeKey) -> Option<(Slot, Verdict, Said)> {
        match self.held(key)? {
            Held::Output(slot, verdict, said) => Some((slot, verdict, said)),
            Held::State(_) => None,
        }
    }
}

/// Whether `res` holds no resource a payload could name.
fn no_resources(res: &Resources) -> bool {
    res.stills.is_empty()
        && res.plugins.is_empty()
        && res.frame_sources.is_empty()
        && res.audio_sources.is_empty()
        && res.files.is_empty()
        && res.fonts.is_empty()
        && res.gpu_frames.is_empty()
        && res.meshes.is_empty()
        && res.pixels.is_empty()
}

/// Whether a string under `key` is a path: `FileSource::Path` and the
/// `RasterRef` paths.
fn path(key: &Option<String>) -> bool {
    matches!(key.as_deref(), Some("Path" | "Png" | "Tiff" | "Jxl"))
}

/// Append the length and modification time of each file `names` states a path
/// to.
fn stamp(names: &[(Option<String>, String)], out: &mut Vec<u8>) {
    for (_, s) in names.iter().filter(|(key, _)| path(key)) {
        // A file that cannot be read adds nothing: its node refuses.
        if let Ok(m) = std::fs::metadata(s) {
            let changed = m.modified().ok();
            let changed = changed.and_then(|t| t.duration_since(UNIX_EPOCH).ok());
            out.push(9);
            out.extend_from_slice(&m.len().to_le_bytes());
            out.extend_from_slice(&changed.map_or(0, |d| d.as_nanos()).to_le_bytes());
        }
    }
}

/// Whether a kept output has passed the check (Pass 98). A value on the host
/// was checked when it was made; one a device made and no render has checked is
/// checked by the first render that reads it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Verdict {
    Passed,
    /// A device value nobody has checked.
    Due,
}

/// What a node's report said of a value when it was made, for a later render
/// that makes another picture from it (a source at a proxy scale).
#[derive(Debug, Clone)]
pub(crate) struct Said {
    pub(crate) detail: Option<Cow<'static, str>>,
    pub(crate) parity: ParityClass,
}

/// What an entry holds.
#[derive(Clone)]
#[allow(clippy::large_enum_variant)]
enum Held {
    /// A node's output, whether it has been checked, and what was said of it.
    Output(Slot, Verdict, Said),
    /// A simulation's state after a step (`nodes::sim`), typed by its node.
    State(Arc<dyn Any + Send + Sync>),
}

/// States keep this part of the budget, one in so many, from outputs.
const STATES_SHARE: usize = 4;

impl Held {
    /// Its place in [`Inner::ages`].
    fn class(&self) -> usize {
        match self {
            Held::Output(..) => 0,
            Held::State(_) => 1,
        }
    }
}

struct Entry {
    value: Held,
    bytes: usize,
    used_at: u64,
    /// Its stamp in [`Inner::ages`].
    filed: u64,
}

impl RenderCache {
    /// A cache holding at most `budget_bytes` of values (pins not counted).
    pub fn new(budget_bytes: usize) -> Arc<RenderCache> {
        Arc::new(RenderCache {
            budget: budget_bytes,
            inner: Mutex::new(Inner {
                map: Keyed::default(),
                ages: Default::default(),
                of: [0; 2],
                pins: HashMap::default(),
                tick: 0,
                serial: 0,
                seen: HashMap::default(),
                layered: Keys::default(),
                trail: None,
                late: Vec::new(),
            }),
        })
    }

    fn lock(&self) -> MutexGuard<'_, Inner> {
        match self.inner.lock() {
            Ok(g) => g,
            Err(e) => e.into_inner(),
        }
    }

    /// What a payload's strings `names` (each with its key) name outside it,
    /// for its [`NodeKey`]: the identity
    /// of every resource whose key (or plug-in id) is one of its strings, then
    /// the length and modification time of every file it states a path to.
    /// A string that only happens to equal a key costs a recompute, never a
    /// stale value. A file replaced by one of the same length and time is not
    /// seen. The lock is taken once, not at all where the caller holds no
    /// resource, and no file is read under it.
    pub(crate) fn outside(&self, names: &[(Option<String>, String)], res: &Resources) -> Vec<u8> {
        let mut out = Vec::new();
        if !no_resources(res) && !names.is_empty() {
            let mut g = self.lock();
            for (_, s) in names {
                g.named(res, s, &mut out);
            }
        }
        stamp(names, &mut out);
        out
    }

    /// [`Self::outside`] of each of a pass's `nodes`, a row each, and each
    /// one's pin: the lock taken once for all of them, and no file read under
    /// it.
    pub(super) fn around<'a>(
        &self,
        nodes: impl ExactSizeIterator<Item = (Uid, &'a Written)> + Clone,
        res: &Resources,
    ) -> (Rows<u8>, Vec<Option<(Value, NodeKey)>>) {
        let mut out = Rows::with_rows(nodes.len());
        let mut pins = Vec::with_capacity(nodes.len());
        let (none, mut paths) = (no_resources(res), false);
        // Where in `out` what each string names lies, by its print: the
        // caller's tables are asked once a string a pass, however many nodes
        // state it.
        let mut found: HashMap<u64, (&str, Range<usize>), BuildHasherDefault<Even>> =
            HashMap::default();
        let mut g = self.lock();
        for (uid, written) in nodes.clone() {
            pins.push(g.pins.get(&uid).cloned());
            if !none {
                for ((_, s), &print) in written.names.iter().zip(&written.prints) {
                    match found.get(&print) {
                        Some((of, at)) if *of == s.as_str() => {
                            out.flat.extend_from_within(at.clone());
                        }
                        Some(_) | None => {
                            let from = out.flat.len();
                            g.named(res, s, &mut out.flat);
                            found.insert(print, (s, from..out.flat.len()));
                        }
                    }
                }
            }
            paths = paths || written.names.iter().any(|(key, _)| path(key));
            out.end();
        }
        drop(g);
        if paths {
            let mut stamped = Rows::with_rows(nodes.len());
            for (n, (_, written)) in nodes.enumerate() {
                stamped.flat.extend_from_slice(&out[n]);
                stamp(&written.names, &mut stamped.flat);
                stamped.end();
            }
            out = stamped;
        }
        (out, pins)
    }

    /// A number never given twice, the same for `value` for as long as it is
    /// held: what tells one resource, or one part a node made, from another
    /// in a [`NodeKey::part`].
    pub(crate) fn serial<T: ?Sized + Send + Sync + 'static>(&self, value: &Arc<T>) -> u64 {
        self.lock().serial(value)
    }

    /// Hold `value` as node `uid`'s output in every render until unpinned
    /// (a held measurement): the node is not evaluated; its type must be
    /// the node's output type.
    pub fn pin(&self, uid: Uid, value: Value) {
        let mut g = self.lock();
        g.serial += 1;
        let key = NodeKey::pinned(uid, g.serial);
        g.pins.insert(uid, (value, key));
    }

    /// Let node `uid` be evaluated again, dropping what `pin` held for it.
    pub fn unpin(&self, uid: Uid) {
        self.lock().pins.remove(&uid);
    }

    /// The bytes the caller allowed.
    pub(crate) fn budget(&self) -> usize {
        self.budget
    }

    /// Bytes of values held (pins not counted).
    pub fn used(&self) -> usize {
        self.lock().used()
    }

    /// Drop every entry and pin.
    pub fn clear(&self) {
        let mut g = self.lock();
        g.map.clear();
        g.ages = Default::default();
        g.pins.clear();
        g.trail = None;
        g.late.clear();
        g.of = [0; 2];
    }

    /// Whether no node is pinned.
    pub(crate) fn unpinned(&self) -> bool {
        self.lock().pins.is_empty()
    }

    pub(crate) fn pinned(&self, uid: Uid) -> Option<(Value, NodeKey)> {
        self.lock().pins.get(&uid).cloned()
    }

    pub(crate) fn get(&self, key: &NodeKey) -> Option<(Slot, Verdict, Said)> {
        self.lock().output(key)
    }

    /// [`Self::get`] of each of `keys`, in their order, under one lock.
    pub(crate) fn get_all(&self, keys: &[NodeKey]) -> Vec<Option<(Slot, Verdict, Said)>> {
        let mut g = self.lock();
        keys.iter().map(|key| g.output(key)).collect()
    }

    /// The simulation state kept under `key`.
    pub(crate) fn state(&self, key: &NodeKey) -> Option<Arc<dyn Any + Send + Sync>> {
        match self.held(key)? {
            Held::State(state) => Some(state),
            Held::Output(..) => None,
        }
    }

    /// The still keys (a node's key but for rectangles) of the layered and
    /// placed pictures this render asks for, and of what lies under its
    /// layers, given for those the render before it did: a picture in both,
    /// under a layer that is not, is the one worth keeping whole, and a placed
    /// one in both stands still.
    pub(crate) fn asked(&self, now: Keys) -> Keys {
        std::mem::replace(&mut self.lock().layered, now)
    }

    /// What the last render that ended found ([`Trail`]).
    pub(crate) fn trail(&self) -> Option<Arc<Trail>> {
        self.lock().trail.clone()
    }

    pub(crate) fn leave(&self, trail: Trail) {
        self.lock().trail = Some(Arc::new(trail));
    }

    /// Plan the next render as if none came before.
    #[cfg(test)]
    pub(crate) fn forget(&self) {
        self.lock().trail = None;
    }

    fn held(&self, key: &NodeKey) -> Option<Held> {
        self.lock().held(key)
    }

    /// [`Self::state`] of each of `keys`, under one lock.
    pub(crate) fn states(&self, keys: &[NodeKey]) -> Vec<Option<Arc<dyn Any + Send + Sync>>> {
        let mut g = self.lock();
        keys.iter()
            .map(|key| match g.held(key)? {
                Held::State(state) => Some(state),
                Held::Output(..) => None,
            })
            .collect()
    }

    /// Keep `value` under `key`, evicting the least recently used entries
    /// to fit; a value larger than the whole budget is not kept.
    pub(crate) fn put(&self, key: NodeKey, value: &Slot, verdict: Verdict, said: Said) {
        let held = Held::Output(value.clone(), verdict, said);
        self.keep(key, held, value.bytes());
    }

    /// `of`, the device value kept under `key`, has passed its check. Nothing
    /// where the entry has gone or holds another buffer; its age and bytes
    /// stay.
    pub(crate) fn passed(&self, key: &NodeKey, of: &Resident) {
        if let Some(Entry {
            value: Held::Output(Slot::Device(r) | Slot::Both(_, r), verdict, _),
            ..
        }) = self.lock().map.get_mut(key)
            && Arc::ptr_eq(&r.buffer, &of.buffer)
        {
            *verdict = Verdict::Passed;
        }
    }

    /// Take in what a render that has passed made.
    pub(crate) fn file(&self, filing: Filing) {
        for (key, of) in &filing.passed {
            self.passed(key, of);
        }
        for (key, slot, verdict, said) in filing.outputs {
            self.put(key, &slot, verdict, said);
        }
        for (key, kept) in filing.states {
            let bytes = kept.bytes();
            self.put_state(key, Arc::new(kept), bytes);
        }
    }

    /// Hold what a late render made until `late` says it may be filed: no
    /// render is handed any of it before.
    pub(crate) fn file_after(&self, late: Arc<Late>, filing: Filing) {
        self.lock().late.push((late, filing));
    }

    /// File what the late renders whose checks have been read and passed
    /// made, and drop what those that failed did. Never waits.
    pub(crate) fn arrive(&self) {
        let held = std::mem::take(&mut self.lock().late);
        for (late, filing) in held {
            match late.passed() {
                Some(true) => self.file(filing),
                Some(false) => {}
                None => self.lock().late.push((late, filing)),
            }
        }
    }

    /// Keep a simulation's state of `bytes` bytes, as [`Self::put`] does.
    pub(crate) fn put_state(&self, key: NodeKey, state: Arc<dyn Any + Send + Sync>, bytes: usize) {
        self.keep(key, Held::State(state), bytes);
    }

    /// [`Self::put_state`] of each state with its bytes, under one lock.
    pub(crate) fn put_states(
        &self,
        states: impl IntoIterator<Item = (NodeKey, Arc<dyn Any + Send + Sync>, usize)>,
    ) {
        let mut g = self.lock();
        for (key, state, bytes) in states {
            g.keep(key, Held::State(state), bytes, self.budget);
        }
    }

    fn keep(&self, key: NodeKey, value: Held, bytes: usize) {
        self.lock().keep(key, value, bytes, self.budget);
    }

    /// Drop the entry under `key`, if there is one.
    pub(crate) fn remove(&self, key: &NodeKey) {
        let mut g = self.lock();
        if let Some(e) = g.map.remove(key) {
            let class = e.value.class();
            g.of[class] -= e.bytes;
            g.ages[class].remove(&e.filed);
        }
    }

    /// Evict until `bytes` more would fit the budget.
    pub(crate) fn room(&self, bytes: usize) {
        self.lock().shrink(self.budget.saturating_sub(bytes));
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two of three fit: the one read last stays, whatever the order kept.
    #[test]
    fn the_least_recently_used_entry_goes_first() {
        let cache = RenderCache::new(20);
        let key = |k: u8| NodeKey([k; 32]);
        let put = |k| cache.put_state(key(k), Arc::new(k), 10);
        let held =
            || [1, 2, 3].map(|k| cache.inner.lock().expect("held").map.contains_key(&key(k)));
        put(1);
        put(2);
        assert!(cache.state(&key(1)).is_some());
        put(3);
        assert_eq!((held(), cache.used()), ([true, false, true], 20));
        cache.room(10);
        assert_eq!((held(), cache.used()), ([false, false, true], 10));
    }

    /// Outputs make room for each other before they take a small state's, which
    /// goes once the states hold more than their share.
    #[test]
    fn outputs_do_not_push_small_states_out() {
        let cache = RenderCache::new(40);
        let key = |k: u8| NodeKey([k; 32]);
        let picture = |k: u8| {
            let slot = Slot::Host(Value::Scalar(0.0));
            let said = Said {
                detail: None,
                parity: ParityClass::Exact,
            };
            cache.keep(key(k), Held::Output(slot, Verdict::Passed, said), 15);
        };
        let held = |k: u8| cache.inner.lock().expect("held").map.contains_key(&key(k));
        cache.put_state(key(1), Arc::new(()), 10);
        for k in 2..6 {
            picture(k);
        }
        assert_eq!([1, 2, 3, 4, 5].map(held), [true, false, false, true, true]);
        cache.put_state(key(6), Arc::new(()), 10);
        assert_eq!([1, 4, 5, 6].map(held), [false, true, true, true]);
    }

    /// Eviction is what it was when every read moved its entry: over random
    /// reads and writes, the same keys stay as by a plain list held to that
    /// rule.
    #[test]
    fn eviction_follows_the_order_of_use() {
        const BUDGET: usize = 100;
        let cache = RenderCache::new(BUDGET);
        let key = |k: u8| NodeKey([k; 32]);
        // Each entry's key, class, bytes and last use.
        let mut model: Vec<(u8, usize, usize, u64)> = Vec::new();
        let shrink = |model: &mut Vec<(u8, usize, usize, u64)>, most: usize| {
            while model.iter().map(|e| e.2).sum::<usize>() > most {
                let states = model
                    .iter()
                    .filter(|e| e.1 == 1)
                    .map(|e| e.2)
                    .sum::<usize>();
                let has = |c| model.iter().any(|e| e.1 == c);
                let only_outputs = has(0) && has(1) && states <= most / STATES_SHARE;
                let oldest = model
                    .iter()
                    .enumerate()
                    .filter(|(_, e)| !only_outputs || e.1 == 0)
                    .min_by_key(|(_, e)| e.3)
                    .map(|(i, _)| i);
                model.remove(oldest.expect("bytes held by an entry"));
            }
        };
        let mut seed = 0x2545_f491_4f6c_dd1du64;
        let mut random = |below: u64| {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed % below
        };
        for tick in 0..4000 {
            let k = random(24) as u8;
            match random(8) {
                0..=1 => {
                    let (class, bytes) = (random(2) as usize, random(30) as usize + 1);
                    let value = match class {
                        0 => Held::Output(
                            Slot::Host(Value::Scalar(0.0)),
                            Verdict::Passed,
                            Said {
                                detail: None,
                                parity: ParityClass::Exact,
                            },
                        ),
                        _ => Held::State(Arc::new(())),
                    };
                    cache.keep(key(k), value, bytes);
                    model.retain(|e| e.0 != k);
                    model.push((k, class, bytes, tick));
                    shrink(&mut model, BUDGET);
                }
                2..=5 => {
                    cache.held(&key(k));
                    if let Some(e) = model.iter_mut().find(|e| e.0 == k) {
                        e.3 = tick;
                    }
                }
                6 => {
                    cache.remove(&key(k));
                    model.retain(|e| e.0 != k);
                }
                _ => {
                    let more = random(40) as usize;
                    cache.room(more);
                    shrink(&mut model, BUDGET - more);
                }
            }
            let held = cache.inner.lock().expect("held");
            assert_eq!(held.map.len(), model.len(), "at {tick}");
            assert!(
                model.iter().all(|e| held.map.contains_key(&key(e.0))),
                "at {tick}"
            );
        }
    }

    #[test]
    fn a_rewritten_file_under_a_path_changes_the_key() {
        let cache = RenderCache::new(0);
        let path = std::env::temp_dir().join(format!("pixl-cache-key-{}", std::process::id()));
        let names = [(
            Some("Path".to_owned()),
            path.to_str().expect("utf-8").to_owned(),
        )];
        let res = Resources::empty();
        let key = || cache.outside(&names, &res);
        std::fs::write(&path, b"one").expect("written");
        let one = key();
        assert_eq!(key(), one);
        std::fs::write(&path, b"three").expect("written");
        assert_ne!(key(), one);
        std::fs::remove_file(&path).expect("removed");
    }
}
