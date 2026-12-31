//! PDF functions (ISO 32000-1 §7.10): sampled (type 0) of any number of
//! inputs, exponential (2), stitching (3) and the PostScript calculator (4).
//! One this reader cannot evaluate keeps its reason ([`Function::unsupported`]),
//! so the caller can list it in `skipped`.

use super::file::PdfFile;
use super::filter::MAX_DECODED;
use super::object::{Dict, Object};
use crate::error::PixlError;

/// The deepest stitching and calculator nesting read.
const MAX_DEPTH: usize = 8;
/// The most numbers one function and its parts may hold together: samples,
/// coefficients, bounds and calculator text. A four-input table of 17 places a
/// side and four outputs is a tenth of it.
const MAX_SAMPLES: usize = 1 << 22;
/// The most parts of one function, each counted every time it is named: a
/// stitching function that names itself or its siblings multiplies them.
const MAX_NODES: usize = 4096;
/// The most functions one stitching function joins.
const MAX_STITCHED: usize = 256;
/// The most inputs a sampled function may have (each doubles the samples read
/// for one value).
const MAX_INPUTS: usize = 8;
/// The most operators and operands one calculator may hold, and the deepest
/// its stack may grow (the standard asks for 100).
const MAX_PROGRAM: usize = 1 << 16;
const MAX_STACK: usize = 256;

/// A function: its inputs held to `domain`, its outputs to `range` when it
/// has one.
#[derive(Debug, Clone, PartialEq)]
pub struct Function {
    domain: Vec<[f64; 2]>,
    range: Vec<[f64; 2]>,
    kind: Kind,
}

#[derive(Debug, Clone, PartialEq)]
enum Kind {
    Sampled {
        /// Samples along each input; the first input's run fastest.
        size: Vec<usize>,
        /// `0..=1`, a value's outputs together.
        samples: Vec<f64>,
        encode: Vec<[f64; 2]>,
        decode: Vec<[f64; 2]>,
    },
    Exponential {
        c0: Vec<f64>,
        c1: Vec<f64>,
        n: f64,
    },
    Stitching {
        functions: Vec<Function>,
        bounds: Vec<f64>,
        encode: Vec<[f64; 2]>,
    },
    Calculator(Vec<Step>),
    Unsupported(String),
}

/// One step of a calculator.
#[derive(Debug, Clone, PartialEq)]
enum Step {
    Push(f64),
    Op(Op),
    /// Taken when the value on the stack is not 0, else the second.
    If(Vec<Step>, Vec<Step>),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Op {
    Abs,
    Add,
    And,
    Atan,
    Bitshift,
    Ceiling,
    Copy,
    Cos,
    Cvi,
    Cvr,
    Div,
    Dup,
    Eq,
    Exch,
    Exp,
    Floor,
    Ge,
    Gt,
    Idiv,
    Index,
    Le,
    Ln,
    Log,
    Lt,
    Mod,
    Mul,
    Ne,
    Neg,
    Not,
    Or,
    Pop,
    Roll,
    Round,
    Sin,
    Sqrt,
    Sub,
    Truncate,
    Xor,
}

const OPS: [(&str, Op); 38] = [
    ("abs", Op::Abs),
    ("add", Op::Add),
    ("and", Op::And),
    ("atan", Op::Atan),
    ("bitshift", Op::Bitshift),
    ("ceiling", Op::Ceiling),
    ("copy", Op::Copy),
    ("cos", Op::Cos),
    ("cvi", Op::Cvi),
    ("cvr", Op::Cvr),
    ("div", Op::Div),
    ("dup", Op::Dup),
    ("eq", Op::Eq),
    ("exch", Op::Exch),
    ("exp", Op::Exp),
    ("floor", Op::Floor),
    ("ge", Op::Ge),
    ("gt", Op::Gt),
    ("idiv", Op::Idiv),
    ("index", Op::Index),
    ("le", Op::Le),
    ("ln", Op::Ln),
    ("log", Op::Log),
    ("lt", Op::Lt),
    ("mod", Op::Mod),
    ("mul", Op::Mul),
    ("ne", Op::Ne),
    ("neg", Op::Neg),
    ("not", Op::Not),
    ("or", Op::Or),
    ("pop", Op::Pop),
    ("roll", Op::Roll),
    ("round", Op::Round),
    ("sin", Op::Sin),
    ("sqrt", Op::Sqrt),
    ("sub", Op::Sub),
    ("truncate", Op::Truncate),
    ("xor", Op::Xor),
];

fn pairs(v: &[f64]) -> Vec<[f64; 2]> {
    v.as_chunks::<2>().0.iter().map(|c| [c[0], c[1]]).collect()
}

/// `v` moved from `from` onto `to`.
fn moved(v: f64, from: [f64; 2], to: [f64; 2]) -> f64 {
    if from[0] == from[1] {
        to[0]
    } else {
        to[0] + (v - from[0]) * (to[1] - to[0]) / (from[1] - from[0])
    }
}

fn held(v: f64, to: [f64; 2]) -> f64 {
    v.max(to[0].min(to[1])).min(to[0].max(to[1]))
}

/// The steps of the block that starts after its `{` at `words`.
fn program(words: &mut std::slice::Iter<&str>, depth: usize) -> Result<Vec<Step>, String> {
    if depth > MAX_DEPTH {
        return Err("a calculator nested deeper than 8".into());
    }
    let mut out = Vec::new();
    let mut blocks: Vec<Vec<Step>> = Vec::new();
    loop {
        let word = *words.next().ok_or("a calculator with no end")?;
        match word {
            "{" => blocks.push(program(words, depth + 1)?),
            "}" if blocks.is_empty() => return Ok(out),
            "if" | "ifelse" => {
                let other = if word == "if" {
                    Some(Vec::new())
                } else {
                    blocks.pop()
                };
                match (blocks.pop(), other) {
                    (Some(then), Some(other)) if blocks.is_empty() => {
                        out.push(Step::If(then, other));
                    }
                    _ => return Err("a calculator's if without its blocks".into()),
                }
            }
            "true" => out.push(Step::Push(1.0)),
            "false" => out.push(Step::Push(0.0)),
            _ => out.push(match OPS.iter().find(|(n, _)| *n == word) {
                Some((_, op)) => Step::Op(*op),
                None => Step::Push(
                    word.parse()
                        .ok()
                        .filter(|v: &f64| v.is_finite())
                        .ok_or_else(|| format!("a calculator with `{word}`"))?,
                ),
            }),
        }
    }
}

fn calculator(data: &[u8]) -> Result<Vec<Step>, String> {
    let text = String::from_utf8_lossy(data)
        .lines()
        .map(|l| l.split('%').next().unwrap_or(""))
        .collect::<Vec<_>>()
        .join(" ")
        .replace('{', " { ")
        .replace('}', " } ");
    let words: Vec<&str> = text.split_whitespace().take(MAX_PROGRAM).collect();
    match words.split_first() {
        Some((&"{", rest)) => program(&mut rest.iter(), 0),
        _ => Err("a calculator with no program".into()),
    }
}

/// `a op b`, `None` where it has no value or `op` takes another number.
fn of_two(op: Op, a: f64, b: f64) -> Option<f64> {
    let (whole, int) = (a as i64, b as i64);
    let truth = |v: bool| f64::from(u8::from(v));
    Some(match op {
        Op::Add => a + b,
        Op::Sub => a - b,
        Op::Mul => a * b,
        Op::Div => a / b,
        Op::Idiv => whole.checked_div(int)? as f64,
        Op::Mod => whole.checked_rem(int)? as f64,
        Op::Exp => a.powf(b),
        Op::Atan => a.atan2(b).to_degrees().rem_euclid(360.0),
        Op::And => (whole & int) as f64,
        Op::Or => (whole | int) as f64,
        Op::Xor => (whole ^ int) as f64,
        Op::Bitshift => {
            let by = int.unsigned_abs().min(32) as u32;
            let v = whole as i32;
            let v = if int >= 0 {
                v.checked_shl(by)
            } else {
                v.checked_shr(by)
            };
            f64::from(v.unwrap_or(0))
        }
        Op::Eq => truth(a == b),
        Op::Ne => truth(a != b),
        Op::Ge => truth(a >= b),
        Op::Gt => truth(a > b),
        Op::Le => truth(a <= b),
        Op::Lt => truth(a < b),
        Op::Abs
        | Op::Ceiling
        | Op::Copy
        | Op::Cos
        | Op::Cvi
        | Op::Cvr
        | Op::Dup
        | Op::Exch
        | Op::Floor
        | Op::Index
        | Op::Ln
        | Op::Log
        | Op::Neg
        | Op::Not
        | Op::Pop
        | Op::Roll
        | Op::Round
        | Op::Sin
        | Op::Sqrt
        | Op::Truncate => return None,
    })
}

/// Run `steps` over `stack`; `None` when it takes what is not there.
fn run(steps: &[Step], stack: &mut Vec<f64>) -> Option<()> {
    for step in steps {
        match step {
            Step::Push(v) => stack.push(*v),
            Step::If(then, other) => {
                let on = stack.pop()? != 0.0;
                run(if on { then } else { other }, stack)?;
            }
            Step::Op(op) => {
                use Op::*;
                let b = stack.pop()?;
                let int = b as i64;
                match op {
                    Abs => stack.push(b.abs()),
                    Ceiling => stack.push(b.ceil()),
                    Cos => stack.push(b.to_radians().cos()),
                    Cvi | Truncate => stack.push(b.trunc()),
                    Cvr => stack.push(b),
                    Dup => stack.extend([b, b]),
                    Floor => stack.push(b.floor()),
                    Ln => stack.push(b.ln()),
                    Log => stack.push(b.log10()),
                    Neg => stack.push(-b),
                    // Truth values are 0 and 1 here, and so is their opposite.
                    Not => stack.push(if b == 0.0 || b == 1.0 {
                        1.0 - b
                    } else {
                        !int as f64
                    }),
                    Pop => {}
                    Round => stack.push((b + 0.5).floor()),
                    Sin => stack.push(b.to_radians().sin()),
                    Sqrt => stack.push(b.sqrt()),
                    Copy => {
                        let from = stack.len().checked_sub(usize::try_from(int).ok()?)?;
                        stack.extend_from_within(from..);
                    }
                    Index => {
                        let at = stack.len().checked_sub(usize::try_from(int).ok()? + 1)?;
                        stack.push(stack[at]);
                    }
                    Roll => {
                        let n = usize::try_from(stack.pop()? as i64).ok()?;
                        let from = stack.len().checked_sub(n)?;
                        if n > 0 {
                            stack[from..].rotate_right(int.rem_euclid(n as i64) as usize);
                        }
                    }
                    Exch => {
                        let a = stack.pop()?;
                        stack.extend([b, a]);
                    }
                    Add | And | Atan | Bitshift | Div | Eq | Exp | Ge | Gt | Idiv | Le | Lt
                    | Mod | Mul | Ne | Or | Sub | Xor => {
                        let a = stack.pop()?;
                        stack.push(of_two(*op, a, b)?);
                    }
                }
            }
        }
        if stack.len() > MAX_STACK {
            return None;
        }
    }
    Some(())
}

/// What one parse has spent, over every part of a function (or the functions
/// of one shading).
#[derive(Debug, Default)]
pub struct Budget {
    nodes: usize,
    values: usize,
    /// The bytes its streams decoded to.
    bytes: usize,
    /// The functions being read, outermost first, by object number where they
    /// have one.
    open: Vec<Option<u32>>,
}

impl Budget {
    fn values(&mut self, n: usize) -> bool {
        self.values = self.values.saturating_add(n);
        self.values <= MAX_SAMPLES
    }

    fn bytes(&mut self, n: usize) -> bool {
        self.bytes = self.bytes.saturating_add(n);
        self.bytes <= MAX_DECODED
    }
}

const TOO_LARGE: &str = "a function larger than this reader takes";

fn refused(why: &str) -> Function {
    Function {
        domain: vec![[0.0, 1.0]],
        range: Vec::new(),
        kind: Kind::Unsupported(why.into()),
    }
}

impl Function {
    /// Read the function `o` (a dictionary or stream).
    pub fn parse(
        file: &mut PdfFile,
        o: &Object,
        budget: &mut Budget,
    ) -> Result<Function, PixlError> {
        let num = match o {
            Object::Ref(r) => Some(r.num),
            _ => None,
        };
        if num.is_some() && budget.open.contains(&num) {
            return Ok(refused("a function made of itself"));
        }
        if budget.open.len() > MAX_DEPTH {
            return Ok(refused("stitching functions nested deeper than 8"));
        }
        budget.nodes += 1;
        if budget.nodes > MAX_NODES {
            return Ok(refused(TOO_LARGE));
        }
        budget.open.push(num);
        let out = Function::read(file, o, budget);
        budget.open.pop();
        out
    }

    fn read(file: &mut PdfFile, o: &Object, budget: &mut Budget) -> Result<Function, PixlError> {
        let o = file.resolve(o)?;
        let Some(d) = o.dict().cloned() else {
            return Ok(refused("a function that is not a dictionary or stream"));
        };
        let nums = |f: &mut PdfFile, d: &Dict, k: &str| -> Result<Vec<f64>, PixlError> {
            match d.get(k) {
                Some(v) => f.numbers(v),
                None => Ok(Vec::new()),
            }
        };
        let domain = pairs(&nums(file, &d, "Domain")?);
        let range = pairs(&nums(file, &d, "Range")?);
        if domain.is_empty() {
            return Ok(refused("a function with no /Domain"));
        }
        if !budget.values(domain.len() + range.len()) {
            return Ok(refused(TOO_LARGE));
        }
        let kind = file.get_key(&d, "FunctionType")?.and_then(|o| o.int());
        let one = domain.len() == 1;
        let kind = match kind {
            Some(2) if one => {
                let c0 = nums(file, &d, "C0")?;
                let c1 = nums(file, &d, "C1")?;
                let (c0, c1) = (
                    if c0.is_empty() { vec![0.0] } else { c0 },
                    if c1.is_empty() { vec![1.0] } else { c1 },
                );
                let n = file.get_key(&d, "N")?.and_then(|o| o.num()).unwrap_or(1.0);
                if c0.len() != c1.len() || !n.is_finite() {
                    return Ok(refused("an exponential function with mismatched C0/C1"));
                }
                if !budget.values(c0.len() + c1.len()) {
                    return Ok(refused(TOO_LARGE));
                }
                Kind::Exponential { c0, c1, n }
            }
            Some(3) if one => {
                let Some(Object::Array(fs)) = file.get_key(&d, "Functions")? else {
                    return Ok(refused("a stitching function with no /Functions"));
                };
                let bounds = nums(file, &d, "Bounds")?;
                let encode = pairs(&nums(file, &d, "Encode")?);
                if !(1..=MAX_STITCHED).contains(&fs.len())
                    || bounds.len() + 1 != fs.len()
                    || encode.len() < fs.len()
                {
                    return Ok(refused("a stitching function with inconsistent arrays"));
                }
                if !budget.values(bounds.len() + encode.len()) {
                    return Ok(refused(TOO_LARGE));
                }
                let mut functions = Vec::new();
                for f in &fs {
                    let part = Function::parse(file, f, budget)?;
                    if let Some(why) = part.unsupported() {
                        return Ok(refused(why));
                    }
                    functions.push(part);
                }
                Kind::Stitching {
                    functions,
                    bounds,
                    encode,
                }
            }
            Some(0) => {
                let Object::Stream(s) = &o else {
                    return Ok(refused("a sampled function that is not a stream"));
                };
                let size: Vec<usize> = nums(file, &d, "Size")?
                    .iter()
                    .map(|n| n.max(0.0) as usize)
                    .collect();
                let bits = file
                    .get_key(&d, "BitsPerSample")?
                    .and_then(|o| o.int())
                    .unwrap_or(0);
                if size.len() != domain.len()
                    || size.contains(&0)
                    || range.is_empty()
                    || !(1..=32).contains(&bits)
                {
                    return Ok(refused(
                        "a sampled function with unusable Size, Range or BitsPerSample",
                    ));
                }
                let count = size
                    .iter()
                    .try_fold(range.len(), |n, s| n.checked_mul(*s))
                    .filter(|n| *n <= MAX_SAMPLES);
                let Some(count) = count.filter(|_| size.len() <= MAX_INPUTS) else {
                    return Ok(refused(
                        "a sampled function of more than 8 inputs or 4M samples",
                    ));
                };
                if !budget.values(count) {
                    return Ok(refused(TOO_LARGE));
                }
                let data = file.stream_bytes(s)?;
                if !budget.bytes(data.len()) {
                    return Ok(refused(TOO_LARGE));
                }
                let max = ((1u64 << bits) - 1) as f64;
                let mut bit = 0usize;
                let samples = (0..count)
                    .map(|_| {
                        let mut v = 0u64;
                        for _ in 0..bits {
                            let byte = data.get(bit / 8).copied().unwrap_or(0);
                            v = v << 1 | u64::from(byte >> (7 - bit % 8) & 1);
                            bit += 1;
                        }
                        v as f64 / max
                    })
                    .collect();
                let encode = pairs(&nums(file, &d, "Encode")?);
                let decode = pairs(&nums(file, &d, "Decode")?);
                Kind::Sampled {
                    samples,
                    encode: if encode.len() == size.len() {
                        encode
                    } else {
                        size.iter().map(|s| [0.0, (s - 1) as f64]).collect()
                    },
                    decode: if decode.len() == range.len() {
                        decode
                    } else {
                        range.clone()
                    },
                    size,
                }
            }
            Some(4) => {
                let Object::Stream(s) = &o else {
                    return Ok(refused("a calculator that is not a stream"));
                };
                if range.is_empty() {
                    return Ok(refused("a calculator with no /Range"));
                }
                let data = file.stream_bytes(s)?;
                if !budget.bytes(data.len()) || !budget.values(data.len().min(MAX_PROGRAM)) {
                    return Ok(refused(TOO_LARGE));
                }
                match calculator(&data) {
                    Ok(steps) => Kind::Calculator(steps),
                    Err(why) => Kind::Unsupported(why),
                }
            }
            other => Kind::Unsupported(format!(
                "function type {other:?} of {} inputs",
                domain.len()
            )),
        };
        Ok(Function {
            domain,
            range,
            kind,
        })
    }

    /// The reason this function cannot be evaluated, if it cannot.
    pub fn unsupported(&self) -> Option<&str> {
        match &self.kind {
            Kind::Unsupported(r) => Some(r),
            Kind::Stitching { functions, .. } => functions.iter().find_map(Function::unsupported),
            Kind::Sampled { .. } | Kind::Exponential { .. } | Kind::Calculator(_) => None,
        }
    }

    /// How many inputs it takes.
    pub fn inputs(&self) -> usize {
        self.domain.len()
    }

    /// The outputs at `x`, each input held to its domain; empty for a function
    /// that cannot be evaluated, or not at `x`.
    pub fn eval(&self, x: &[f64]) -> Vec<f64> {
        if x.len() != self.domain.len() {
            return Vec::new();
        }
        let x: Vec<f64> = x
            .iter()
            .zip(&self.domain)
            .map(|(v, d)| held(*v, *d))
            .collect();
        let mut out = match &self.kind {
            Kind::Exponential { c0, c1, n } => {
                let t = if *n == 1.0 {
                    x[0]
                } else {
                    x[0].max(0.0).powf(*n)
                };
                c0.iter().zip(c1).map(|(a, b)| a + t * (b - a)).collect()
            }
            Kind::Stitching {
                functions,
                bounds,
                encode,
            } => {
                let k = bounds
                    .iter()
                    .position(|b| x[0] < *b)
                    .unwrap_or(functions.len() - 1);
                let [d0, d1] = self.domain[0];
                let lo = if k == 0 { d0 } else { bounds[k - 1] };
                let hi = bounds.get(k).copied().unwrap_or(d1);
                functions[k].eval(&[moved(x[0], [lo, hi], encode[k])])
            }
            Kind::Sampled {
                size,
                samples,
                encode,
                decode,
            } => {
                let n = self.range.len();
                // Along each input, the sample before and how far past it.
                let at: Vec<(usize, f64)> = (0..size.len())
                    .map(|k| {
                        let e = moved(x[k], self.domain[k], encode[k]);
                        let e = e.clamp(0.0, (size[k] - 1) as f64);
                        let i = (e as usize).min(size[k].saturating_sub(2));
                        (i, e - i as f64)
                    })
                    .collect();
                let mut out = vec![0.0; n];
                for corner in 0..1usize << size.len() {
                    let (mut weight, mut index, mut stride) = (1.0, 0, 1);
                    for (k, (i, f)) in at.iter().enumerate() {
                        let up = corner >> k & 1;
                        weight *= if up == 1 { *f } else { 1.0 - f };
                        index += (i + up).min(size[k] - 1) * stride;
                        stride *= size[k];
                    }
                    if weight != 0.0 {
                        for (j, o) in out.iter_mut().enumerate() {
                            *o += weight * samples[index * n + j];
                        }
                    }
                }
                out.iter()
                    .zip(decode)
                    .map(|(s, d)| moved(*s, [0.0, 1.0], *d))
                    .collect()
            }
            Kind::Calculator(steps) => {
                let mut stack = x;
                match run(steps, &mut stack) {
                    Some(()) if stack.len() >= self.range.len() => {
                        stack.split_off(stack.len() - self.range.len())
                    }
                    _ => Vec::new(),
                }
            }
            Kind::Unsupported(_) => Vec::new(),
        };
        for (v, r) in out.iter_mut().zip(&self.range) {
            *v = held(if v.is_nan() { 0.0 } else { *v }, *r);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pdf::file::tests::built;

    #[test]
    fn a_calculator_keeps_its_stack() {
        // The larger of two numbers, by both kinds of block and a roll.
        let steps = calculator(b"{ 2 copy lt { exch } if pop % the rest\n 3 1 roll pop }").unwrap();
        let mut stack = vec![9.0, 7.0, 2.0, 5.0];
        run(&steps, &mut stack).unwrap();
        assert_eq!(stack, [5.0, 9.0]);
    }

    /// Objects 2 on are `bodies`; object 2 read as a function.
    fn read(bodies: &[&[u8]]) -> Result<Function, PixlError> {
        let mut file = PdfFile::open(&built(bodies))?;
        let two = Object::Ref(crate::pdf::object::ObjId { num: 2, r#gen: 0 });
        Function::parse(&mut file, &two, &mut Budget::default())
    }

    /// Every type at places whose values the standard's formulas give (§7.10).
    #[test]
    fn each_type_of_function_at_known_places() -> Result<(), PixlError> {
        let square: &[u8] = b"<</FunctionType 2/Domain[0 1]/C0[1]/C1[3]/N 2>>";
        let stitched: &[u8] =
            b"<</FunctionType 3/Domain[0 1]/Functions[3 0 R 4 0 R]/Bounds[0.25]/Encode[0 1 0 1]>>";
        let up: &[u8] = b"<</FunctionType 2/Domain[0 1]/N 1>>";
        let down: &[u8] = b"<</FunctionType 2/Domain[0 1]/C0[1]/C1[0]/N 1>>";
        // 0, 255 along the first input, then 51, 102.
        let sampled: &[u8] = b"<</FunctionType 0/Domain[0 1 0 1]/Range[0 1]/Size[2 2]/BitsPerSample 8/Length 4>>stream\n\x00\xff\x33\x66\nendstream";
        let program: &[u8] =
            b"<</FunctionType 4/Domain[0 1]/Range[0 1]/Length 9>>stream\n{dup mul}\nendstream";
        type Row<'a> = (&'a [&'a [u8]], &'a [f64], f64);
        let rows: [Row; 9] = [
            (&[square], &[0.5], 1.5),
            (&[square], &[2.0], 3.0),
            (&[stitched, up, down], &[0.125], 0.5),
            (&[stitched, up, down], &[0.25], 1.0),
            (&[stitched, up, down], &[0.625], 0.5),
            (&[sampled], &[1.0, 0.0], 1.0),
            (&[sampled], &[0.0, 1.0], 0.2),
            (&[sampled], &[0.5, 0.5], 0.4),
            (&[program], &[0.5], 0.25),
        ];
        for (bodies, at, want) in rows {
            let got = read(bodies)?.eval(at);
            assert!(
                matches!(got.as_slice(), [v] if (v - want).abs() < 1e-12),
                "{at:?}: {got:?}, not {want}"
            );
        }
        Ok(())
    }

    /// A stitching function of the object `of`, 256 times.
    fn fan(of: usize) -> Vec<u8> {
        format!(
            "<</FunctionType 3/Domain[0 1]/Functions[{}]/Bounds[{}]/Encode[{}]>>",
            format!("{of} 0 R ").repeat(256),
            "0.5 ".repeat(255),
            "0 1 ".repeat(256),
        )
        .into_bytes()
    }

    /// Either of these would be some 256^4 parts or more read one by one.
    #[test]
    fn a_function_of_itself_or_of_too_many_parts_is_refused() -> Result<(), PixlError> {
        let itself = read(&[&fan(2)])?;
        assert_eq!(itself.unsupported(), Some("a function made of itself"));
        let leaf = b"<</FunctionType 2/Domain[0 1]/N 1>>";
        let many = read(&[&fan(3), &fan(4), &fan(5), &fan(6), leaf])?;
        assert_eq!(many.unsupported(), Some(TOO_LARGE));
        Ok(())
    }
}
