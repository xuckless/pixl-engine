//! A pure scalar expression evaluator: one expression, one [`f64`] out.
//!
//! The shape is After Effects' expression language as effectcraft implements
//! it (`storytold/effectcraft`, `crates/expr`: a JavaScript surface with
//! `wiggle`, `loopIn`/`loopOut`, `random` and AE-style value noise in
//! `crates/expr/src/noise.rs`), cut down to what PIXL can state honestly:
//! **pure expressions only** — no statements, no assignments, no arrays, no
//! property/comp/layer reads, no file, network or clock access. Everything
//! the expression may read is in [`ExprCtx`], passed by the caller, so the
//! same `(expr, ctx)` always gives the same number, at any evaluation order.
//!
//! ## Grammar (precedence climbing, low to high)
//!
//! ```text
//! ternary   := or_expr ('?' ternary ':' ternary)?        // right-assoc, lazy
//! or        := and ('||' and)*
//! and       := comparison ('&&' comparison)*
//! comparison:= additive (('=='|'!='|'<'|'<='|'>'|'>=') additive)*
//! additive  := multiplicative (('+'|'-') multiplicative)*
//! multiplicative := unary (('*'|'/'|'%') unary)*
//! unary     := ('-'|'!') unary | power
//! power     := atom ('^' unary)?                          // see below
//! atom      := number | ident | ident '(' args ')' | '(' ternary ')'
//! ```
//!
//! Power binds tighter than a unary minus on its left, and is right
//! associative: `-2^2 = -(2^2) = -4`, `2^3^2 = 2^(3^2) = 512`, and an exponent
//! may itself be unary: `2^-2 = 0.25`. There are no postfix operators and
//! **no array literals in v1** (`[1, 2]` is a parse error naming arrays as
//! unsupported): values are scalars. Booleans are `f64` `1`/`0`; truthiness
//! is `!= 0`; `&&`/`||` short-circuit and `?:` evaluates only the taken
//! branch, so `0 && 1/0` is `0`, not an error.
//!
//! Limits, stated: the text is at most 10,000 characters, and parser nesting
//! (parentheses, calls, unary/power/ternary chains) is at most 64 deep. Both
//! refuse by field `expr` with the byte position. Flat operator chains do not
//! count against the nesting cap: checking and evaluating them walk the left
//! spine iteratively. Dropping a parsed tree still recurses down it, at most
//! about 5,000 levels within the character limit.
//!
//! ## Names
//!
//! - Variables come from [`ExprCtx::vars`]; a missing name is an error naming
//!   it. A variable the caller did not supply in `vars` is never guessed.
//! - Builtins unless shadowed by `vars` (**vars win**): `pi`, `e`, and `time`
//!   (the AE name for [`ExprCtx::time_secs`]).
//! - String literals (`"..."`/`'...'`) exist only as the mode argument of
//!   `loopIn`/`loopOut`; anywhere else evaluating one is an error.
//!
//! ## Functions (each stated)
//!
//! | function | meaning |
//! |---|--- |
//! | `wiggle(freq, amp)` | deterministic offset in `[-amp, amp]` at `time_secs`: value noise over cells at `t·freq` (hash of cell+[`ExprCtx::seed`], interpolated by the quintic fade `6t⁵ − 15t⁴ + 10t³`), `(n − 0.5)·2·amp`. Pure offset — the caller adds its base value, where AE's property `wiggle` adds internally. |
//! | `noise1(x)` | the same 1-D value noise in `[-1, 1]`, seeded by `seed`. |
//! | `random()` / `random(a, b)` | `u` in `[0, 1)` / `a + (b − a)·u`, where `u` is a hash of (`seed`, `time_secs` quantised to milliseconds, this call site's byte position in the text). Deterministic for a fixed `(expr, ctx)`; changes when the millisecond changes. 1 argument is an error. |
//! | `clamp(x, lo, hi)` | `x` clamped to `[lo, hi]`; `lo > hi` is an error naming `clamp`. |
//! | `lerp(a, b, u)` / `mix(a, b, u)` | `a + (b − a)·u` (u unclamped). |
//! | `smoothstep(a, b, x)` | smoothstep of `x` between edges `a`,`b`; `a == b` is an error. |
//! | `sin cos tan asin acos atan`, `atan2(y, x)` | the `f64` libm functions; a non-finite result (e.g. `asin(2)`) is an error. |
//! | `exp`, `log`/`ln`, `sqrt` | natural log: `x <= 0` is an error naming `log`; `sqrt` of a negative is an error naming `sqrt`. |
//! | `abs floor ceil round trunc` | the `f64` functions (`round` is half away from zero). |
//! | `min` / `max` | variadic, at least 1 argument. |
//! | `sign` | `-1` / `0` / `1`. |
//! | `pow(x, y)` | alias of `^`. |
//! | `loopIn(mode)` / `loopOut(mode)` | value of the driven cycle at `time_secs` from [`ExprCtx::cycle`] `= (duration, start_value, end_value)`. `loopIn` and `loopOut` compute the same thing in v1 (one cycle context; there is no driven segment to sample before/after). `"cycle"`: phase `(t mod dur)/dur`. `"pingpong"`: triangle phase over `2·dur`. `"offset"`/`"continue"` are honest v1 errors naming the function (they need the non-loop value at `t`, which this pure context does not carry). No argument means `"cycle"`. The mode is a string literal or a bare identifier that is not a var. `cycle: None`, a non-positive or non-finite duration, or a non-finite endpoint is an error. |
//!
//! Division or modulo by zero is an error (never an infinity), and every
//! intermediate result is checked finite: a NaN or infinite value anywhere
//! is an error by field `expr` with its byte position, per the house rule
//! that every number PIXL hands on is a number.
//!
//! [`validate`] parses and also checks function names and arities (a name
//! that can never evaluate fails there), but not variables, `ctx` values or
//! arithmetic — those need a context.

use std::collections::HashMap;
use std::sync::Arc;

use crate::error::PixlError;

/// Everything an expression may read: the caller states it, PIXL guesses
/// nothing. `cycle` is `(duration_secs, start_value, end_value)` for
/// `loopIn`/`loopOut`; `seed` keys every hash (`wiggle`, `noise1`,
/// `random`), so identical contexts render identically anywhere.
#[derive(Debug, Clone, PartialEq)]
pub struct ExprCtx {
    /// The `time` the expression reads, in seconds.
    pub time_secs: f64,
    /// The variables it may name, each with its value.
    pub vars: HashMap<String, f64>,
    /// Keys every random function; the same seed gives the same values.
    pub seed: u32,
    /// `(duration in seconds, start value, end value)` for `loopIn` and
    /// `loopOut`; `None` makes them an error.
    pub cycle: Option<(f64, f64, f64)>,
}

impl ExprCtx {
    /// A context at `time_secs` with no variables, no cycle, and `seed`.
    pub fn new(time_secs: f64, seed: u32) -> ExprCtx {
        ExprCtx {
            time_secs,
            vars: HashMap::new(),
            seed,
            cycle: None,
        }
    }
}

/// The longest expression text accepted, in characters.
pub const MAX_EXPR_CHARS: usize = 10_000;
/// The deepest parser nesting accepted (parentheses, calls, unary chains).
pub const MAX_EXPR_DEPTH: usize = 64;

fn fail(pos: usize, detail: impl std::fmt::Display) -> PixlError {
    PixlError::invalid("expr", format!("{detail} at byte {pos}"))
}

fn finite(v: f64, pos: usize, what: &str) -> Result<f64, PixlError> {
    if v.is_finite() {
        Ok(v)
    } else {
        Err(fail(pos, format!("{what} is not finite")))
    }
}

// ── Hashing / noise (splitmix64, as effectcraft's crates/expr/src/noise.rs) ─

pub(crate) fn hash64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn mix(parts: &[u64]) -> u64 {
    parts
        .iter()
        .fold(0x2545_f491_4f6c_dd1d, |h, p| hash64(h ^ hash64(*p)))
}

pub(crate) fn unit(seed: u64) -> f64 {
    (hash64(seed) >> 11) as f64 / (1u64 << 53) as f64
}

/// Quintic fade, as effectcraft's `noise.rs`.
fn fade(t: f64) -> f64 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 1-D value noise in `[0, 1)` at `x` for `seed`; the cell index saturates
/// instead of overflowing, so huge finite inputs still answer finitely.
pub(crate) fn value_noise01(seed: u64, x: f64) -> f64 {
    if !x.is_finite() {
        return 0.5;
    }
    let clamped = x.clamp(-9.0e18, 9.0e18);
    let cell = clamped.floor();
    let u = fade(clamped - cell);
    let i = cell as i64;
    let a = unit(mix(&[seed, i as u64]));
    let b = unit(mix(&[seed, i.wrapping_add(1) as u64]));
    a + (b - a) * u
}

// ── Lexer ───────────────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Str(String),
    Sym(&'static str),
    Eof,
}

#[derive(Debug, Clone)]
struct Token {
    tok: Tok,
    pos: usize,
}

fn lex(src: &str) -> Result<Vec<Token>, PixlError> {
    let bytes = src.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        let b = bytes[i];
        let c = b as char;
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let pos = i;
        // Number: digits with optional fraction/exponent, or `.5` form.
        if b.is_ascii_digit() || (b == b'.' && bytes.get(i + 1).is_some_and(|n| n.is_ascii_digit()))
        {
            let start = i;
            while i < bytes.len() && bytes[i].is_ascii_digit() {
                i += 1;
            }
            if i < bytes.len() && bytes[i] == b'.' {
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
            }
            if i < bytes.len() && (bytes[i] == b'e' || bytes[i] == b'E') {
                let mut j = i + 1;
                if j < bytes.len() && (bytes[j] == b'+' || bytes[j] == b'-') {
                    j += 1;
                }
                if j < bytes.len() && bytes[j].is_ascii_digit() {
                    i = j;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
            }
            let text = &src[start..i];
            let v: f64 = text
                .parse()
                .map_err(|_| fail(pos, format!("number `{text}` does not parse")))?;
            finite(v, pos, &format!("number `{text}`"))?;
            out.push(Token {
                tok: Tok::Num(v),
                pos,
            });
            continue;
        }
        if c.is_ascii_alphabetic() || c == '_' {
            let start = i;
            // Identifiers may carry `.` between name characters (there is no
            // member access in this grammar for it to mean anything else),
            // and `layer:` is a prefix of one, so a comp can name
            // variables `layer:<name>.opacity`. Any other `:` is a ternary's.
            while i < bytes.len()
                && (bytes[i].is_ascii_alphanumeric()
                    || bytes[i] == b'_'
                    || ((bytes[i] == b'.'
                        || (i == start + 5 && src[start..].starts_with("layer:")))
                        && bytes
                            .get(i + 1)
                            .is_some_and(|n| n.is_ascii_alphanumeric() || *n == b'_')))
            {
                i += 1;
            }
            out.push(Token {
                tok: Tok::Ident(src[start..i].to_string()),
                pos,
            });
            continue;
        }
        if c == '"' || c == '\'' {
            let quote = b;
            i += 1;
            let mut s = String::new();
            let mut closed = false;
            while i < bytes.len() {
                if bytes[i] == quote {
                    closed = true;
                    i += 1;
                    break;
                }
                // A backslash takes the next character as it is.
                if bytes[i] == b'\\' && i + 1 < bytes.len() {
                    i += 1;
                }
                // Copy one UTF-8 char, not one byte.
                let ch_len = src[i..].chars().next().map_or(1, |ch| ch.len_utf8());
                s.push_str(&src[i..i + ch_len]);
                i += ch_len;
            }
            if !closed {
                return Err(fail(pos, "unterminated string literal"));
            }
            out.push(Token {
                tok: Tok::Str(s),
                pos,
            });
            continue;
        }
        if b == b'[' {
            return Err(fail(
                pos,
                "array literals are not supported in v1 — expressions are scalar only",
            ));
        }
        let two = src.get(i..i + 2).unwrap_or("");
        let sym: Option<&'static str> = match two {
            "||" => Some("||"),
            "&&" => Some("&&"),
            "==" => Some("=="),
            "!=" => Some("!="),
            "<=" => Some("<="),
            ">=" => Some(">="),
            _ => None,
        };
        if let Some(sym) = sym {
            out.push(Token {
                tok: Tok::Sym(sym),
                pos,
            });
            i += 2;
            continue;
        }
        let sym: Option<&'static str> = match c {
            '+' => Some("+"),
            '-' => Some("-"),
            '*' => Some("*"),
            '/' => Some("/"),
            '%' => Some("%"),
            '^' => Some("^"),
            '!' => Some("!"),
            '?' => Some("?"),
            ':' => Some(":"),
            '(' => Some("("),
            ')' => Some(")"),
            ',' => Some(","),
            '<' => Some("<"),
            '>' => Some(">"),
            _ => None,
        };
        match sym {
            Some(sym) => {
                out.push(Token {
                    tok: Tok::Sym(sym),
                    pos,
                });
                i += 1;
            }
            None => {
                return Err(fail(
                    pos,
                    format!(
                        "unexpected character `{c}` (use `&&`/`||`/`==` for logic and equality)"
                    ),
                ));
            }
        }
    }
    out.push(Token {
        tok: Tok::Eof,
        pos: bytes.len(),
    });
    Ok(out)
}

// ── AST (private) ───────────────────────────────────────────────────────────

#[derive(Debug, Clone, PartialEq)]
enum Op {
    Or,
    And,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    Pow,
}

#[derive(Debug, Clone, PartialEq)]
enum Node {
    Num(f64),
    Str(String),
    Var(String, usize),
    UnaryMinus(Box<Node>, usize),
    UnaryNot(Box<Node>, usize),
    Binary(Op, Box<Node>, Box<Node>, usize),
    Ternary(Box<Node>, Box<Node>, Box<Node>, usize),
    Call(String, Vec<Node>, usize),
}

// ── Parser ──────────────────────────────────────────────────────────────────

struct Parser {
    toks: Vec<Token>,
    i: usize,
}

impl Parser {
    fn peek(&self) -> &Token {
        // The lexer always ends with Eof, and `i` never advances past it.
        match self.toks.get(self.i) {
            Some(t) => t,
            None => match self.toks.last() {
                Some(t) => t,
                None => &Token {
                    tok: Tok::Eof,
                    pos: 0,
                },
            },
        }
    }

    fn bump(&mut self) -> Token {
        let t = self.peek().clone();
        if !matches!(t.tok, Tok::Eof) {
            self.i += 1;
        }
        t
    }

    fn at_sym(&self, s: &str) -> bool {
        matches!(&self.peek().tok, Tok::Sym(x) if *x == s)
    }

    fn eat_sym(&mut self, s: &str) -> Option<usize> {
        if self.at_sym(s) {
            Some(self.bump().pos)
        } else {
            None
        }
    }

    fn expect_sym(&mut self, s: &str) -> Result<usize, PixlError> {
        match self.eat_sym(s) {
            Some(p) => Ok(p),
            None => Err(fail(self.peek().pos, format!("expected `{s}`"))),
        }
    }

    fn nest(depth: usize, pos: usize) -> Result<usize, PixlError> {
        let d = depth + 1;
        if d > MAX_EXPR_DEPTH {
            return Err(fail(
                pos,
                format!("expression nesting exceeds {MAX_EXPR_DEPTH} levels"),
            ));
        }
        Ok(d)
    }

    fn parse_ternary(&mut self, depth: usize) -> Result<Node, PixlError> {
        let cond = self.parse_or(depth)?;
        if let Some(pos) = self.eat_sym("?") {
            let d = Self::nest(depth, pos)?;
            let then = self.parse_ternary(d)?;
            self.expect_sym(":")?;
            let els = self.parse_ternary(d)?;
            return Ok(Node::Ternary(
                Box::new(cond),
                Box::new(then),
                Box::new(els),
                pos,
            ));
        }
        Ok(cond)
    }

    fn parse_or(&mut self, depth: usize) -> Result<Node, PixlError> {
        let mut lhs = self.parse_and(depth)?;
        while let Some(pos) = self.eat_sym("||") {
            let rhs = self.parse_and(depth)?;
            lhs = Node::Binary(Op::Or, Box::new(lhs), Box::new(rhs), pos);
        }
        Ok(lhs)
    }

    fn parse_and(&mut self, depth: usize) -> Result<Node, PixlError> {
        let mut lhs = self.parse_comparison(depth)?;
        while let Some(pos) = self.eat_sym("&&") {
            let rhs = self.parse_comparison(depth)?;
            lhs = Node::Binary(Op::And, Box::new(lhs), Box::new(rhs), pos);
        }
        Ok(lhs)
    }

    fn parse_comparison(&mut self, depth: usize) -> Result<Node, PixlError> {
        let mut lhs = self.parse_additive(depth)?;
        loop {
            let op = match self.peek().tok {
                Tok::Sym("==") => Op::Eq,
                Tok::Sym("!=") => Op::Ne,
                Tok::Sym("<") => Op::Lt,
                Tok::Sym("<=") => Op::Le,
                Tok::Sym(">") => Op::Gt,
                Tok::Sym(">=") => Op::Ge,
                _ => break,
            };
            let pos = self.bump().pos;
            let rhs = self.parse_additive(depth)?;
            lhs = Node::Binary(op, Box::new(lhs), Box::new(rhs), pos);
        }
        Ok(lhs)
    }

    fn parse_additive(&mut self, depth: usize) -> Result<Node, PixlError> {
        let mut lhs = self.parse_multiplicative(depth)?;
        loop {
            let op = match self.peek().tok {
                Tok::Sym("+") => Op::Add,
                Tok::Sym("-") => Op::Sub,
                _ => break,
            };
            let pos = self.bump().pos;
            let rhs = self.parse_multiplicative(depth)?;
            lhs = Node::Binary(op, Box::new(lhs), Box::new(rhs), pos);
        }
        Ok(lhs)
    }

    fn parse_multiplicative(&mut self, depth: usize) -> Result<Node, PixlError> {
        let mut lhs = self.parse_unary(depth)?;
        loop {
            let op = match self.peek().tok {
                Tok::Sym("*") => Op::Mul,
                Tok::Sym("/") => Op::Div,
                Tok::Sym("%") => Op::Mod,
                _ => break,
            };
            let pos = self.bump().pos;
            let rhs = self.parse_unary(depth)?;
            lhs = Node::Binary(op, Box::new(lhs), Box::new(rhs), pos);
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self, depth: usize) -> Result<Node, PixlError> {
        if let Some(pos) = self.eat_sym("-") {
            let d = Self::nest(depth, pos)?;
            let inner = self.parse_unary(d)?;
            return Ok(Node::UnaryMinus(Box::new(inner), pos));
        }
        if let Some(pos) = self.eat_sym("!") {
            let d = Self::nest(depth, pos)?;
            let inner = self.parse_unary(d)?;
            return Ok(Node::UnaryNot(Box::new(inner), pos));
        }
        self.parse_power(depth)
    }

    fn parse_power(&mut self, depth: usize) -> Result<Node, PixlError> {
        let base = self.parse_atom(depth)?;
        if let Some(pos) = self.eat_sym("^") {
            let d = Self::nest(depth, pos)?;
            // Right-assoc, and the exponent may be unary (`2^-2`).
            let exp = self.parse_unary(d)?;
            return Ok(Node::Binary(Op::Pow, Box::new(base), Box::new(exp), pos));
        }
        Ok(base)
    }

    fn parse_atom(&mut self, depth: usize) -> Result<Node, PixlError> {
        let t = self.peek().clone();
        match t.tok {
            Tok::Num(v) => {
                self.bump();
                Ok(Node::Num(v))
            }
            Tok::Str(s) => {
                self.bump();
                Ok(Node::Str(s))
            }
            Tok::Ident(name) => {
                self.bump();
                if self.at_sym("(") {
                    self.bump();
                    let d = Self::nest(depth, t.pos)?;
                    let mut args = Vec::new();
                    if !self.at_sym(")") {
                        loop {
                            args.push(self.parse_ternary(d)?);
                            if self.eat_sym(",").is_none() {
                                break;
                            }
                        }
                    }
                    self.expect_sym(")")?;
                    Ok(Node::Call(name, args, t.pos))
                } else {
                    Ok(Node::Var(name, t.pos))
                }
            }
            Tok::Sym("(") => {
                self.bump();
                let d = Self::nest(depth, t.pos)?;
                let inner = self.parse_ternary(d)?;
                self.expect_sym(")")?;
                Ok(inner)
            }
            _ => Err(fail(t.pos, "expected a number, a name, or `( expr )`")),
        }
    }
}

fn parse(src: &str) -> Result<Node, PixlError> {
    if src.chars().count() > MAX_EXPR_CHARS {
        return Err(fail(
            MAX_EXPR_CHARS,
            format!("expression exceeds {MAX_EXPR_CHARS} characters"),
        ));
    }
    if src.trim().is_empty() {
        return Err(fail(0, "empty expression"));
    }
    let toks = lex(src)?;
    let mut p = Parser { toks, i: 0 };
    let node = p.parse_ternary(0)?;
    let tail = p.peek().clone();
    if !matches!(tail.tok, Tok::Eof) {
        return Err(fail(tail.pos, "unexpected trailing input"));
    }
    Ok(node)
}

/// `(min, max)` arity for a known function, `None` for an unknown name.
fn arity(name: &str) -> Option<(usize, usize)> {
    let inf = usize::MAX;
    Some(match name {
        "wiggle" => (2, 2),
        "clamp" | "lerp" | "mix" | "smoothstep" => (3, 3),
        "sin" | "cos" | "tan" | "asin" | "acos" | "atan" | "exp" | "log" | "ln" | "sqrt"
        | "abs" | "floor" | "ceil" | "round" | "trunc" | "sign" | "noise1" => (1, 1),
        "atan2" | "pow" => (2, 2),
        "min" | "max" => (1, inf),
        "random" => (0, 2),
        "loopIn" | "loopOut" => (0, 1),
        _ => return None,
    })
}

fn check_call(name: &str, argc: usize, pos: usize) -> Result<(), PixlError> {
    let Some((lo, hi)) = arity(name) else {
        return Err(fail(pos, format!("unknown function `{name}`")));
    };
    if argc < lo || argc > hi {
        let want = if lo == hi {
            format!("{lo}")
        } else if hi == usize::MAX {
            format!("at least {lo}")
        } else {
            format!("{lo}..={hi}")
        };
        return Err(fail(
            pos,
            format!("`{name}` expects {want} argument(s), got {argc}"),
        ));
    }
    if name == "random" && argc == 1 {
        return Err(fail(
            pos,
            "`random` expects 0 arguments (`random()`) or 2 (`random(a, b)`), got 1",
        ));
    }
    Ok(())
}

fn check_functions(mut node: &Node) -> Result<(), PixlError> {
    // A flat operator chain is a left spine as long as the text: walked, not
    // recursed (as `eval_spine` does), in the order it was written.
    let mut rights = Vec::new();
    while let Node::Binary(_, l, r, _) = node {
        rights.push(r);
        node = l;
    }
    check_one(node)?;
    rights
        .into_iter()
        .rev()
        .try_for_each(|r| check_functions(r))
}

fn check_one(node: &Node) -> Result<(), PixlError> {
    match node {
        Node::Call(name, args, pos) => {
            check_call(name, args.len(), *pos)?;
            for a in args {
                check_functions(a)?;
            }
            Ok(())
        }
        Node::UnaryMinus(x, _) | Node::UnaryNot(x, _) => check_functions(x),
        Node::Binary(..) => check_functions(node),
        Node::Ternary(c, t, e, _) => {
            check_functions(c)?;
            check_functions(t)?;
            check_functions(e)
        }
        Node::Num(_) | Node::Str(_) | Node::Var(_, _) => Ok(()),
    }
}

/// Parse `expr` and check its function names and arities, without evaluating
/// it: variables, `ctx` values and arithmetic (division by zero and friends)
/// are eval-time questions, so an unknown variable name passes `validate`
/// and fails at [`eval`] naming the variable.
pub fn validate(expr: &str) -> Result<(), PixlError> {
    parsed(expr).map(drop)
}

/// An expression that passed [`validate`], kept to be evaluated without
/// being parsed again.
#[derive(Clone)]
pub(crate) struct Parsed(Arc<Node>);

/// `expr` parsed and its calls checked.
pub(crate) fn parsed(expr: &str) -> Result<Parsed, PixlError> {
    let node = parse(expr)?;
    check_functions(&node)?;
    Ok(Parsed(Arc::new(node)))
}

// ── Evaluation ──────────────────────────────────────────────────────────────

fn truthy(v: f64) -> bool {
    v != 0.0
}

fn boolf(b: bool) -> f64 {
    if b { 1.0 } else { 0.0 }
}

fn lookup(name: &str, pos: usize, ctx: &ExprCtx) -> Result<f64, PixlError> {
    if let Some(v) = ctx.vars.get(name) {
        return finite(*v, pos, &format!("variable `{name}`"));
    }
    match name {
        "pi" => Ok(std::f64::consts::PI),
        "e" => Ok(std::f64::consts::E),
        "time" => finite(ctx.time_secs, pos, "builtin `time`"),
        _ => Err(fail(pos, format!("unknown variable `{name}`"))),
    }
}

fn apply_binary(op: &Op, l: f64, r: f64, pos: usize) -> Result<f64, PixlError> {
    let v = match op {
        Op::Add => l + r,
        Op::Sub => l - r,
        Op::Mul => l * r,
        Op::Div => {
            if r == 0.0 {
                return Err(fail(pos, "division by zero"));
            }
            l / r
        }
        Op::Mod => {
            if r == 0.0 {
                return Err(fail(pos, "modulo by zero"));
            }
            l % r
        }
        Op::Pow => l.powf(r),
        Op::Eq => return Ok(boolf(l == r)),
        Op::Ne => return Ok(boolf(l != r)),
        Op::Lt => return Ok(boolf(l < r)),
        Op::Le => return Ok(boolf(l <= r)),
        Op::Gt => return Ok(boolf(l > r)),
        Op::Ge => return Ok(boolf(l >= r)),
        Op::And | Op::Or => {
            return Err(fail(
                pos,
                "internal: `&&`/`||` are folded by the spine walk",
            ));
        }
    };
    finite(v, pos, "result")
}

fn eval_node(node: &Node, ctx: &ExprCtx) -> Result<f64, PixlError> {
    match node {
        Node::Num(v) => Ok(*v),
        Node::Str(_) => Err(fail(
            0,
            "a string literal is only valid as the mode argument of `loopIn`/`loopOut`",
        )),
        Node::Var(name, pos) => lookup(name, *pos, ctx),
        Node::UnaryMinus(x, pos) => {
            let v = eval_node(x, ctx)?;
            finite(-v, *pos, "result")
        }
        Node::UnaryNot(x, _) => Ok(boolf(!truthy(eval_node(x, ctx)?))),
        Node::Ternary(c, t, e, _) => {
            if truthy(eval_node(c, ctx)?) {
                eval_node(t, ctx)
            } else {
                eval_node(e, ctx)
            }
        }
        Node::Binary(..) => eval_spine(node, ctx),
        Node::Call(name, args, pos) => eval_call(name, args, *pos, ctx),
    }
}

/// Fold a binary tree along its left spine iteratively (so a long flat chain
/// evaluates without growing the stack), honouring `&&`/`||` short-circuit:
/// a skipped right side is never evaluated, exactly as in source order.
fn eval_spine(node: &Node, ctx: &ExprCtx) -> Result<f64, PixlError> {
    // Collect (op, right, pos) from the outermost node down to the leftmost
    // leaf, then fold from the leaf outward.
    let mut spine: Vec<(&Op, &Node, usize)> = Vec::new();
    let mut cur = node;
    while let Node::Binary(op, l, r, pos) = cur {
        spine.push((op, r, *pos));
        cur = l;
    }
    let mut acc = eval_node(cur, ctx)?;
    for (op, r, pos) in spine.iter().rev() {
        match op {
            Op::And => {
                if !truthy(acc) {
                    acc = 0.0;
                } else {
                    acc = boolf(truthy(eval_node(r, ctx)?));
                }
            }
            Op::Or => {
                if truthy(acc) {
                    acc = 1.0;
                } else {
                    acc = boolf(truthy(eval_node(r, ctx)?));
                }
            }
            _ => {
                let rv = eval_node(r, ctx)?;
                acc = apply_binary(op, acc, rv, *pos)?;
            }
        }
    }
    Ok(acc)
}

fn loop_mode(name: &str, args: &[Node], pos: usize, ctx: &ExprCtx) -> Result<String, PixlError> {
    let Some(arg) = args.first() else {
        return Ok("cycle".to_string());
    };
    match arg {
        Node::Str(s) => Ok(s.clone()),
        Node::Var(v, _) if !ctx.vars.contains_key(v) => Ok(v.clone()),
        _ => Err(fail(
            pos,
            format!("`{name}` expects a string mode (`\"cycle\"` or `\"pingpong\"`)"),
        )),
    }
}

fn eval_loop(name: &str, args: &[Node], pos: usize, ctx: &ExprCtx) -> Result<f64, PixlError> {
    let mode = loop_mode(name, args, pos, ctx)?;
    if mode == "offset" || mode == "continue" {
        return Err(fail(
            pos,
            format!(
                "`{name}(\"{mode}\")` is not supported in v1 — it needs the driven property's non-loop value at this time, which this context does not carry; use \"cycle\" or \"pingpong\""
            ),
        ));
    }
    if mode != "cycle" && mode != "pingpong" {
        return Err(fail(
            pos,
            format!("`{name}` mode `{mode}` is unknown — use \"cycle\" or \"pingpong\""),
        ));
    }
    let Some((dur, start, end)) = ctx.cycle else {
        return Err(fail(
            pos,
            format!(
                "`{name}` needs ctx.cycle = (duration, start_value, end_value), but cycle is None"
            ),
        ));
    };
    if !dur.is_finite() || dur <= 0.0 {
        return Err(fail(
            pos,
            format!("`{name}` cycle duration must be positive and finite, got {dur}"),
        ));
    }
    finite(start, pos, &format!("`{name}` cycle start value"))?;
    finite(end, pos, &format!("`{name}` cycle end value"))?;
    let t = ctx.time_secs;
    let phase = if mode == "cycle" {
        t.rem_euclid(dur) / dur
    } else {
        let p = t.rem_euclid(2.0 * dur);
        if p < dur {
            p / dur
        } else {
            1.0 - (p - dur) / dur
        }
    };
    finite(
        start + (end - start) * phase,
        pos,
        &format!("`{name}` result"),
    )
}

fn eval_call(name: &str, args: &[Node], pos: usize, ctx: &ExprCtx) -> Result<f64, PixlError> {
    check_call(name, args.len(), pos)?;
    if name == "loopIn" || name == "loopOut" {
        return eval_loop(name, args, pos, ctx);
    }
    // Evaluate arguments in source order; a string literal anywhere but a
    // loop mode is an error at the call.
    let mut v: Vec<f64> = Vec::with_capacity(args.len());
    for a in args {
        if matches!(a, Node::Str(_)) {
            return Err(fail(
                pos,
                format!(
                    "`{name}` takes numeric arguments — a string literal is only the mode of `loopIn`/`loopOut`"
                ),
            ));
        }
        v.push(eval_node(a, ctx)?);
    }
    let at = |i: usize| v[i];
    let out: f64 = match name {
        "wiggle" => {
            let scaled = ctx.time_secs * at(0);
            finite(scaled, pos, "`wiggle` time×frequency")?;
            let n = value_noise01(mix(&[u64::from(ctx.seed), 0x7769_6767_6c65]), scaled);
            (n - 0.5) * 2.0 * at(1)
        }
        "noise1" => (value_noise01(u64::from(ctx.seed), at(0)) - 0.5) * 2.0,
        "random" => {
            let ms = (ctx.time_secs * 1000.0).round();
            let ms_bits = if ms.is_finite() {
                (ms as i64) as u64
            } else {
                return Err(fail(pos, "`random` time is not finite"));
            };
            let u = unit(mix(&[u64::from(ctx.seed), ms_bits, pos as u64]));
            if v.is_empty() {
                u
            } else {
                at(0) + (at(1) - at(0)) * u
            }
        }
        "clamp" => {
            if at(1) > at(2) {
                return Err(fail(
                    pos,
                    format!(
                        "`clamp` lower bound {} exceeds upper bound {}",
                        at(1),
                        at(2)
                    ),
                ));
            }
            at(0).clamp(at(1), at(2))
        }
        "lerp" | "mix" => at(0) + (at(1) - at(0)) * at(2),
        "smoothstep" => {
            if at(0) == at(1) {
                return Err(fail(
                    pos,
                    format!("`smoothstep` edges must differ, both are {}", at(0)),
                ));
            }
            let u = ((at(2) - at(0)) / (at(1) - at(0))).clamp(0.0, 1.0);
            u * u * (3.0 - 2.0 * u)
        }
        "sin" => at(0).sin(),
        "cos" => at(0).cos(),
        "tan" => at(0).tan(),
        "asin" => {
            if at(0) < -1.0 || at(0) > 1.0 {
                return Err(fail(
                    pos,
                    format!("`asin` argument {} is outside [-1, 1]", at(0)),
                ));
            }
            at(0).asin()
        }
        "acos" => {
            if at(0) < -1.0 || at(0) > 1.0 {
                return Err(fail(
                    pos,
                    format!("`acos` argument {} is outside [-1, 1]", at(0)),
                ));
            }
            at(0).acos()
        }
        "atan" => at(0).atan(),
        "atan2" => at(0).atan2(at(1)),
        "exp" => at(0).exp(),
        "log" | "ln" => {
            if at(0) <= 0.0 {
                return Err(fail(
                    pos,
                    format!("`log` argument must be > 0, got {}", at(0)),
                ));
            }
            at(0).ln()
        }
        "sqrt" => {
            if at(0) < 0.0 {
                return Err(fail(
                    pos,
                    format!("`sqrt` argument must be >= 0, got {}", at(0)),
                ));
            }
            at(0).sqrt()
        }
        "abs" => at(0).abs(),
        "floor" => at(0).floor(),
        "ceil" => at(0).ceil(),
        "round" => at(0).round(),
        "trunc" => at(0).trunc(),
        "sign" => {
            if at(0) > 0.0 {
                1.0
            } else if at(0) < 0.0 {
                -1.0
            } else {
                0.0
            }
        }
        "min" => v.iter().copied().fold(f64::INFINITY, f64::min),
        "max" => v.iter().copied().fold(f64::NEG_INFINITY, f64::max),
        "pow" => at(0).powf(at(1)),
        _ => return Err(fail(pos, format!("unknown function `{name}`"))),
    };
    finite(out, pos, &format!("`{name}` result"))
}

/// Evaluate `expr` against `ctx`: the one pure entry point. Parse errors,
/// unknown variables/functions, wrong arities, division by zero and any
/// non-finite intermediate are all `PixlError::invalid("expr", …)` carrying
/// the byte position of the offending construct.
pub fn eval(expr: &str, ctx: &ExprCtx) -> Result<f64, PixlError> {
    parsed(expr)?.eval(ctx)
}

impl Parsed {
    /// [`eval`] of the expression parsed.
    pub(crate) fn eval(&self, ctx: &ExprCtx) -> Result<f64, PixlError> {
        if !ctx.time_secs.is_finite() {
            return Err(fail(0, "ctx.time_secs is not finite"));
        }
        if let Some((dur, start, end)) = ctx.cycle {
            // Checked on use by loopIn/loopOut as well; a bad cycle is a
            // context error worth naming even before a loop call reads it.
            if !dur.is_finite() || !start.is_finite() || !end.is_finite() {
                return Err(fail(
                    0,
                    "ctx.cycle duration and endpoint values must be finite",
                ));
            }
        }
        let v = eval_node(&self.0, ctx)?;
        finite(v, 0, "result")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A saved graph renders the same across releases: the noise's values are
    /// pinned to its stated definition (splitmix64, a quintic fade), computed
    /// outside this crate.
    #[test]
    fn noise_and_random_are_pinned() {
        // splitmix64's reference stream from state 0.
        for (state, out) in [
            (0, 0xe220_a839_7b1d_cdaf),
            (0x9e37_79b9_7f4a_7c15, 0x6e78_9e6a_a1b9_65f4),
            (0x3c6e_f372_fe94_f82a, 0x06c4_5d18_8009_454f),
        ] {
            assert_eq!(hash64(state), out);
        }
        assert_eq!(fade(0.25), 0.103515625);
        let cell = |i: u64| unit(mix(&[7, i]));
        let at = |x| value_noise01(7, x);
        assert_eq!(at(3.0), cell(3));
        assert_eq!(at(3.5), cell(3) + (cell(4) - cell(3)) * 0.5);
        assert_eq!(at(3.25), cell(3) + (cell(4) - cell(3)) * 0.103515625);
        for (expr, time, want) in [
            ("random()", 1.5, 0.16769947512901606),
            ("wiggle(2, 10)", 1.25, -0.8692311475062797),
        ] {
            assert_eq!(
                eval(expr, &ExprCtx::new(time, 42)).ok(),
                Some(want),
                "{expr}"
            );
        }
    }
}
