//! The expression evaluator: precedence, functions, determinism, and every
//! refusal naming its field and byte position.

use std::collections::HashMap;

use pixl_engine::expr::{ExprCtx, eval, validate};

fn ctx() -> ExprCtx {
    ExprCtx::new(0.0, 42)
}

fn with_vars(pairs: &[(&str, f64)]) -> ExprCtx {
    let mut c = ctx();
    for (k, v) in pairs {
        c.vars.insert((*k).to_string(), *v);
    }
    c
}

fn ev(expr: &str) -> f64 {
    eval(expr, &ctx()).unwrap_or_else(|e| panic!("{expr:?} should eval: {e}"))
}

fn err(expr: &str, c: &ExprCtx) -> String {
    match eval(expr, c) {
        Ok(v) => panic!("{expr:?} should fail, got {v}"),
        Err(e) => e.to_string(),
    }
}

#[test]
fn precedence_table() {
    let cases: &[(&str, f64)] = &[
        ("1 + 2 * 3", 7.0),
        ("(1 + 2) * 3", 9.0),
        ("10 - 4 - 3", 3.0),
        ("2 * 3 ^ 2", 18.0),
        ("-2^2", -4.0),
        ("2^3^2", 512.0),
        ("2^-2", 0.25),
        ("-2^-2", -0.25),
        ("10 % 3", 1.0),
        ("10 / 4", 2.5),
        ("1 + 2 == 3", 1.0),
        ("1 < 2", 1.0),
        ("2 <= 2", 1.0),
        ("3 > 4", 0.0),
        ("3 >= 3", 1.0),
        ("1 != 1", 0.0),
        ("1 == 1 && 0", 0.0),
        ("0 || 5", 1.0),
        ("!0", 1.0),
        ("!3", 0.0),
        ("1 < 2 ? 10 : 20", 10.0),
        ("0 ? 1 : 0 ? 2 : 3", 3.0),
        ("1?pi:e", std::f64::consts::PI),
        ("0?pi:e", std::f64::consts::E),
        ("1 ? 0 ? 1 : 2 : 3", 2.0),
        ("--5", 5.0),
        ("2.5e2", 250.0),
        (".5 + .25", 0.75),
    ];
    for (expr, want) in cases {
        let got = ev(expr);
        assert!((got - want).abs() < 1e-12, "{expr}: got {got}, want {want}");
    }
}

#[test]
fn ternary_and_logic_short_circuit() {
    assert_eq!(ev("1 ? 42 : 1/0"), 42.0);
    assert_eq!(ev("0 && 1/0"), 0.0);
    assert_eq!(ev("1 || 1/0"), 1.0);
    let e = err("0 ? 42 : 1/0", &ctx());
    assert!(e.contains("division by zero"), "{e}");
}

#[test]
fn scalar_functions() {
    let near = |expr: &str, want: f64| {
        let got = ev(expr);
        assert!((got - want).abs() < 1e-12, "{expr}: got {got}, want {want}");
    };
    near("clamp(5, 0, 3)", 3.0);
    near("clamp(-1, 0, 3)", 0.0);
    near("clamp(2, 0, 3)", 2.0);
    near("lerp(10, 20, 0.25)", 12.5);
    near("mix(10, 20, 0.25)", 12.5);
    near("smoothstep(0, 10, 5)", 0.5);
    near("smoothstep(0, 10, -5)", 0.0);
    near("smoothstep(0, 10, 15)", 1.0);
    near("sin(0)", 0.0);
    near("cos(pi)", -1.0);
    near("atan2(1, 0)", std::f64::consts::FRAC_PI_2);
    near("exp(0)", 1.0);
    near("log(e)", 1.0);
    near("ln(e)", 1.0);
    near("sqrt(16)", 4.0);
    near("abs(-3)", 3.0);
    near("floor(2.7)", 2.0);
    near("ceil(2.1)", 3.0);
    near("round(2.5)", 3.0);
    near("round(-2.5)", -3.0);
    near("trunc(-2.7)", -2.0);
    near("min(3, 1, 2)", 1.0);
    near("max(3)", 3.0);
    near("sign(-8)", -1.0);
    near("sign(0)", 0.0);
    near("pow(2, 10)", 1024.0);
    near("tan(0)", 0.0);
    near("asin(0)", 0.0);
    near("acos(1)", 0.0);
    near("atan(0)", 0.0);
}

#[test]
fn variables_builtins_and_shadowing() {
    let c = with_vars(&[("audio", 0.75), ("pi", 3.0), ("time", 9.0)]);
    assert_eq!(eval("audio", &c).unwrap(), 0.75);
    assert_eq!(eval("audio * 2", &c).unwrap(), 1.5);
    // vars win over builtins
    assert_eq!(eval("pi", &c).unwrap(), 3.0);
    assert_eq!(eval("time", &c).unwrap(), 9.0);
    // unshadowed builtins
    assert!((ev("pi") - std::f64::consts::PI).abs() < 1e-15);
    assert!((ev("e") - std::f64::consts::E).abs() < 1e-15);
    let mut timed = ctx();
    timed.time_secs = 2.5;
    assert_eq!(eval("time", &timed).unwrap(), 2.5);
}

#[test]
fn missing_variable_names_it() {
    let e = err("loudness + 1", &ctx());
    assert!(e.contains("`expr`"), "{e}");
    assert!(e.contains("loudness"), "{e}");
    assert!(e.contains("byte 0"), "{e}");
}

#[test]
fn arithmetic_refusals() {
    for expr in [
        "1/0",
        "1 % 0",
        "sqrt(-1)",
        "log(0)",
        "log(-2)",
        "ln(0)",
        "0^-1",
        "exp(10000)",
        "asin(2)",
        "(-1)^0.5",
    ] {
        let e = err(expr, &ctx());
        assert!(e.contains("expr"), "{expr}: {e}");
    }
    assert!(err("1/0", &ctx()).contains("division by zero"));
    assert!(err("sqrt(-1)", &ctx()).contains("sqrt"));
    assert!(err("log(0)", &ctx()).contains("log"));
    assert!(err("exp(10000)", &ctx()).contains("not finite"));
}

#[test]
fn parse_errors_carry_positions() {
    let e = err("1 + * 2", &ctx());
    assert!(e.contains("byte 4"), "{e}");
    let e = err("1 +", &ctx());
    assert!(e.contains("byte 3"), "{e}");
    let e = err("(1 + 2", &ctx());
    assert!(e.contains("byte"), "{e}");
    let e = err("1 2", &ctx());
    assert!(e.contains("byte 2"), "{e}");
    let e = err("[1, 2]", &ctx());
    assert!(e.contains("array"), "{e}");
    assert!(e.contains("byte 0"), "{e}");
    let e = err("", &ctx());
    assert!(e.contains("empty"), "{e}");
    let e = err("foo(1)", &ctx());
    assert!(e.contains("unknown function `foo`"), "{e}");
    let e = err("sin(1, 2)", &ctx());
    assert!(e.contains("sin"), "{e}");
    let e = err("sin(\"x\")", &ctx());
    assert!(e.contains("numeric"), "{e}");
}

#[test]
fn depth_and_length_caps() {
    let deep = format!("{}1{}", "(".repeat(70), ")".repeat(70));
    let e = err(&deep, &ctx());
    assert!(e.contains("nesting exceeds 64"), "{e}");
    let long = "1+".repeat(6000) + "1";
    let e = err(&long, &ctx());
    assert!(e.contains("10000"), "{e}");
    // A long flat sum within the caps still evaluates (iterative fold).
    let flat = "1+".repeat(500) + "1";
    assert_eq!(ev(&flat), 501.0);
}

#[test]
fn wiggle_is_deterministic_bounded_and_varies() {
    let mut c = ctx();
    c.time_secs = 1.37;
    let a = eval("wiggle(2, 30)", &c).unwrap();
    let b = eval("wiggle(2, 30)", &c).unwrap();
    assert_eq!(a, b);
    let mut seen = std::collections::HashSet::new();
    for i in 0..200 {
        c.time_secs = i as f64 * 0.037;
        let v = eval("wiggle(2, 30)", &c).unwrap();
        assert!(v.abs() <= 30.0, "wiggle out of amp bounds: {v}");
        seen.insert(v.to_bits());
    }
    assert!(
        seen.len() > 100,
        "wiggle should vary with time, saw {} distinct",
        seen.len()
    );
    assert_eq!(eval("wiggle(2, 0)", &c).unwrap(), 0.0);
    // Different seeds differ somewhere.
    let mut c2 = ctx();
    c2.seed = 43;
    let differs = (0..50).any(|i| {
        c.time_secs = i as f64 * 0.11;
        c2.time_secs = c.time_secs;
        eval("wiggle(2, 30)", &c).unwrap() != eval("wiggle(2, 30)", &c2).unwrap()
    });
    assert!(differs);
}

#[test]
fn noise1_bounds_and_determinism() {
    let mut c = ctx();
    for i in 0..500 {
        let x = i as f64 * 0.013 - 3.0;
        let v = eval(&format!("noise1({x})"), &c).unwrap();
        assert!((-1.0..=1.0).contains(&v), "noise1({x}) = {v}");
        assert_eq!(v, eval(&format!("noise1({x})"), &c).unwrap());
    }
    c.seed = 7;
    let first = eval("noise1(1.25)", &c).unwrap();
    c.seed = 8;
    assert_ne!(first, eval("noise1(1.25)", &c).unwrap());
}

#[test]
fn random_is_deterministic_per_ctx_and_bounded() {
    let mut c = ctx();
    c.time_secs = 1.234;
    let a = eval("random(5, 6)", &c).unwrap();
    assert_eq!(a, eval("random(5, 6)", &c).unwrap());
    assert!((5.0..=6.0).contains(&a));
    let u = eval("random()", &c).unwrap();
    assert!((0.0..1.0).contains(&u));
    // Two call sites in one expression draw independently (position-seeded).
    let pair = eval("random(0, 1) - random(0, 1)", &c).unwrap();
    assert!(pair.abs() < 1.0);
    // Millisecond changes move the draw somewhere in a sweep.
    let mut values = std::collections::HashSet::new();
    for ms in 0..50 {
        c.time_secs = ms as f64 / 1000.0;
        values.insert(eval("random(0, 1)", &c).unwrap().to_bits());
    }
    assert!(values.len() > 40);
    let e = err("random(1)", &ctx());
    assert!(e.contains("random"), "{e}");
}

#[test]
fn loop_cycle_and_pingpong() {
    let mut c = ctx();
    c.cycle = Some((2.0, 10.0, 20.0));
    let mut at = |t: f64, expr: &str| {
        c.time_secs = t;
        eval(expr, &c).unwrap()
    };
    assert_eq!(at(0.0, "loopIn(\"cycle\")"), 10.0);
    assert_eq!(at(1.0, "loopIn(\"cycle\")"), 15.0);
    assert_eq!(at(2.0, "loopIn(\"cycle\")"), 10.0);
    assert_eq!(at(3.0, "loopOut(\"cycle\")"), 15.0);
    assert_eq!(at(1.0, "loopIn(cycle)"), 15.0); // bare identifier accepted
    assert_eq!(at(0.0, "loopIn()"), 10.0); // default cycle
    assert_eq!(at(2.0, "loopIn(\"pingpong\")"), 20.0);
    assert_eq!(at(3.0, "loopIn(\"pingpong\")"), 15.0);
    assert_eq!(at(4.0, "loopIn(\"pingpong\")"), 10.0);
    assert_eq!(at(5.0, "loopIn(\"pingpong\")"), 15.0);
    assert_eq!(at(-1.0, "loopIn(\"cycle\")"), 15.0);
}

#[test]
fn loop_refusals() {
    let mut c = ctx();
    c.cycle = Some((2.0, 10.0, 20.0));
    let e = err("loopIn(\"offset\")", &c);
    assert!(e.contains("loopIn"), "{e}");
    assert!(e.contains("offset"), "{e}");
    let e = err("loopOut(\"continue\")", &c);
    assert!(e.contains("loopOut"), "{e}");
    let e = err("loopIn(\"bounce\")", &c);
    assert!(e.contains("bounce"), "{e}");
    let none = ctx(); // cycle: None
    let e = err("loopIn(\"cycle\")", &none);
    assert!(e.contains("cycle is None"), "{e}");
    let mut bad = ctx();
    bad.cycle = Some((0.0, 0.0, 1.0));
    let e = err("loopIn(\"cycle\")", &bad);
    assert!(e.contains("duration"), "{e}");
}

#[test]
fn validate_checks_syntax_and_functions_not_variables() {
    assert!(validate("1 + audio * sin(time)").is_ok());
    assert!(validate("not_a_var").is_ok()); // variables are eval-time
    assert!(validate("loopIn(\"cycle\")").is_ok());
    let e = validate("foo(1)").unwrap_err().to_string();
    assert!(e.contains("unknown function `foo`"), "{e}");
    let e = validate("1 + * 2").unwrap_err().to_string();
    assert!(e.contains("byte 4"), "{e}");
    let e = validate("sin(1, 2)").unwrap_err().to_string();
    assert!(e.contains("sin"), "{e}");
}

#[test]
fn nonfinite_ctx_values_refused_on_read() {
    let mut c = with_vars(&[("x", f64::INFINITY)]);
    let e = err("x", &c);
    assert!(e.contains("x"), "{e}");
    c.vars.insert("x".to_string(), 1.0);
    c.time_secs = f64::NAN;
    let e = err("1 + 1", &c);
    assert!(e.contains("time"), "{e}");
}

#[test]
fn clamp_and_smoothstep_refusals() {
    let e = err("clamp(1, 5, 2)", &ctx());
    assert!(e.contains("clamp"), "{e}");
    let e = err("smoothstep(3, 3, 1)", &ctx());
    assert!(e.contains("smoothstep"), "{e}");
    let _: HashMap<String, f64> = HashMap::new();
}

/// A flat chain is a tree as deep as it is long; neither checking nor
/// evaluating it may recurse down it.
#[test]
fn a_long_flat_chain_fits_a_small_stack() {
    let chain = vec!["1"; 4999].join("+");
    std::thread::Builder::new()
        .stack_size(512 * 1024)
        .spawn(move || {
            validate(&chain).unwrap();
            assert_eq!(ev(&chain), 4999.0);
        })
        .unwrap()
        .join()
        .unwrap();
}

/// A `:` belongs to a name only under the `layer:` prefix.
#[test]
fn a_ternary_needs_no_spaces_around_variables() {
    let c = with_vars(&[("x", 1.0), ("a", 2.0), ("b", 3.0), ("layer:l.opacity", 4.0)]);
    for (expr, want) in [
        ("x>0?a:b", 2.0),
        ("x<0?a:b", 3.0),
        ("x?layer:l.opacity:b", 4.0),
    ] {
        assert_eq!(eval(expr, &c).unwrap(), want, "{expr}");
    }
}
