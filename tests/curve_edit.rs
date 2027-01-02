//! The edits of a keyed curve (`Curve::edited`) and timecodes read back,
//! against formulas.

use pixl_engine::graph::{Curve, CurveEdit, Interp, Key};
use pixl_engine::{PixlError, Time};

fn at(ms: i64) -> Time {
    Time::new(ms, 1000).unwrap()
}

fn key(ms: i64, value: f64, interp: Interp) -> Key {
    Key {
        at: at(ms),
        value,
        interp,
    }
}

fn sample(c: &Curve, t: Time) -> f64 {
    c.sample(t, "curve", &mut |_| Ok(0.0)).unwrap()
}

fn keys(c: Curve) -> Vec<Key> {
    match c {
        Curve::Keys(keys) => keys,
        other => panic!("not keys: {other:?}"),
    }
}

fn near(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps, "{a} != {b} (eps {eps})");
}

/// A segment of each kind, then a level tail: handles of different lengths
/// so a split is not symmetric.
fn curve() -> Curve {
    Curve::Keys(vec![
        key(
            0,
            1.0,
            Interp::Bezier {
                out: [0.7, 4.0],
                in_: [-0.2, -6.0],
            },
        ),
        key(1000, 10.0, Interp::Linear),
        key(2000, -2.0, Interp::Step),
        key(3000, 5.0, Interp::Linear),
    ])
}

/// A key put in anywhere leaves every value where it was.
#[test]
fn inserting_a_key_keeps_the_curve() {
    let was = curve();
    for ms in [-500, 100, 437, 900, 1500, 2500, 3500] {
        let got = was.edited(&CurveEdit::InsertKey { at: at(ms) }).unwrap();
        got.validate("curve").unwrap();
        assert_eq!(keys(got.clone()).len(), 5, "{ms}");
        // solve_u stops within 1e-12 s, and no slope here passes 100 a second.
        near(sample(&got, at(ms)), sample(&was, at(ms)), 1e-10);
        for t in (-600..3700).step_by(13) {
            near(sample(&got, at(t)), sample(&was, at(t)), 1e-10);
        }
    }
}

#[test]
fn a_key_moves_and_its_handles_stay_inside_their_segments() {
    // The second key to 0.35 s: the first segment is shorter than its out
    // handle of 0.7 s, which is halved, direction kept.
    let got = keys(
        curve()
            .edited(&CurveEdit::MoveKey {
                index: 1,
                at: at(350),
                value: 8.0,
            })
            .unwrap(),
    );
    assert_eq!((got[1].at, got[1].value), (at(350), 8.0));
    let Interp::Bezier { out, in_ } = got[0].interp else {
        panic!("not a Bezier")
    };
    near(out[0], 0.35, 1e-12);
    near(out[1], 2.0, 1e-12);
    assert_eq!(in_, [-0.2, -6.0], "it fits as it was");
}

#[test]
fn removing_a_key_joins_its_neighbours() {
    let two = Curve::Keys(vec![
        key(
            0,
            0.0,
            Interp::Bezier {
                out: [0.3, 1.0],
                in_: [-0.3, -2.0],
            },
        ),
        key(
            1000,
            5.0,
            Interp::Bezier {
                out: [0.4, 3.0],
                in_: [-0.5, -4.0],
            },
        ),
        key(2000, 9.0, Interp::Linear),
    ]);
    let got = keys(two.edited(&CurveEdit::RemoveKey { index: 1 }).unwrap());
    assert_eq!(got.len(), 2);
    assert_eq!(
        got[0].interp,
        Interp::Bezier {
            out: [0.3, 1.0],
            in_: [-0.5, -4.0],
        }
    );
}

/// The tangents by the stated formula: at an end its line's slope, 0 at a
/// turn, else Catmull-Rom's held to three times the lesser slope; and a run
/// that only rises never falls.
#[test]
fn automatic_handles_are_monotone_catmull_rom() {
    // Slopes 1, 100, -1, per second.
    let c = Curve::Keys(vec![
        key(0, 0.0, Interp::Linear),
        key(1000, 1.0, Interp::Linear),
        key(2000, 101.0, Interp::Linear),
        key(3000, 100.0, Interp::Linear),
    ]);
    let got = c.edited(&CurveEdit::AutoHandles).unwrap();
    got.validate("curve").unwrap();
    // (101 - 0) / 2 is over 3 × 1; the third key is a turn.
    let tangents = [1.0, 3.0, 0.0, -1.0];
    for (i, k) in keys(got.clone()).iter().take(3).enumerate() {
        let Interp::Bezier { out, in_ } = k.interp else {
            panic!("not a Bezier")
        };
        near(out[0], 1.0 / 3.0, 1e-12);
        near(out[1], tangents[i] / 3.0, 1e-12);
        near(in_[0], -1.0 / 3.0, 1e-12);
        near(in_[1], -tangents[i + 1] / 3.0, 1e-12);
    }
    let mut last = 0.0;
    for ms in (0..=2000).step_by(10) {
        let v = sample(&got, at(ms));
        assert!(v >= last - 1e-12, "falls at {ms}: {v} after {last}");
        last = v;
    }
}

/// Fading out and in by equal power, the squares add to 1.
#[test]
fn an_equal_power_segment_is_a_quarter_sine() {
    let ramp = |from: f64, to: f64| {
        Curve::Keys(vec![
            key(0, from, Interp::EqualPower),
            key(1000, to, Interp::Step),
        ])
    };
    for ms in [0, 125, 500, 875, 1000] {
        let turn = ms as f64 / 1000.0 * std::f64::consts::FRAC_PI_2;
        let (up, down) = (
            sample(&ramp(0.0, 1.0), at(ms)),
            sample(&ramp(1.0, 0.0), at(ms)),
        );
        near(up, turn.sin(), 1e-12);
        near(down, turn.cos(), 1e-12);
        near(up * up + down * down, 1.0, 1e-12);
    }
}

#[test]
fn a_refused_edit_names_its_field() {
    let crossed = Curve::Keys(vec![
        key(
            0,
            0.0,
            Interp::Bezier {
                out: [1.0, 0.0],
                in_: [-1.0, 0.0],
            },
        ),
        key(1000, 1.0, Interp::Linear),
    ]);
    let equal_power = Curve::Keys(vec![
        key(0, 0.0, Interp::EqualPower),
        key(1000, 1.0, Interp::Step),
    ]);
    let one = Curve::Keys(vec![key(0, 0.0, Interp::Linear)]);
    let move_to = |ms| CurveEdit::MoveKey {
        index: 1,
        at: at(ms),
        value: 0.0,
    };
    for (c, edit, field) in [
        (curve(), CurveEdit::InsertKey { at: at(1000) }, "at"),
        (equal_power, CurveEdit::InsertKey { at: at(500) }, "at"),
        // x(0.7) = 0.532 while the first control point stands at 0.7.
        (crossed, CurveEdit::InsertKey { at: at(532) }, "at"),
        (curve(), move_to(2000), "at"),
        (curve(), CurveEdit::RemoveKey { index: 4 }, "index"),
        (one, CurveEdit::RemoveKey { index: 0 }, "index"),
        (Curve::Constant(1.0), CurveEdit::AutoHandles, "curve"),
    ] {
        match c.edited(&edit) {
            Err(PixlError::InvalidRequest { field: got, .. }) => assert_eq!(got, field, "{edit:?}"),
            other => panic!("{edit:?}: {other:?}"),
        }
    }
}
