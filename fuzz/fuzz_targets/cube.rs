//! The `.cube` parser on any text, and a table it accepts applied to a small
//! RGB frame under every out-of-domain rule.

#![no_main]

use libfuzzer_sys::fuzz_target;
use pixl_engine::{
    convert, Blend, ColourSpaceRef, ConvertRequest, Grade, GradeLayer, GradeOp, GradeSpace,
    GradeStage, InputFormat, LutRef, OutOfDomain, RenderingIntent,
};
use pixl_engine_fuzz::{request, tiff_rgb8};

fuzz_target!(|data: &[u8]| {
    let text = String::from_utf8_lossy(data).into_owned();
    let rgb: Vec<u8> = (0..4 * 4 * 3).map(|i| (i * 47 % 256) as u8).collect();
    let Some(frame) = tiff_rgb8(4, 4, &rgb, None) else {
        return;
    };
    for rule in [
        OutOfDomain::Clamp,
        OutOfDomain::ScaleHeadroom,
        OutOfDomain::ExtendSlope,
    ] {
        let grade = Grade {
            layers: vec![GradeLayer {
                name: "cube".into(),
                enabled: true,
                opacity: 1.0,
                mask: None,
                blend: Blend::NORMAL,
                stages: vec![GradeStage {
                    space: GradeSpace::Encoded {
                        space: ColourSpaceRef::Srgb,
                        intent: RenderingIntent::RelativeColorimetric,
                        black_point_compensation: false,
                    },
                    ops: vec![GradeOp::Lut {
                        lut: LutRef::Cube(text.clone()),
                        amount: 1.0,
                        out_of_domain: rule,
                    }],
                }],
            }],
        };
        let _ = convert(ConvertRequest {
            grade: Some(grade),
            ..request(&frame, InputFormat::Tiff)
        });
    }
});
