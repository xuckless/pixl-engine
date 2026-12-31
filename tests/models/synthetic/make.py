"""Generate the tiny synthetic ONNX models tests/ai.rs drives through the
engine. Each one's answer is known exactly, so a test can tell a wrong layout,
channel order, element type, range or tile geometry from a right one without
a trained model. The .onnx files beside this script are its output and are
committed; rerun it only to change them:

    python3 -m pip install onnx==1.23.0 numpy
    python3 tests/models/synthetic/make.py
"""

import os

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper

HERE = os.path.dirname(os.path.abspath(__file__))
OPSET = [helper.make_opsetid("", 17)]


def save(graph, name, props=None):
    model = helper.make_model(graph, opset_imports=OPSET, producer_name="pixl-engine tests")
    model.ir_version = 8  # loadable by ONNX Runtime 1.23 and later
    if props:
        # What the graph states it reads (Pass 137), as PIXL's exporter writes it.
        helper.set_model_props(model, props)
    onnx.checker.check_model(model)
    onnx.save(model, os.path.join(HERE, name + ".onnx"))


def const(name, array):
    return numpy_helper.from_array(np.asarray(array), name)


def nearest(inp, out, factor):
    """Nearest-neighbour ×factor on an NCHW float tensor: pixel replication."""
    return helper.make_node(
        "Resize",
        [inp, "", "scales"],
        [out],
        mode="nearest",
        coordinate_transformation_mode="asymmetric",
        nearest_mode="floor",
    ), const("scales", np.array([1, 1, factor, factor], np.float32))


def image(name, elem, dims):
    return helper.make_tensor_value_info(name, elem, dims)


# ×2 and ×4, NCHW, f32, dynamic, RGB 0..1 in and out: Real-ESRGAN's shape.
for factor in (2, 4):
    node, scales = nearest("input", "output", factor)
    save(
        helper.make_graph(
            [node],
            f"nearest{factor}",
            [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
            [image("output", TensorProto.FLOAT, [1, 3, "H", "W"])],
            [scales],
        ),
        f"nearest{factor}_nchw_f32",
    )

# ×2, NHWC, f16 in and out.
node, scales = nearest("nchw", "up", 2)
save(
    helper.make_graph(
        [
            helper.make_node("Cast", ["image"], ["f32"], to=TensorProto.FLOAT),
            helper.make_node("Transpose", ["f32"], ["nchw"], perm=[0, 3, 1, 2]),
            node,
            helper.make_node("Transpose", ["up"], ["nhwc"], perm=[0, 2, 3, 1]),
            helper.make_node("Cast", ["nhwc"], ["upscaled"], to=TensorProto.FLOAT16),
        ],
        "nearest2_nhwc_f16",
        [image("image", TensorProto.FLOAT16, [1, "h", "w", 3])],
        [image("upscaled", TensorProto.FLOAT16, [1, "H", "W", 3])],
        [scales],
    ),
    "nearest2_nhwc_f16",
)

# ×2 of the tensor's first channel, written to all three: grey = channel 0.
# Declared RGB it answers with red, declared BGR with blue.
node, scales = nearest("first", "up", 2)
save(
    helper.make_graph(
        [
            helper.make_node("Slice", ["input", "starts", "ends", "axes"], ["first"]),
            node,
            helper.make_node("Concat", ["up", "up", "up"], ["output"], axis=1),
        ],
        "first_channel2",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "H", "W"])],
        [scales, const("starts", np.array([0], np.int64)), const("ends", np.array([1], np.int64)), const("axes", np.array([1], np.int64))],
    ),
    "first_channel2_nchw_f32",
)

# ×2 that takes 0..255 and answers in 0..1.
node, scales = nearest("input", "up", 2)
save(
    helper.make_graph(
        [node, helper.make_node("Div", ["up", "d"], ["output"])],
        "nearest2_byte_in",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "H", "W"])],
        [scales, const("d", np.array(255.0, np.float32))],
    ),
    "nearest2_byte_in",
)

# ×2 fixed at 64×64 in, 128×128 out.
node, scales = nearest("input", "output", 2)
save(
    helper.make_graph(
        [node],
        "nearest2_fixed64",
        [image("input", TensorProto.FLOAT, [1, 3, 64, 64])],
        [image("output", TensorProto.FLOAT, [1, 3, 128, 128])],
        [scales],
    ),
    "nearest2_fixed64",
)

# ×2 with a second output listed first, as exports with an auxiliary head
# (FBCNN's quality estimate) have.
node, scales = nearest("input", "image", 2)
save(
    helper.make_graph(
        [node, helper.make_node("ReduceMean", ["input"], ["aux3"], keepdims=0), helper.make_node("Reshape", ["aux3", "one"], ["aux"])],
        "two_outputs",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("aux", TensorProto.FLOAT, [1]), image("image", TensorProto.FLOAT, [1, 3, "H", "W"])],
        [scales, const("one", np.array([1], np.int64))],
    ),
    "nearest2_two_outputs",
)
# ×1 models for the enhance chain's Model steps.
# Identity: the frame comes back as it went in.
save(
    helper.make_graph(
        [helper.make_node("Identity", ["input"], ["output"])],
        "identity1",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
    ),
    "identity1_nchw_f32",
)

# Invert: 1 − x, so a strength is visible as an exact blend.
save(
    helper.make_graph(
        [helper.make_node("Sub", ["one", "input"], ["output"])],
        "invert1",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [const("one", np.array(1.0, np.float32))],
    ),
    "invert1_nchw_f32",
)

# RGB + a fourth, constant plane (DRUNet's noise map): answers RGB + plane.
save(
    helper.make_graph(
        [
            helper.make_node("Split", ["input", "split"], ["rgb", "plane"], axis=1),
            helper.make_node("Add", ["rgb", "plane"], ["output"]),
        ],
        "plane1",
        [image("input", TensorProto.FLOAT, [1, 4, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [const("split", np.array([3, 1], np.int64))],
    ),
    "plane1_nchw_f32",
)

# RGB and a separate [1, 1, 1, 1] tensor (FFDNet's σ): answers RGB + σ.
save(
    helper.make_graph(
        [helper.make_node("Add", ["input", "sigma"], ["output"])],
        "sigma1",
        [
            image("input", TensorProto.FLOAT, [1, 3, "h", "w"]),
            image("sigma", TensorProto.FLOAT, [1, 1, 1, 1]),
        ],
        [image("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
    ),
    "sigma1_nchw_f32",
)
# Segmentation: a 2×2 average pool, so the answer's grid is half the input's
# and a letterboxed frame's edges fall between its pixels.
save(
    helper.make_graph(
        [helper.make_node("AveragePool", ["input"], ["output"], kernel_shape=[2, 2], strides=[2, 2])],
        "pool2",
        [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("output", TensorProto.FLOAT, [1, 3, "H", "W"])],
    ),
    "pool2_nchw_f32",
)

# Inpainting: an image and a hole mask (1 = fill) in, the hole filled with a
# constant colour and everything else passed through:
# output = image + mask · (fill − image). Dynamic, and fixed at 64×64.
for name, hw in (("inpaint_const_nchw_f32", ["h", "w"]), ("inpaint_const_fixed64", [64, 64])):
    save(
        helper.make_graph(
            [
                helper.make_node("Sub", ["fill", "image"], ["gap"]),
                helper.make_node("Mul", ["mask", "gap"], ["moved"]),
                helper.make_node("Add", ["image", "moved"], ["output"]),
            ],
            name,
            [
                image("image", TensorProto.FLOAT, [1, 3] + hw),
                image("mask", TensorProto.FLOAT, [1, 1] + hw),
            ],
            [image("output", TensorProto.FLOAT, [1, 3] + hw)],
            [const("fill", np.array([0.25, 0.5, 0.75], np.float32).reshape(1, 3, 1, 1))],
        ),
        name,
    )

# A prompt segmenter in SAM 2.1's shape, small enough to reason about. The
# encoder takes a 64×64 image and keeps three average pools of it under SAM
# 2.1's output names (declared with symbolic dimensions, as samexporter's
# graph declares them). The decoder takes them, the box and clicks on that
# 64-pixel grid and a previous 16×16 answer, and answers three candidates on a
# 16×16 grid covering the whole input grid:
#   0: 1 in every cell whose centre ((i + ½) × 4) lies in the box the points
#      labelled 2 (top-left) and 3 (bottom-right) span, else 0;
#   1: mask_input × has_mask_input;
#   2: (foreground clicks − background clicks) + the three embeddings' means;
# and iou_predictions [0.6, 0.5 + 0.4 × has_mask_input, 0.7].
F = TensorProto.FLOAT


def sam_encoder():
    def sym(prefix):
        return [f"{prefix}_{i}" for i in range(4)]

    save(
        helper.make_graph(
            [
                helper.make_node("AveragePool", ["image"], ["high_res_feats_0"], kernel_shape=[2, 2], strides=[2, 2]),
                helper.make_node("AveragePool", ["image"], ["high_res_feats_1"], kernel_shape=[4, 4], strides=[4, 4]),
                helper.make_node("AveragePool", ["image"], ["image_embed"], kernel_shape=[8, 8], strides=[8, 8]),
            ],
            "sam_encoder_pool",
            [image("image", F, [1, 3, 64, 64])],
            [
                image("high_res_feats_0", F, sym("h0")),
                image("high_res_feats_1", F, sym("h1")),
                image("image_embed", F, sym("e")),
            ],
        ),
        "sam_encoder_pool",
    )


def sam_decoder(name, embed=(1, 3, 8, 8), extra=False, nan_iou=False):
    centres = ((np.arange(16) + 0.5) * 4).astype(np.float32)
    inits = [
        const("zero", np.array(0, np.float32)),
        const("one", np.array(1, np.float32)),
        const("two", np.array(2, np.float32)),
        const("three", np.array(3, np.float32)),
        const("ax1", np.array([1], np.int64)),
        const("ax2", np.array([2], np.int64)),
        const("idx0", np.array([0], np.int64)),
        const("idx1", np.array([1], np.int64)),
        const("l111", np.array([-1, 1, 1, 1], np.int64)),
        const("xs", centres.reshape(1, 1, 1, 16)),
        const("ys", centres.reshape(1, 1, 16, 1)),
        const("grid0", np.zeros((1, 1, 16, 16), np.float32)),
        const("iou0", np.array(0.6, np.float32)),
        const("iou1", np.array(0.5, np.float32)),
        const("iou1k", np.array(0.4, np.float32)),
        const("iou2", np.array(np.nan if nan_iou else 0.7, np.float32)),
    ]
    n = []

    def node(op, ins, out, **kw):
        n.append(helper.make_node(op, ins, [out], **kw))

    # A corner: the coordinates of the point carrying `label`, [L, 2].
    for label, out in (("two", "tl"), ("three", "br")):
        node("Equal", ["point_labels", label], out + "_is")
        node("Cast", [out + "_is"], out + "_f", to=F)
        node("Unsqueeze", [out + "_f", "ax2"], out + "_u")
        node("Mul", [out + "_u", "point_coords"], out + "_m")
        node("ReduceSum", [out + "_m", "ax1"], out, keepdims=0)
    for src, idx, out in (("tl", "idx0", "x0"), ("tl", "idx1", "y0"), ("br", "idx0", "x1"), ("br", "idx1", "y1")):
        node("Gather", [src, idx], out + "_g", axis=1)
        node("Reshape", [out + "_g", "l111"], out)
    node("GreaterOrEqual", ["xs", "x0"], "a")
    node("Less", ["xs", "x1"], "b")
    node("GreaterOrEqual", ["ys", "y0"], "c")
    node("Less", ["ys", "y1"], "d")
    node("And", ["a", "b"], "ab")
    node("And", ["c", "d"], "cd")
    node("And", ["ab", "cd"], "inside")
    node("Cast", ["inside"], "c0", to=F)
    # The previous answer, where there is one.
    node("Reshape", ["has_mask_input", "l111"], "has4")
    node("Mul", ["mask_input", "has4"], "c1")
    # The clicks, and every embedding.
    for label, out in (("one", "fg"), ("zero", "bg")):
        node("Equal", ["point_labels", label], out + "_is")
        node("Cast", [out + "_is"], out + "_f", to=F)
        node("ReduceSum", [out + "_f", "ax1"], out, keepdims=0)
    node("Sub", ["fg", "bg"], "clicks")
    for src, out in (("image_embed", "m0"), ("high_res_feats_0", "m1"), ("high_res_feats_1", "m2")):
        node("ReduceMean", [src], out, keepdims=0)
    node("Add", ["m0", "m1"], "m01")
    node("Add", ["m01", "m2"], "means")
    node("Add", ["clicks", "means"], "v")
    node("Reshape", ["v", "l111"], "v4")
    node("Add", ["v4", "grid0"], "c2")
    node("Concat", ["c0", "c1", "c2"], "masks", axis=1)
    # The quality estimates.
    node("Unsqueeze", ["has_mask_input", "ax1"], "h2")
    node("Mul", ["h2", "iou1k"], "hk")
    node("Add", ["hk", "iou1"], "q1")
    node("Mul", ["h2", "zero"], "h0")
    node("Add", ["h0", "iou0"], "q0")
    if extra:
        node("ReduceSum", ["orig_im_size"], "orig", keepdims=0)
        node("Mul", ["orig", "zero"], "orig0")
        node("Add", ["h0", "orig0"], "h0x")
        node("Add", ["h0x", "iou2"], "q2")
    else:
        node("Add", ["h0", "iou2"], "q2")
    node("Concat", ["q0", "q1", "q2"], "iou_predictions", axis=1)
    inputs = [
        image("image_embed", F, list(embed)),
        image("high_res_feats_0", F, [1, 3, 32, 32]),
        image("high_res_feats_1", F, [1, 3, 16, 16]),
        image("point_coords", F, ["num_labels", "num_points", 2]),
        image("point_labels", F, ["num_labels", "num_points"]),
        image("mask_input", F, ["num_labels", 1, 16, 16]),
        image("has_mask_input", F, ["num_labels"]),
    ]
    if extra:
        inputs.append(image("orig_im_size", F, [2]))
    save(
        helper.make_graph(
            n,
            name,
            inputs,
            [
                image("masks", F, ["num_labels", 3, 16, 16]),
                image("iou_predictions", F, ["num_labels", 3]),
            ],
            inits,
        ),
        name,
    )


# Pass 137: graphs that state the space they read in their metadata, each the
# request's own JSON for the field. `PixlRgb` models read and answer -1..1.
LOG64 = {"pixl.model_space": '{"PixlRgb":{"encoding":{"Log":{"gain":64.0,"peak":64.0}}}}'}


def pinned(nodes, name, props, inits=()):
    save(
        helper.make_graph(
            nodes,
            name,
            [image("input", TensorProto.FLOAT, [1, 3, "h", "w"])],
            [image("output", TensorProto.FLOAT, [1, 3, "h", "w"])],
            list(inits),
        ),
        name,
        props,
    )


# Identity, stating the log curve; and stating sRGB.
pinned([helper.make_node("Identity", ["input"], ["output"])], "identity1_pixlrgb_log64", LOG64)
pinned([helper.make_node("Identity", ["input"], ["output"])], "identity1_srgb_pinned", {"pixl.model_space": '"Srgb"'})

# A 3x3 mean (reach 1, the frame's edge excluded from the count), stating the
# log curve: a neighbourhood model for tiles, regions and threads.
pinned(
    [helper.make_node("AveragePool", ["input"], ["output"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], count_include_pad=0)],
    "mean3_pixlrgb_log64",
    LOG64,
)

# 3 * sqrt(x) - 1, stating the log curve: not a number below zero, past 1
# above 4/9, so what a model answers out of range can be counted.
pinned(
    [
        helper.make_node("Sqrt", ["input"], ["root"]),
        helper.make_node("Mul", ["root", "three"], ["scaled"]),
        helper.make_node("Sub", ["scaled", "one"], ["output"]),
    ],
    "overshoot1_pixlrgb_log64",
    LOG64,
    [const("three", np.array(3.0, np.float32)), const("one", np.array(1.0, np.float32))],
)

# A learned demosaic's shape (three planes in, RGB out) that answers its
# planes, stating a mosaic curve: each photosite comes back in its own
# colour's plane through the curve and its way back.
save(
    helper.make_graph(
        [helper.make_node("Identity", ["mosaic"], ["rgb"])],
        "planes3_identity_curve",
        [image("mosaic", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("rgb", TensorProto.FLOAT, [1, 3, "h", "w"])],
    ),
    "planes3_identity_curve",
    {"pixl.mosaic_encoding": '{"Curve":{"encoding":{"Log":{"gain":16.0,"peak":8.0}}}}'},
)


# Pass 138: a learned demosaic told the noise (four planes in: R, G, B and
# each photosite's noise; RGB out). It answers the mosaic (the colour planes'
# sum) in red, the noise plane in green and the noise plane's 3x3 mean in
# blue, so a test reads back what the model was told, and a window fed other
# pixels answers otherwise. `planes4_noise_curve` states the curve and the
# noise map, as PIXL's exporter does; `planes4_unstated_curve` states the
# curve alone.
def planes4(name, props):
    save(
        helper.make_graph(
            [
                helper.make_node("Conv", ["mosaic", "mix"], ["both"], kernel_shape=[1, 1]),
                helper.make_node("Conv", ["mosaic", "fourth"], ["noise"], kernel_shape=[1, 1]),
                helper.make_node("AveragePool", ["noise"], ["mean"], kernel_shape=[3, 3], pads=[1, 1, 1, 1], strides=[1, 1], count_include_pad=0),
                helper.make_node("Concat", ["both", "mean"], ["rgb"], axis=1),
            ],
            name,
            [image("mosaic", TensorProto.FLOAT, [1, 4, "h", "w"])],
            [image("rgb", TensorProto.FLOAT, [1, 3, "h", "w"])],
            [
                const("mix", np.array([[1, 1, 1, 0], [0, 0, 0, 1]], np.float32).reshape(2, 4, 1, 1)),
                const("fourth", np.array([0, 0, 0, 1], np.float32).reshape(1, 4, 1, 1)),
            ],
        ),
        name,
        props,
    )


CURVE16 = {"pixl.mosaic_encoding": '{"Curve":{"encoding":{"Log":{"gain":16.0,"peak":8.0}}}}'}
planes4("planes4_noise_curve", {**CURVE16, "pixl.mosaic_noise": '"Map"'})
planes4("planes4_unstated_curve", CURVE16)

sam_encoder()
sam_decoder("sam_decoder_box")
sam_decoder("sam_decoder_extra", extra=True)
sam_decoder("sam_decoder_wide", embed=(1, 3, 16, 16))
sam_decoder("sam_decoder_nan_iou", nan_iou=True)

# A prompt encoder whose only embedding tensor is NaN: the run that
# produces it must refuse by tensor name (its byte format would).
save(
    helper.make_graph(
        [
            helper.make_node(
                "Constant",
                [],
                ["image_embed"],
                value=const("nan", np.full((1, 1, 1, 1), np.nan, np.float32)),
            )
        ],
        "nan1",
        [image("image", TensorProto.FLOAT, [1, 3, "h", "w"])],
        [image("image_embed", TensorProto.FLOAT, [1, 1, 1, 1])],
    ),
    "nan1_nchw_f32",
)

print("written to", HERE)
