#!/usr/bin/env python3
"""Convert MiDaS small (relative inverse depth) to a LiteRT (.tflite) model.

Run once on a dev machine (not on the phone), then copy the output into
app/src/main/assets/midas_small.tflite.

Prerequisites:

    pip install -r tools/requirements.txt

Examples:

    # Recommended path: ai-edge-torch (fp32, GPU-friendly)
    python tools/convert_midas.py --method ai-edge-torch \
        --output app/src/main/assets/midas_small.tflite

    # Alternative path: ONNX -> SavedModel -> TFLiteConverter (add --half for fp16)
    python tools/convert_midas.py --method onnx-tf --half \
        --output app/src/main/assets/midas_small.tflite

Both produce a single-image 256x256 model. Start with fp32/fp16 before
attempting int8, which needs a representative calibration dataset and costs
accuracy.
"""

import argparse
import sys

INPUT_SHAPE = (1, 3, 256, 256)


def load_model():
    import torch

    # trust_repo=True avoids the interactive prompt for the intel-isl/MiDaS repo.
    model = torch.hub.load("intel-isl/MiDaS", "MiDaS_small", trust_repo=True)
    model.eval()
    return model


def convert_ai_edge_torch(model, output_path):
    import ai_edge_torch
    import torch

    dummy = (torch.rand(*INPUT_SHAPE),)
    edge_model = ai_edge_torch.convert(model, dummy)
    edge_model.export(output_path)
    print(f"[ok] exported {output_path} (fp32)")


def convert_onnx_tf(model, output_path, half=False):
    import onnx
    import onnx_tf
    import tensorflow as tf
    import torch

    onnx_path = output_path + ".onnx"
    saved_model_dir = output_path + ".saved_model"

    torch.onnx.export(
        model,
        torch.rand(*INPUT_SHAPE),
        onnx_path,
        input_names=["input"],
        output_names=["output"],
        opset_version=13,
    )

    onnx_model = onnx.load(onnx_path)
    tf_rep = onnx_tf.backend.prepare(onnx_model)
    tf_rep.export_graph(saved_model_dir)

    converter = tf.lite.TFLiteConverter.from_saved_model(saved_model_dir)
    converter.optimizations = [tf.lite.Optimize.DEFAULT]
    if half:
        converter.target_spec.supported_types = [tf.float16]
    tflite_model = converter.convert()

    with open(output_path, "wb") as f:
        f.write(tflite_model)
    print(f"[ok] exported {output_path} ({'fp16' if half else 'fp32'})")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--method",
        choices=["ai-edge-torch", "onnx-tf"],
        default="ai-edge-torch",
    )
    parser.add_argument("--output", default="midas_small.tflite")
    parser.add_argument("--half", action="store_true", help="fp16 (onnx-tf path only)")
    args = parser.parse_args()

    model = load_model()
    if args.method == "ai-edge-torch":
        convert_ai_edge_torch(model, args.output)
    else:
        convert_onnx_tf(model, args.output, half=args.half)
    return 0


if __name__ == "__main__":
    sys.exit(main())
