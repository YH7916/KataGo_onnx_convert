from argparse import ArgumentParser
import sys
from pathlib import Path

import numpy as np
import torch
import torch.onnx

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from katago_onnx_convert.model import KataGoInferenceModel
from katago_onnx_convert.netparser import read_model


def main(args):
    model_spec = read_model(args.model, args.model_config)
    model = KataGoInferenceModel(model_spec)
    print("Model building completed")
    model.fill_weights()

    # 注意：这里的 10 是 batch size。如果您的 App 每次只传 1 个局面，可以改成 1。
    # 但 ONNX Runtime 通常能自适应 Batch 维，除非被写死了。
    # 为了保险，我们先用 1。
    dummy_input_binary = torch.randn(1, 22, 19, 19)
    dummy_input_binary[:, 0, :, :] = 1.0
    dummy_input_global = torch.randn(1, 19)
    
    input_names = ["input_binary", "input_global"]
    output_names = ["output_policy", "output_value", "output_miscvalue", "output_ownership"]

    print(f"Exporting ONNX model to {args.output}...")

    torch.onnx.export(
        model,
        (dummy_input_binary, dummy_input_global),
        args.output,
        export_params=True,
        verbose=False, # 关掉 verbose 减少刷屏
        opset_version=12,  # 使用 Opset 12
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        # 临时移除 dynamic_axes 以确保 100% 成功导出
        # dynamic_axes={
        #    "input_binary": {0: "batch_size"},
        #    "input_global": {0: "batch_size"},
        #    "output_policy": {0: "batch_size"},
        #    "output_value": {0: "batch_size"},
        #    "output_miscvalue": {0: "batch_size"},
        #    "output_ownership": {0: "batch_size"},
        # },
    )
    print("Done!")

    print(f"ONNX model saved in {args.output}")


if __name__ == "__main__":
    description = """
    Convert KataGo .bin model to .onnx file.
    """
    parser = ArgumentParser(description)
    parser.add_argument(
        "--model", type=str, required=True, help="KataGo .bin network file location"
    )
    parser.add_argument(
        "--model-config",
        type=str,
        required=True,
        help="KataGo model.config.json file location (usually archived in the .zip file)",
    )
    parser.add_argument(
        "--output", type=str, default=None, help="Output .onnx network file location"
    )

    args = parser.parse_args()
    if args.output is None:
        args.output = args.model.replace(".bin", ".onnx")

    main(args)
