from argparse import ArgumentParser

import numpy as np
import onnx
import onnxruntime as ort


def verify(model_path: str = "models/raw/kata1-b6c96.dynamic.onnx") -> None:
    print(f"Checking model: {model_path}")

    model = onnx.load(model_path)
    onnx.checker.check_model(model)
    print("ONNX graph check: OK")

    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    dummy_binary = np.random.randn(1, 22, 19, 19).astype(np.float32)
    dummy_binary[:, 0, :, :] = 1.0
    dummy_global = np.random.randn(1, 19).astype(np.float32)

    outputs = session.run(
        None,
        {
            "input_binary": dummy_binary,
            "input_global": dummy_global,
        },
    )
    policy, value, misc, ownership = outputs

    print("Inference: OK")
    print(f"Policy    : {policy.shape}")
    print(f"Value     : {value.shape}")
    print(f"Misc      : {misc.shape}")
    print(f"Ownership : {ownership.shape}")


def main() -> None:
    parser = ArgumentParser(description="Verify an exported KataGo ONNX model.")
    parser.add_argument("--model", default="models/raw/kata1-b6c96.dynamic.onnx")
    args = parser.parse_args()
    verify(args.model)


if __name__ == "__main__":
    main()
