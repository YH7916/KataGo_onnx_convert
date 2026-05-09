if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Convert KataGo .bin/.txt.gz to dynamic ONNX.")
    parser.add_argument("--model", type=str, required=True, help="KataGo model file")
    parser.add_argument("--model-config", type=str, required=True, help="KataGo model.config.json")
    parser.add_argument("--output", type=str, default="models/kata_dynamic.onnx", help="Output ONNX file")
    args = parser.parse_args()

    try:
        from scripts.convert_dynamic import main
    except ModuleNotFoundError as exc:
        if exc.name == "torch":
            raise SystemExit(
                "convert_dynamic.py requires PyTorch. Install torch in this Python environment, "
                "or run this command with an environment that already has torch."
            ) from exc
        raise

    main(args)
