from argparse import ArgumentParser
from pathlib import Path
from tempfile import TemporaryDirectory


def default_output_path(input_path: str, suffix: str) -> str:
    path = Path(input_path)
    stem = path.name[:-5] if path.name.endswith(".onnx") else path.stem
    return str(path.with_name(f"{stem}.{suffix}.onnx"))


def file_size_mb(path: str) -> float:
    return Path(path).stat().st_size / (1024 * 1024)


def print_size_change(input_path: str, output_path: str) -> None:
    input_size = file_size_mb(input_path)
    output_size = file_size_mb(output_path)
    ratio = output_size / input_size if input_size else 0
    saved = 1 - ratio
    print(f"Input : {input_path} ({input_size:.2f} MB)")
    print(f"Output: {output_path} ({output_size:.2f} MB)")
    print(f"Size  : {ratio:.2%} of original, saved {saved:.2%}")


def quantize_fp16(input_path: str, output_path: str, keep_io_types: bool) -> None:
    try:
        import onnx
        from onnxconverter_common import float16

        model = onnx.load(input_path)
        model_fp16 = float16.convert_float_to_float16(model, keep_io_types=keep_io_types)
        onnx.save(model_fp16, output_path)
    except ImportError:
        import onnxmltools
        from onnxmltools.utils.float16_converter import convert_float_to_float16

        model = onnxmltools.utils.load_model(input_path)
        try:
            model_fp16 = convert_float_to_float16(model, keep_io_types=keep_io_types)
        except TypeError:
            if keep_io_types:
                print("Warning: installed onnxmltools does not support keep_io_types; IO may become FP16.")
            model_fp16 = convert_float_to_float16(model)
        onnxmltools.utils.save_model(model_fp16, output_path)

    print("FP16 conversion finished.")
    print_size_change(input_path, output_path)


def quantize_int8_dynamic(
    input_path: str,
    output_path: str,
    weight_type: str,
    per_channel: bool,
    preprocess: bool,
) -> None:
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from onnxruntime.quantization.preprocess import quant_pre_process

    quant_weight_type = QuantType.QInt8 if weight_type == "qint8" else QuantType.QUInt8

    with TemporaryDirectory() as tmp_dir:
        model_input = input_path
        if preprocess:
            preprocessed = str(Path(tmp_dir) / "model.preprocessed.onnx")
            print("Pre-processing ONNX graph for quantization...")
            try:
                quant_pre_process(input_path, preprocessed)
                model_input = preprocessed
            except Exception as exc:
                print(f"Warning: quantization pre-processing failed: {exc}")
                print("Falling back to direct dynamic quantization.")

        print(f"Running INT8 dynamic quantization ({weight_type}, per_channel={per_channel})...")
        quantize_dynamic(
            model_input=model_input,
            model_output=output_path,
            weight_type=quant_weight_type,
            per_channel=per_channel,
        )

    print("INT8 dynamic quantization finished.")
    print_size_change(input_path, output_path)


def main() -> None:
    parser = ArgumentParser(description="Compress ONNX models to FP16 and/or INT8.")
    parser.add_argument("--input", type=str, required=True, help="Input ONNX model path.")
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Output path. Only valid when --mode is fp16 or int8.",
    )
    parser.add_argument(
        "--mode",
        choices=["fp16", "int8", "all"],
        default="fp16",
        help="Compression mode. Use all to emit both FP16 and INT8 models.",
    )
    parser.add_argument(
        "--no-keep-io-types",
        action="store_true",
        help="Allow FP16 conversion to also change graph input/output tensor types to FP16.",
    )
    parser.add_argument(
        "--weight-type",
        choices=["qint8", "quint8"],
        default="qint8",
        help="INT8 weight type for ONNX Runtime dynamic quantization.",
    )
    parser.add_argument(
        "--per-channel",
        action="store_true",
        help="Use per-channel weight quantization when supported by ONNX Runtime.",
    )
    parser.add_argument(
        "--skip-preprocess",
        action="store_true",
        help="Skip ONNX Runtime quantization pre-processing.",
    )

    args = parser.parse_args()
    if args.mode == "all" and args.output is not None:
        raise ValueError("--output is only supported with --mode fp16 or --mode int8.")

    input_path = str(Path(args.input))
    keep_io_types = not args.no_keep_io_types
    preprocess = not args.skip_preprocess

    if args.mode in ("fp16", "all"):
        output_path = args.output if args.mode == "fp16" and args.output else default_output_path(input_path, "fp16")
        quantize_fp16(input_path, output_path, keep_io_types)

    if args.mode in ("int8", "all"):
        output_path = args.output if args.mode == "int8" and args.output else default_output_path(input_path, "int8")
        quantize_int8_dynamic(
            input_path=input_path,
            output_path=output_path,
            weight_type=args.weight_type,
            per_channel=args.per_channel,
            preprocess=preprocess,
        )


if __name__ == "__main__":
    main()
