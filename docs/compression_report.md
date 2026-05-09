# Compression Report

This report records the local CuteGo KataGo ONNX compression run.

## Supported Raw Models

| Raw model | Status |
|---|---|
| `models/raw/kata1-b6c96-s175395328-d26788732.txt.gz` | Converted |
| `models/raw/kata1-b10c128-s1141046784-d204142634.txt.gz` | Converted |
| `models/raw/kata1-b15c192-s1672170752-d466197061.txt.gz` | Converted |
| `models/raw/kata1-b18c384nbt-s9996604416-d4316597426.bin.gz` | Not supported by current v8 text-network parser |

The b18 model uses a newer header format. The current converter expects the v8 text-network layout and fails when parsing its header.

## Results

| Family | Model | Size | Compression | Load + dummy inference |
|---|---|---:|---:|---|
| b6 | `kata1-b6c96.dynamic.onnx` | 3.95 MB | 100.00% | OK |
| b6 | `kata1-b6c96.dynamic.fp16.onnx` | 2.00 MB | 50.62% | OK |
| b6 | `kata1-b6c96.dynamic.int8.onnx` | 1.05 MB | 26.63% | OK |
| b10 | `kata1-b10c128.dynamic.onnx` | 11.45 MB | 100.00% | OK |
| b10 | `kata1-b10c128.dynamic.fp16.onnx` | 5.76 MB | 50.27% | OK |
| b10 | `kata1-b10c128.dynamic.int8.onnx` | 2.95 MB | 25.77% | OK |
| b15 | `kata1-b15c192.dynamic.onnx` | 37.92 MB | 100.00% | OK |
| b15 | `kata1-b15c192.dynamic.fp16.onnx` | 19.00 MB | 50.10% | OK |
| b15 | `kata1-b15c192.dynamic.int8.onnx` | 9.60 MB | 25.33% | OK |

## Commands

Convert b10:

```powershell
D:\Dev\Environment\Scoop\apps\miniconda3\current\envs\d2l\python.exe .\convert_dynamic.py `
  --model .\models\raw\kata1-b10c128-s1141046784-d204142634.txt.gz `
  --model-config .\models\model.config.json `
  --output .\models\raw\kata1-b10c128.dynamic.onnx
```

Convert b15:

```powershell
D:\Dev\Environment\Scoop\apps\miniconda3\current\envs\d2l\python.exe .\convert_dynamic.py `
  --model .\models\raw\kata1-b15c192-s1672170752-d466197061.txt.gz `
  --model-config .\models\model.config.json `
  --output .\models\raw\kata1-b15c192.dynamic.onnx
```

Compress any converted model:

```powershell
python .\quantize.py --input .\models\raw\kata1-b10c128.dynamic.onnx --mode all --per-channel
```

Verify a model:

```powershell
python .\verify_onnx.py --model .\models\raw\kata1-b10c128.dynamic.int8.onnx
```

## Notes

- FP16 keeps graph inputs and outputs as FP32 by default.
- INT8 uses ONNX Runtime dynamic post-training quantization with per-channel weights.
- ONNX Runtime symbolic pre-processing fails on these dynamic-shape graphs, so the script falls back to direct dynamic quantization.
- Local ONNX Runtime CPU load and dummy inference passed. Browser / TapTap runtime compatibility and gameplay quality still need validation before replacing CuteGo's production model.
