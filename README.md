# KataGo ONNX Convert

KataGo model conversion and compression tools for [Cute-Go](https://github.com/YH7916/Cute-Go).

用于 [Cute-Go](https://github.com/YH7916/Cute-Go) 的 KataGo 模型转换与压缩工具。

## English

### What It Does

- Convert raw KataGo network files to dynamic ONNX.
- Compress ONNX models to FP16 or INT8 dynamic PTQ.
- Verify exported models with ONNX Runtime.

### Install

```powershell
pip install -r requirements.txt
```

`convert_dynamic.py` also needs PyTorch. On my machine, conversion is run with the `d2l` conda Python that already has `torch`.

### Convert Raw Model

```powershell
D:\Dev\Environment\Scoop\apps\miniconda3\current\envs\d2l\python.exe .\convert_dynamic.py `
  --model .\models\raw\kata1-b6c96-s175395328-d26788732.txt.gz `
  --model-config .\models\model.config.json `
  --output .\models\raw\kata1-b6c96.dynamic.onnx
```

### Compress

Generate both FP16 and INT8:

```powershell
python .\quantize.py `
  --input .\models\raw\kata1-b6c96.dynamic.onnx `
  --mode all `
  --per-channel
```

### Verify

```powershell
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.onnx
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.fp16.onnx
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.int8.onnx
```

### Current Result

| Model | Size | Compression | Load test |
|---|---:|---:|---|
| `b6 dynamic` | 3.95 MB | 100.00% | OK |
| `b6 fp16` | 2.00 MB | 50.62% | OK |
| `b6 int8` | 1.05 MB | 26.63% | OK |
| `b10 dynamic` | 11.45 MB | 100.00% | OK |
| `b10 fp16` | 5.76 MB | 50.27% | OK |
| `b10 int8` | 2.95 MB | 25.77% | OK |
| `b15 dynamic` | 37.92 MB | 100.00% | OK |
| `b15 fp16` | 19.00 MB | 50.10% | OK |
| `b15 int8` | 9.60 MB | 25.33% | OK |

`b18` is not supported by the current parser because it uses a newer header format.

See [docs/compression_report.md](docs/compression_report.md).

## 中文

### 这个工具做什么

- 把 KataGo 原始网络文件转换成动态尺寸 ONNX。
- 把 ONNX 模型压缩成 FP16 或 INT8 dynamic PTQ。
- 用 ONNX Runtime 检查模型能否加载和推理。

这些模型用于 [Cute-Go](https://github.com/YH7916/Cute-Go) 的端侧 AI 推理。

### 安装依赖

```powershell
pip install -r requirements.txt
```

`convert_dynamic.py` 还需要 PyTorch。我的默认 Python 没装 PyTorch，所以转换时使用已有的 `d2l` conda 环境。

### 从原始模型转换

```powershell
D:\Dev\Environment\Scoop\apps\miniconda3\current\envs\d2l\python.exe .\convert_dynamic.py `
  --model .\models\raw\kata1-b6c96-s175395328-d26788732.txt.gz `
  --model-config .\models\model.config.json `
  --output .\models\raw\kata1-b6c96.dynamic.onnx
```

### 压缩模型

同时生成 FP16 和 INT8：

```powershell
python .\quantize.py `
  --input .\models\raw\kata1-b6c96.dynamic.onnx `
  --mode all `
  --per-channel
```

### 验证模型

```powershell
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.onnx
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.fp16.onnx
python .\verify_onnx.py --model .\models\raw\kata1-b6c96.dynamic.int8.onnx
```

### 当前结果

| 模型 | 大小 | 压缩比例 | 加载测试 |
|---|---:|---:|---|
| `b6 dynamic` | 3.95 MB | 100.00% | OK |
| `b6 fp16` | 2.00 MB | 50.62% | OK |
| `b6 int8` | 1.05 MB | 26.63% | OK |
| `b10 dynamic` | 11.45 MB | 100.00% | OK |
| `b10 fp16` | 5.76 MB | 50.27% | OK |
| `b10 int8` | 2.95 MB | 25.77% | OK |
| `b15 dynamic` | 37.92 MB | 100.00% | OK |
| `b15 fp16` | 19.00 MB | 50.10% | OK |
| `b15 int8` | 9.60 MB | 25.33% | OK |

`b18` 使用新版 header，当前 parser 暂不支持。

详情见 [docs/compression_report.md](docs/compression_report.md)。
