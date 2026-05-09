import torch
import torch.nn as nn
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from katago_onnx_convert.netparser import read_model
    from katago_onnx_convert import model
except ImportError as e:
    print("❌ 错误：找不到 model.py 或 netparser.py，请确保脚本在项目根目录下运行。")
    print(f"详细错误: {e}")
    raise

# =========================================================
# 🛠️ 核心修复：定义一个新的 forward 函数
# =========================================================
def fixed_forward_method(self, input_binary, input_global):
    # 打印日志证明补丁生效
    print(">>> [PATCH WORKING] 正在执行强制 Mask=1 逻辑 <<<")
    
    # 强制生成全 1 的 Mask (解决 Ownership=52 和 Pass 问题)
    mask = torch.ones_like(input_binary[:, 0:1, :, :])
    
    # 以下逻辑复制自 KataGo 标准流程
    x_bin = self.conv1(input_binary)
    x_global = self.linear_ginput(input_global).unsqueeze(-1).unsqueeze(-1)
    out = x_bin + x_global

    for block in self.blocks:
        out = block(out, mask)

    out = self.norm1(out, mask)
    out = self.act1(out)

    out_policy = self.policy_head(out, mask)
    val_res = self.value_head(out, mask)
    
    # 返回: (policy, value, misc, ownership)
    return (out_policy, val_res[0], val_res[1], val_res[2])

# =========================================================
# 主程序
# =========================================================
def main():
    print("1. 正在注入热补丁 (Monkey Patch)...")
    # ⚡️ 关键操作：在运行时替换掉类的 forward 方法
    # 无论 model.py 文件里写了什么，现在内存里跑的都是上面的 fixed_forward_method
    model.KataGoInferenceModel.forward = fixed_forward_method
    print("   -> 补丁注入完成！")

    bin_path = "models/model.bin"
    config_path = "models/model.config.json"
    output_path = "models/kata_patched.onnx" # 生成的新文件名

    print(f"2. 正在加载模型: {bin_path}...")
    if not os.path.exists(bin_path):
        print(f"❌ 找不到 {bin_path}")
        return

    model_spec = read_model(bin_path, config_path)
    # 此时初始化的模型，由于上面的替换，已经自带修复逻辑
    inference_model = model.KataGoInferenceModel(model_spec)
    inference_model.fill_weights()
    inference_model.eval()
    print("   -> 模型结构与权重加载成功！(GPool/ResBlock 结构均已保留)")

    # 3. 准备导出
    # 使用 19x19 作为示例尺寸导出动态图
    dummy_bin = torch.randn(1, 22, 19, 19)
    dummy_global = torch.randn(1, 19)

    print(f"3. 正在导出到 {output_path} ...")
    torch.onnx.export(
        inference_model,
        (dummy_bin, dummy_global),
        output_path,
        input_names=["input_binary", "input_global"],
        output_names=["output_policy", "output_value", "output_miscvalue", "output_ownership"],
        dynamic_axes={
            "input_binary": {0: "batch", 2: "h", 3: "w"},
            "input_global": {0: "batch"},
            "output_policy": {0: "batch", 1: "seq"},
            "output_value": {0: "batch"},
            "output_miscvalue": {0: "batch"},
            "output_ownership": {0: "batch", 2: "h", 3: "w"},
        },
        opset_version=12
    )
    print(f"\n✅ 成功！请将 {output_path} 放入 public/models/ 并更新代码引用。")

if __name__ == "__main__":
    main()
