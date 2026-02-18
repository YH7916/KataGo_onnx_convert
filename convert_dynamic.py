import argparse
import torch
import torch.nn as nn
import torch.onnx
import os
import sys

# 引入你的模型文件
import modelbasis 
import model
from netparser import read_model

# ==========================================
# 1. 定义修复后的 Forward 函数
# ==========================================

def fixed_gpool_cell_forward(self, x, mask):
    out0 = self.norm1(x, mask)
    out0 = self.act1(out0)
    out1 = self.conv1_3x3(out0)
    out2 = self.conv2_3x3(out0)
    out2 = self.norm2(out2, mask)
    out2 = self.act2(out2)
    
    # [FIX] 原代码: out3 = self.gpool(out2, mask).squeeze()
    # 如果 batch=1，squeeze() 会把 batch 维干掉，导致动态轴错误
    # 我们改用 flatten(1)，把 (N, C, 1, 1) 展平为 (N, C)
    out_pool = self.gpool(out2, mask)
    out3 = out_pool.flatten(1) 
    
    # 此时 out3 是 (N, C)，Linear 接受 (N, C) 输出 (N, C_out)
    # 然后再 unsqueeze 回 (N, C_out, 1, 1) 用于广播相加
    out3 = self.linear(out3).unsqueeze(-1).unsqueeze(-1)
    
    out = out1 + out3
    return out

def fixed_policy_head_forward(self, x, mask):
    out_p = self.conv1_1x1(x)
    out_g = self.conv2_1x1(x)
    out_g = self.norm1(out_g, mask)
    out_g = self.act1(out_g)
    
    # [FIX] Replace squeeze() with flatten(1)
    out_pool_raw = self.gpool(out_g, mask)
    out_pool = out_pool_raw.flatten(1)
    
    # pass policy subhead output
    out_pass = self.linear_pass(out_pool)

    out_pool = self.linear(out_pool).unsqueeze(-1).unsqueeze(-1)
    out_p += out_pool
    # policy subhead output
    out_policy = self.conv3_1x1(out_p, mask)
    out_policy = out_policy - (1.0 - mask) * 5000.0

    out_policy = out_policy.flatten(start_dim=1)
    out_pass = out_pass.reshape((-1, 1))
    return torch.cat((out_policy, out_pass), -1)

def fixed_value_head_forward(self, x, mask):
    out_v1 = self.init_conv(x)
    out_v1 = self.norm1(out_v1, mask)
    out_v1 = self.act1(out_v1)
    
    # [FIX] Replace squeeze() with flatten(1)
    out_pooled_raw = self.vh_gpool(out_v1, mask)
    out_pooled = out_pooled_raw.flatten(1)
    
    out_pooled = self.linear_after_pool(out_pooled)
    out_v2 = self.act_after_pool(out_pooled)
    # value subhead output
    out_value = self.linear_valuehead(out_v2)
    # misc value subhead
    out_miscvalue = self.linear_miscvaluehead(out_v2)
    # ownership subhead output
    out_ownership = self.conv_ownership(out_v1)

    return out_value, out_miscvalue, out_ownership

# ==========================================
# 2. 应用 Monkey Patch (热补丁)
# ==========================================
print("正在应用动态尺寸导出补丁 (Replacing .squeeze() with .flatten(1))...")
modelbasis.KataGPoolCell.forward = fixed_gpool_cell_forward
modelbasis.PolicyHead.forward = fixed_policy_head_forward
modelbasis.ValueHead.forward = fixed_value_head_forward
print("补丁应用完成。")

# ==========================================
# 3. 主导出逻辑
# ==========================================
def main(args):
    print(f"读取模型配置: {args.model_config}")
    model_spec = read_model(args.model, args.model_config)
    
    print("构建模型...")
    inference_model = model.KataGoInferenceModel(model_spec)
    print("填充权重...")
    inference_model.fill_weights()
    inference_model.eval()

    # 准备 Dummy Input (Batch=1)
    # 注意：虽然这里用 19x19，但因为开了 dynamic_axes，ONNX 会知道尺寸是可变的
    dummy_input_binary = torch.randn(1, 22, 19, 19)
    # 确保 mask 通道不全为 0，防止除以 0 错误 (虽然 KataGo 有保护，但保险起见)
    dummy_input_binary[:, 0, :, :] = 1.0 
    
    dummy_input_global = torch.randn(1, 19)
    
    input_names = ["input_binary", "input_global"]
    output_names = ["output_policy", "output_value", "output_miscvalue", "output_ownership"]

    # 定义动态轴
    dynamic_axes = {
        "input_binary": {0: "batch_size", 2: "height", 3: "width"},
        "input_global": {0: "batch_size"},
        "output_policy": {0: "batch_size", 1: "seq_len"}, # seq_len = H*W + 1
        "output_value": {0: "batch_size"},
        "output_miscvalue": {0: "batch_size"},
        "output_ownership": {0: "batch_size", 2: "height", 3: "width"},
    }

    print(f"正在导出到 {args.output} ...")
    
    torch.onnx.export(
        inference_model,
        (dummy_input_binary, dummy_input_global),
        args.output,
        export_params=True,
        verbose=False,
        opset_version=12, # 推荐 11 或 12
        do_constant_folding=True,
        input_names=input_names,
        output_names=output_names,
        dynamic_axes=dynamic_axes
    )
    print("✅ 导出成功！")
    print(f"模型文件: {args.output}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert KataGo .bin to Dynamic ONNX (Patched).")
    parser.add_argument("--model", type=str, required=True, help="KataGo .bin file")
    parser.add_argument("--model-config", type=str, required=True, help="KataGo model.config.json")
    parser.add_argument("--output", type=str, default="kata_dynamic_patched.onnx", help="Output .onnx file")

    args = parser.parse_args()
    main(args)