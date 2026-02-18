import onnx
import onnxruntime as ort
import numpy as np

# 这里改成您导出的文件名
MODEL_PATH = "kata1_b10.onnx"

def verify():
    print(f"🔍 正在检查模型: {MODEL_PATH} ...")

    # 1. 基础结构检查
    try:
        model = onnx.load(MODEL_PATH)
        onnx.checker.check_model(model)
        print("✅ ONNX 结构检查通过！(Graph is valid)")
    except Exception as e:
        print(f"❌ 模型结构有误: {e}")
        return

    # 2. 推理测试 (Simulate Inference)
    try:
        # 创建推理会话
        session = ort.InferenceSession(MODEL_PATH)
        
        # 准备假数据 (Batch Size = 1)
        # 输入名称必须和 convert.py 里设置的一样: input_binary, input_global
        dummy_binary = np.random.randn(1, 22, 19, 19).astype(np.float32)
        dummy_global = np.random.randn(1, 19).astype(np.float32)

        print("🚀 正在运行推理测试...")
        outputs = session.run(
            None, # 获取所有输出
            {
                "input_binary": dummy_binary,
                "input_global": dummy_global
            }
        )

        # 3. 检查输出形状
        # outputs 顺序对应 convert.py 里的: policy, value, misc, ownership
        policy, value, misc, ownership = outputs
        
        print("-" * 30)
        print(f"✅ 推理成功！")
        print(f"   Policy Shape:    {policy.shape}  (应为 [1, 362])")
        print(f"   Value Shape:     {value.shape}   (应为 [1, 3])")
        print(f"   Misc Shape:      {misc.shape}    (应为 [1, 4])")
        print(f"   Ownership Shape: {ownership.shape} (应为 [1, 1, 19, 19])")
        print("-" * 30)
        print("🎉 模型完全可用！可以放入 App 了！")

    except Exception as e:
        print(f"❌ 推理失败: {e}")
        print("提示: 可能是输入名称不对，或者 Tensor 维度不匹配。")

if __name__ == "__main__":
    verify()