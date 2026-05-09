import torch
import torch.nn as nn

from .modelbasis import *
from .operations import NormMask, act


class KataGoInferenceModel(nn.Module):
    def __init__(self, conf):
        super(KataGoInferenceModel, self).__init__()
        self.conf = conf
        
        # 1. 自动推断主干通道数 (Trunk Channels)
        self.C = conf["initial_conv"]["weights"].shape[0]
        print(f"Auto-detected trunk channels (C): {self.C}")
        
        self.C_mid = self.C      
        self.C_regular = self.C  
        
        # 2. 自动检测块类型 (Regular vs GPool) & GPool 通道数
        self.block_kind = []
        detected_c_gpool = 32 # 默认值
        
        for i, b_conf in enumerate(conf["blocks"]):
            if "matmul1" in b_conf:
                print(f"Block {i} detected as GPool Block")
                self.block_kind.append([f"block{i}", "gpool"])
                if "weights" in b_conf["matmul1"]:
                    detected_c_gpool = b_conf["matmul1"]["weights"].shape[0]
            else:
                self.block_kind.append([f"block{i}", "regular"])

        self.C_gpool = detected_c_gpool
        print(f"Auto-detected GPool channels: {self.C_gpool}")

        # Head 通道数推断
        self.C_p = conf["policy_head"]["convp"]["weights"].shape[0]
        self.C_pg = conf["policy_head"]["convg"]["weights"].shape[0]
        self.C_v1 = conf["value_head"]["conv1"]["weights"].shape[0]
        self.C_v2 = conf["value_head"]["matmul1"]["weights"].shape[0]
        
        self.activation = "ReLU"
        self.normalization = "BN"
        try:
             if conf.get("config", {}).get("use_fixup", False): self.normalization = "FixUp"
             elif conf.get("use_fixup", False): self.normalization = "FixUp"
        except: pass

        # 构建网络层
        self.linear_ginput = nn.Linear(19, self.C, bias=False)
        self.conv1 = nn.Conv2d(22, self.C, 5, 1, 2, bias=False)

        self.blocks = nn.ModuleList()
        for block_conf in self.block_kind:
            if block_conf[1] == "regular":
                self.blocks += [ResBlock(self.C, self.activation, self.normalization)]
            elif block_conf[1] == "gpool":
                self.blocks += [
                    GpoolResBlock(
                        self.C,
                        self.C_gpool,
                        self.C_regular,
                        self.activation,
                        self.normalization,
                    )
                ]
            else:
                assert False

        self.norm1 = NormMask(self.C, self.normalization)
        self.act1 = act(self.activation)
        self.policy_head = PolicyHead(self.C, self.C_p, self.C_pg, self.activation, self.normalization)
        self.value_head = ValueHead(self.C, self.C_v1, self.C_v2, self.activation, self.normalization)

    def forward(self, input_binary, input_global):
        mask = input_binary[:, 0:1, :, :]

        x_bin = self.conv1(input_binary)
        x_global = self.linear_ginput(input_global).unsqueeze(-1).unsqueeze(-1)
        out = x_bin + x_global

        for block in self.blocks:
            out = block(out, mask)

        out = self.norm1(out, mask)
        out = self.act1(out)

        out_policy = self.policy_head(out, mask)
        (out_value, out_miscvalue, out_ownership) = self.value_head(out, mask)

        return (
            out_policy,
            out_value,
            out_miscvalue,
            out_ownership,
        )

    def fill_misc_weights(self, conv1_weight, linear_ginput_weight, norm1_weight):
        import torch.nn as nn
        # 1. Conv1
        self.conv1.weight.data = conv1_weight
        
        # 2. Rebuild Linear GInput (关键修复)
        w_g = linear_ginput_weight
        out_dim, in_dim = w_g.shape
        self.linear_ginput = nn.Linear(in_dim, out_dim, bias=False)
        self.linear_ginput.weight.data = w_g
        
        # 3. Norm1
        self.norm1._norm.beta.data = norm1_weight

    def fill_regular_block(self, block, block_dict):
        import torch
        w1 = block_dict["conv1"]["weights"]
        mid_channels = w1.shape[0]
        
        # Conv1 Setup
        if "beta" in block_dict["norm1"]:
             block.conv1_3x3.op.norm._norm.beta.data = block_dict["norm1"]["beta"]
        block.conv1_3x3.op.conv.weight.data = w1

        # Conv2 & Norm2 Setup
        norm_layer = block.conv2_3x3.op.norm._norm
        old_beta_shape = norm_layer.beta.shape
        is_4d = len(old_beta_shape) == 4
        current_channels = old_beta_shape[1] if is_4d else old_beta_shape[0]
        
        if current_channels != mid_channels:
            print(f"  - Fix: Resizing Norm2 from {current_channels} to {mid_channels} (4D={is_4d})")
            new_beta = torch.zeros(mid_channels)
            new_gamma = torch.ones(mid_channels)
            if is_4d:
                new_beta = new_beta.view(1, mid_channels, 1, 1)
                new_gamma = new_gamma.view(1, mid_channels, 1, 1)
            norm_layer.beta = torch.nn.Parameter(new_beta)
            norm_layer.gamma = torch.nn.Parameter(new_gamma)
            
        if "gamma" in block_dict["norm2"]:
            gamma_data = block_dict["norm2"]["gamma"]
            if is_4d: gamma_data = gamma_data.view(1, mid_channels, 1, 1)
            norm_layer.gamma.data = gamma_data

        if "beta" in block_dict["norm2"]:
            beta_data = block_dict["norm2"]["beta"]
            if is_4d: beta_data = beta_data.view(1, mid_channels, 1, 1)
            norm_layer.beta.data = beta_data

        w2 = block_dict["conv2"]["weights"]
        block.conv2_3x3.op.conv.weight.data = w2

    def fill_gpool_block(self, block, block_dict):
        import torch.nn as nn
        # === Pooling Path ===
        if "beta" in block_dict["norm1"]:
            block.pool.norm1._norm.beta.data = block_dict["norm1"]["beta"]
        block.pool.conv1_3x3.weight.data = block_dict["conv1"]["weights"]
        block.pool.conv2_3x3.weight.data = block_dict["conv2"]["weights"]
        if "beta" in block_dict["norm2"]:
            block.pool.norm2._norm.beta.data = block_dict["norm2"]["beta"]
            
        # Rebuild GPool Linear (关键修复)
        w_pool = block_dict["matmul1"]["weights"]
        b_pool = None
        if "matbias1" in block_dict and "weights" in block_dict["matbias1"]:
             b_pool = block_dict["matbias1"]["weights"]
        
        out_dim, in_dim = w_pool.shape
        block.pool.linear = nn.Linear(in_dim, out_dim, bias=(b_pool is not None))
        block.pool.linear.weight.data = w_pool
        if b_pool is not None:
            block.pool.linear.bias.data = b_pool
        
        # === Main Path ===
        if "gamma" in block_dict["norm3"]:
             block.conv1_3x3.op.norm._norm.gamma.data = block_dict["norm3"]["gamma"]
        else:
             block.conv1_3x3.op.norm._norm.gamma.data.fill_(1.0)
        if "beta" in block_dict["norm3"]:
             block.conv1_3x3.op.norm._norm.beta.data = block_dict["norm3"]["beta"]
        block.conv1_3x3.op.conv.weight.data = block_dict["conv3"]["weights"]

    def fill_policy_head(self, policy_dict):
        import torch.nn as nn
        
        self.policy_head.conv1_1x1.weight.data = policy_dict["convp"]["weights"]
        self.policy_head.conv2_1x1.weight.data = policy_dict["convg"]["weights"]
        self.policy_head.conv3_1x1.op.conv.weight.data = policy_dict["conv3"]["weights"]
        
        if "beta" in policy_dict["normg"]:
            self.policy_head.norm1._norm.beta.data = policy_dict["normg"]["beta"]
        if "beta" in policy_dict["norm2"]:
            self.policy_head.conv3_1x1.op.norm._norm.beta.data = policy_dict["norm2"]["beta"]

        # Rebuild Policy Linears (关键修复)
        w_pass = policy_dict["matmulpass"]["weights"]
        out_p, in_p = w_pass.shape
        self.policy_head.linear_pass = nn.Linear(in_p, out_p, bias=False)
        self.policy_head.linear_pass.weight.data = w_pass
        
        w_g = policy_dict["matmulg"]["weights"]
        out_g, in_g = w_g.shape
        self.policy_head.linear = nn.Linear(in_g, out_g, bias=False)
        self.policy_head.linear.weight.data = w_g

    def fill_value_head(self, value_dict):
        import torch.nn as nn
        
        self.value_head.init_conv.weight.data = value_dict["conv1"]["weights"]
        if "beta" in value_dict["norm1"]:
            self.value_head.norm1._norm.beta.data = value_dict["norm1"]["beta"]
            
        # Rebuild Value Linears (关键修复)
        w1 = value_dict["matmul1"]["weights"]
        b1 = value_dict["matbias1"]["weights"] if "weights" in value_dict["matbias1"] else None
        out_dim1, in_dim1 = w1.shape
        self.value_head.linear_after_pool = nn.Linear(in_dim1, out_dim1, bias=(b1 is not None))
        self.value_head.linear_after_pool.weight.data = w1
        if b1 is not None: self.value_head.linear_after_pool.bias.data = b1

        w2 = value_dict["matmul2"]["weights"]
        b2 = value_dict["matbias2"]["weights"] if "weights" in value_dict["matbias2"] else None
        out_dim2, in_dim2 = w2.shape
        self.value_head.linear_valuehead = nn.Linear(in_dim2, out_dim2, bias=(b2 is not None))
        self.value_head.linear_valuehead.weight.data = w2
        if b2 is not None: self.value_head.linear_valuehead.bias.data = b2
            
        w3 = value_dict["matmul3"]["weights"]
        b3 = value_dict["matbias3"]["weights"] if "weights" in value_dict["matbias3"] else None
        out_dim3, in_dim3 = w3.shape
        self.value_head.linear_miscvaluehead = nn.Linear(in_dim3, out_dim3, bias=(b3 is not None))
        self.value_head.linear_miscvaluehead.weight.data = w3
        if b3 is not None: self.value_head.linear_miscvaluehead.bias.data = b3

        self.value_head.conv_ownership.weight.data = value_dict["conv2"]["weights"]

    def fill_weights(self):
        print("Filling misc weights")
        self.fill_misc_weights(
            self.conf["initial_conv"]["weights"],
            self.conf["initial_matmul"]["weights"],
            self.conf["postprocess_norm"]["beta"],
        )
        for i, block_conf in enumerate(self.block_kind):
            print(f"Filling block {i} weights ({block_conf[1]})")
            if block_conf[1] == "regular":
                self.fill_regular_block(self.blocks[i], self.conf["blocks"][i])
            elif block_conf[1] == "gpool":
                self.fill_gpool_block(self.blocks[i], self.conf["blocks"][i])
            else:
                assert False
        print("Filling policy head weights")
        self.fill_policy_head(self.conf["policy_head"])
        print("Filling value head weights")
        self.fill_value_head(self.conf["value_head"])
