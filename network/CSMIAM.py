import torch
import torch.nn as nn
import torch.nn.functional as F


class CSMIAM(nn.Module):
    """通道-空间互信息注意力模块（Channel-Spatial Mutual Information Attention Module）"""

    def __init__(self):
        super(CSMIAM, self).__init__()

    def forward(self, x):
        # 输入特征形状: (B, C, H, W)
        B, C, H, W = x.shape

        # 1. 计算通道统计量 c_k (每个通道的全局均值)
        c = torch.mean(x, dim=(2, 3), keepdim=True)  # 形状: (B, C, 1, 1)

        # 2. 计算空间统计量 s_ij (每个空间位置的跨通道均值)
        s = torch.mean(x, dim=1, keepdim=True)  # 形状: (B, 1, H, W)

        # 3. 计算互信息矩阵 M (用余弦相似度近似)
        # 归一化通道统计量和空间统计量
        c_norm = F.normalize(c, dim=1)  # 沿通道维度归一化
        s_norm = F.normalize(s, dim=1)  # 沿通道维度归一化

        # 计算余弦相似度: M_{k,i,j} = (c_k · s_ij) / (||c_k|| · ||s_ij||)
        # 通过广播机制实现 (B, C, 1, 1) 与 (B, 1, H, W) 的逐元素乘法
        M = c_norm * s_norm  # 形状: (B, C, H, W)

        # 4. 生成通道注意力权重 A_c
        # 对空间维度求和后进行Softmax
        channel_sum = torch.sum(M, dim=(2, 3))  # 形状: (B, C)
        A_c = F.softmax(channel_sum, dim=1).unsqueeze(2).unsqueeze(3)  # 形状: (B, C, 1, 1)

        # 5. 生成空间注意力权重 A_s
        # 对通道维度求和后进行Softmax（分两次指定维度以兼容旧PyTorch版本）
        spatial_sum = torch.sum(M, dim=1)  # 形状: (B, H, W)
        # 先对W维度softmax，再对H维度softmax
        A_s = F.softmax(F.softmax(spatial_sum, dim=2), dim=1).unsqueeze(1)  # 形状: (B, 1, H, W)

        # 6. 联合加权原始特征
        x_att = x * A_c * A_s  # 形状: (B, C, H, W)

        return x_att


class MultiScaleCSMIAM(nn.Module):
    """多尺度通道-空间互信息注意力模块"""

    def __init__(self, in_channels, kernel_sizes=[1, 3, 5]):
        super(MultiScaleCSMIAM, self).__init__()
        self.kernel_sizes = kernel_sizes

        # 构建多尺度卷积分支
        self.scale_branches = nn.ModuleList()
        for k in kernel_sizes:
            # 每个分支包含: 卷积层 + CSMIAM模块
            branch = nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    in_channels,
                    kernel_size=k,
                    padding=k // 2,  # 保持空间尺寸不变
                    groups=in_channels  # 深度可分离卷积，减少参数
                ),
                CSMIAM()
            )
            self.scale_branches.append(branch)

        # 融合多尺度特征的1x1卷积
        self.fusion_conv = nn.Conv2d(
            in_channels * len(kernel_sizes),  # 拼接后的通道数
            in_channels,  # 输出通道数与输入保持一致
            kernel_size=1
        )

        # 残差连接的批归一化
        self.bn = nn.BatchNorm2d(in_channels)

    def forward(self, x):
        # 保存原始特征用于残差连接
        x_res = x

        # 多尺度分支特征提取
        scale_features = []
        for branch in self.scale_branches:
            feat = branch(x)
            scale_features.append(feat)

        # 拼接多尺度特征并融合
        fused = torch.cat(scale_features, dim=1)  # 沿通道维度拼接
        fused = self.fusion_conv(fused)  # 融合为原通道数

        # 残差连接 + 激活
        out = self.bn(fused + x_res)
        out = F.relu(out)

        return out


# 测试代码
if __name__ == '__main__':
    # 检查是否有可用的CUDA设备
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 模拟输入特征 (批次大小=2, 通道数=64, 特征图大小=32x32)
    x = torch.randn(2, 64, 32, 32).to(device)

    # 测试基础CSMIAM模块
    csmiam = CSMIAM().to(device)
    out1 = csmiam(x)
    print(f"CSMIAM输出形状: {out1.shape}")  # 应保持 (2, 64, 32, 32)

    # 测试多尺度CSMIAM模块
    multi_scale_csmiam = MultiScaleCSMIAM(in_channels=64).to(device)
    out2 = multi_scale_csmiam(x)
    print(f"多尺度CSMIAM输出形状: {out2.shape}")  # 应保持 (2, 64, 32, 32)
