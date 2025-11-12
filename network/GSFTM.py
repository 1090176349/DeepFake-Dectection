import torch
import torch.nn as nn
import torch.nn.functional as F
import math
import numpy as np
import matplotlib.pyplot as plt


class GSFTM(nn.Module):
    """Gabor空间-频域联合特征建模模块（Gabor Spatial-Frequency Transformation Module）"""

    def __init__(
            self,
            image_size=(224, 224),
            num_scales=5,
            num_orientations=8,
            ksize=31,
            gamma=0.5,
            psi=0,
            device=None,
            min_sigma=0.1,
            # 新增：高频特征权重参数（与G2DMNet对接）
            high_freq_weight=0.8  # 新增参数，默认0.8
    ):
        super(GSFTM, self).__init__()
        self.device = device or torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.image_size = image_size  # (H, W)
        self.num_scales = num_scales  # 尺度数量s
        self.num_orientations = num_orientations  # 方向数量θ
        self.ksize = ksize  # 空间Gabor核大小
        self.gamma = gamma  # 椭圆率
        self.psi = psi  # 相位偏移
        self.min_sigma = min_sigma  # 防止sigma过小
        self.eps = 1e-10  # 增加数值稳定性
        self.high_freq_weight = high_freq_weight  # 保存高频权重参数

        # 计算总滤波器数量
        self.total_filters = num_scales * num_orientations

        # 1. 初始化空间Gabor滤波器组
        self.spatial_gabor_filters = self._create_spatial_gabor_filters()
        # 空间特征融合1x1卷积 (num_scales*num_orientations -> C_s)
        self.spatial_conv = nn.Conv2d(
            in_channels=self.total_filters,  # 输入通道数为滤波器总数
            out_channels=64,  # C_s可根据需求调整
            kernel_size=1
        ).to(self.device)

        # 2. 初始化频域Gabor滤波器组
        self.freq_gabor_filters = self._create_freq_gabor_filters()
        # 频域特征融合投影 (2*num_scales*num_orientations -> C_f)
        self.freq_proj = nn.Conv2d(
            in_channels=2 * self.total_filters,
            out_channels=64,  # C_f与C_s保持一致以便融合
            kernel_size=1
        ).to(self.device)

        # 3. 跨域引导机制组件
        self.sobel_x = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False).to(self.device)
        self.sobel_y = nn.Conv2d(1, 1, kernel_size=3, padding=1, bias=False).to(self.device)
        self._init_sobel_kernels()  # 初始化Sobel算子

        # 4. 最终融合1x1卷积 (C_s + C_f -> C_fusion)
        self.fusion_conv = nn.Conv2d(
            in_channels=64 + 64,
            out_channels=128,  # 融合特征通道数
            kernel_size=1
        ).to(self.device)

    def _create_spatial_gabor_filters(self):
        """创建空间域Gabor滤波器组"""
        filters = []
        for s in range(self.num_scales):
            # 尺度相关参数：波长λ随尺度增大
            lambd = torch.tensor(4 + 2 * s, device=self.device)
            sigma = lambd / 3.14  # 高斯标准差与波长关联

            # 计算步长，使得不包含终点np.pi
            step = np.pi / self.num_orientations
            thetas = torch.arange(0, np.pi, step, device=self.device)

            for theta in thetas:
                # 生成单个Gabor核
                kernel = self._spatial_gabor_kernel(ksize=self.ksize, sigma=sigma, theta=theta, lambd=lambd)
                filters.append(kernel.unsqueeze(0).unsqueeze(0))  # 增加通道维度 (1,1,H,W)
        return torch.cat(filters, dim=0).to(self.device)  # 输出形状: (S*θ, 1, H, W)

    def _spatial_gabor_kernel(self, ksize, sigma, theta, lambd):
        """生成单个空间域Gabor核"""
        # 创建坐标网格
        x = torch.arange(ksize, device=self.device) - ksize // 2
        y = torch.arange(ksize, device=self.device) - ksize // 2
        x, y = torch.meshgrid(x, y, indexing='ij')

        # 旋转坐标
        x_theta = x * torch.cos(theta) + y * torch.sin(theta)
        y_theta = -x * torch.sin(theta) + y * torch.cos(theta)

        # Gabor核公式
        gabor = torch.exp(-(x_theta **2 + self.gamma** 2 * y_theta **2) / (2 * sigma** 2)) \
                * torch.cos(2 * math.pi * x_theta / lambd + self.psi)

        # 归一化
        gabor = gabor - gabor.mean()
        gabor = gabor / torch.norm(gabor)
        return gabor

    def _create_freq_gabor_filters(self):
        """创建频域Gabor滤波器组（添加数值稳定性措施）"""
        H, W = self.image_size
        u = torch.fft.fftfreq(W, device=self.device)
        v = torch.fft.fftfreq(H, device=self.device)
        U, V = torch.meshgrid(u, v, indexing='xy')

        filters = []
        for s in range(self.num_scales):
            lambd = torch.tensor(4 + 2 * s, device=self.device)
            # 限制最小sigma值防止数值不稳定
            sigma = max(lambd / 3.14, self.min_sigma)

            step = np.pi / self.num_orientations
            thetas = torch.arange(0, np.pi, step, device=self.device)

            for theta in thetas:
                U_rot = U * torch.cos(theta) + V * torch.sin(theta)
                V_rot = -U * torch.sin(theta) + V * torch.cos(theta)

                # 添加安全限制防止指数爆炸
                exponent = -0.5 * ((U_rot / (sigma / 2 + self.eps)) **2 + (V_rot / (sigma / 2 + self.eps))** 2)
                exponent = torch.clamp(exponent, min=-50, max=50)  # 防止exp溢出

                envelope = torch.exp(exponent)
                modulation = torch.exp(1j * 2 * torch.pi * (1.0 / (lambd + self.eps)) * U_rot)

                freq_kernel = envelope * modulation

                # 添加安全的归一化
                norm = torch.norm(freq_kernel) + self.eps
                freq_kernel = freq_kernel / norm

                filters.append(freq_kernel.unsqueeze(0).unsqueeze(0))

        return torch.cat(filters, dim=0).to(self.device)

    def _init_sobel_kernels(self):
        """初始化Sobel边缘检测算子"""
        sobel_x = torch.tensor([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=self.device, dtype=torch.float32)
        sobel_y = torch.tensor([[-1, -2, -1], [0, 0, 0], [1, 2, 1]], device=self.device, dtype=torch.float32)
        self.sobel_x.weight = nn.Parameter(sobel_x.unsqueeze(0).unsqueeze(0))
        self.sobel_y.weight = nn.Parameter(sobel_y.unsqueeze(0).unsqueeze(0))

    def _extract_spatial_features(self, x):
        """空间域特征提取：Gabor卷积 + 融合"""
        B, C, H, W = x.shape

        # 对每个通道应用Gabor滤波器，然后合并结果
        channel_features = []
        for c in range(C):
            # 单通道图像: (B,1,H,W)
            x_c = x[:, c:c + 1, :, :]
            # Gabor卷积: (B, S*θ, H, W)
            conv_feat = F.conv2d(x_c, self.spatial_gabor_filters, padding=self.ksize // 2)
            channel_features.append(conv_feat)

        # 合并所有通道的特征，在通道维度取平均
        spatial_feat = torch.stack(channel_features, dim=1).mean(dim=1)  # (B, total_filters, H, W)

        # 应用1x1卷积融合特征
        spatial_feat = self.spatial_conv(spatial_feat)  # (B, 64, H, W)
        return spatial_feat

    def _extract_freq_features(self, x):
        """频域特征提取：添加数值稳定性"""
        B, C, H, W = x.shape
        freq_feats = []
        for c in range(C):
            x_c = x[:, c:c + 1, :, :]
            x_fft = torch.fft.fftshift(torch.fft.fft2(x_c))

            scale_orient_feats = []
            for idx in range(self.total_filters):
                H_sθ = self.freq_gabor_filters[idx:idx + 1, :, :, :]
                filtered_fft = x_fft * H_sθ

                # 更安全的幅度谱计算
                amp = torch.abs(filtered_fft)
                amp = torch.log1p(amp)  # log(1 + |z|) 避免log(0)

                phase = torch.angle(filtered_fft)
                scale_orient_feats.append(amp)
                scale_orient_feats.append(phase)

            freq_feat_c = torch.cat(scale_orient_feats, dim=1)
            freq_feats.append(freq_feat_c)

        freq_feat = torch.stack(freq_feats, dim=1).mean(dim=1)
        freq_feat = self.freq_proj(freq_feat)
        return freq_feat

    def _cross_domain_guidance(self, spatial_feat, freq_feat, amp_spectra):
        """跨域引导机制：使用高频权重参数"""
        B, C_s, H, W = spatial_feat.shape
        B, C_f, _, _ = freq_feat.shape

        # 1. 空间→频域引导：边缘检测
        spatial_gray = spatial_feat.mean(dim=1, keepdim=True)
        edge_x = self.sobel_x(spatial_gray)
        edge_y = self.sobel_y(spatial_gray)

        # 添加安全限制防止梯度爆炸
        edge_x = torch.clamp(edge_x, -10, 10)
        edge_y = torch.clamp(edge_y, -10, 10)

        edge_map = torch.sqrt(edge_x **2 + edge_y** 2 + self.eps)  # 边缘幅度
        edge_map = F.interpolate(edge_map, size=(H, W), mode='bilinear', align_corners=True)
        edge_map = edge_map / (edge_map.max() + self.eps)  # 归一化

        E_spatial = edge_map.repeat(1, C_f, 1, 1)
        freq_feat_guided = freq_feat * E_spatial

        # 2. 频域→空间引导：高频能量（使用配置的高频权重）
        h_cut = H // 4
        w_cut = W // 4

        # 计算高频区域能量（仅保留高频部分）
        if amp_spectra[..., h_cut:-h_cut, w_cut:-w_cut].numel() > 0:
            # 应用高频权重：放大高频能量的影响
            high_freq_amp = self.high_freq_weight * amp_spectra[..., h_cut:-h_cut, w_cut:-w_cut].mean(dim=[1, 2, 3], keepdim=True)
        else:
            high_freq_amp = torch.zeros_like(amp_spectra[:, :1, :1, :1])

        M_freq = F.interpolate(high_freq_amp, size=(H, W), mode='bilinear', align_corners=True)
        M_freq = M_freq.repeat(1, C_s, 1, 1)
        spatial_feat_guided = spatial_feat * M_freq

        return spatial_feat_guided, freq_feat_guided

    def forward(self, x):
        """GSFTM前向传播：空间特征→频域特征→跨域引导→融合"""
        # 1. 提取空间域特征
        spatial_feat = self._extract_spatial_features(x)  # (B, C_s, H, W)

        # 2. 提取频域特征（同时保留幅度谱用于高频掩码）
        B, C, H, W = x.shape
        amp_spectra = []  # 用于计算高频能量掩码
        for c in range(C):
            x_c = x[:, c:c + 1, :, :]
            x_fft = torch.fft.fftshift(torch.fft.fft2(x_c))
            for idx in range(self.total_filters):
                H_sθ = self.freq_gabor_filters[idx:idx + 1, :, :, :]
                filtered_fft = x_fft * H_sθ
                amp_spectra.append(torch.abs(filtered_fft))
        amp_spectra = torch.cat(amp_spectra, dim=1)  # 用于高频掩码计算

        freq_feat = self._extract_freq_features(x)  # (B, C_f, H, W)

        # 3. 跨域引导（使用高频权重）
        spatial_guided, freq_guided = self._cross_domain_guidance(spatial_feat, freq_feat, amp_spectra)

        # 4. 特征融合
        fused_feat = torch.cat([spatial_guided, freq_guided], dim=1)  # (B, C_s+C_f, H, W)
        fused_feat = self.fusion_conv(fused_feat)  # (B, 128, H, W)

        return fused_feat


# 测试代码
if __name__ == '__main__':
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"使用设备: {device}")

    # 测试GSFTM模块（含高频权重参数）
    gsftm = GSFTM(
        image_size=(224, 224),
        num_scales=2,
        num_orientations=4,
        high_freq_weight=0.8  # 测试参数传递
    ).to(device)
    x = torch.randn(2, 3, 224, 224).to(device)  # (B, C, H, W)
    fused = gsftm(x)
    print(f"GSFTM输出形状: {fused.shape}")  # 应为 (2, 128, 224, 224)