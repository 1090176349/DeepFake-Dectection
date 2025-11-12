import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm


class DECAM(nn.Module):
    """双熵协同不确定性注意力模块（含高频特征增强与鲁棒性优化）"""

    def __init__(self,
                 T_f=0.5,
                 T_p=0.3,
                 beta_init=0.5,  # 降低初始值，减少指数溢出风险
                 high_freq_weight=0.6,
                 center_ratio=0.6):  # 中心区域占比
        super(DECAM, self).__init__()
        self.T_f = T_f  # 特征熵阈值
        self.T_p = T_p  # 预测熵阈值
        self.beta = nn.Parameter(torch.tensor(beta_init))  # 可学习权重
        self.high_freq_weight = high_freq_weight  # 高频特征权重
        self.center_ratio = center_ratio  # 中心区域比例
        self.eps = 1e-6  # 增大保护值，提升稳定性
        self.max_exp_input = 5.0  # 限制指数函数输入，避免溢出
        self.beta_max = 10.0  # 限制beta最大值

    def _create_high_freq_mask(self, H, W, device):
        """生成高频掩码（强化图像细节特征）"""
        mask = torch.ones((H, W), device=device)
        cy, cx = H // 2, W // 2
        # 低频区域半径：随特征图尺寸动态调整
        r = min(cy, cx) // 4 if min(cy, cx) >= 4 else 1
        y, x = torch.meshgrid(torch.arange(H, device=device),
                              torch.arange(W, device=device),
                              indexing="xy")
        dist = torch.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        # 降低低频区域权重，突出高频特征
        mask[dist <= r] = 1.0 - self.high_freq_weight
        return mask.unsqueeze(0).unsqueeze(0)  # 适配(B,1,H,W)

    def calculate_feature_entropy(self, F):
        """计算特征熵（含高频增强，优化数值稳定性）"""
        B, C, H, W = F.shape
        device = F.device
        orig_dtype = F.dtype  # 保存原始数据类型

        # 检查是否为半精度且尺寸不是2的幂，如果是则转换为float32进行FFT计算
        need_conversion = False
        if orig_dtype == torch.float16:
            # 检查所有空间维度是否都是2的幂
            if not ((H & (H - 1)) == 0 and H != 0 and
                    (W & (W - 1)) == 0 and W != 0):
                # 需要转换为float32进行FFT计算
                F = F.to(torch.float32)
                need_conversion = True

        # 傅里叶变换提取高频特征（增加数值保护）
        F_fft = torch.fft.fft2(F)
        F_fft_shifted = torch.fft.fftshift(F_fft)

        # 裁剪极端频谱值，避免变换后数值溢出
        mag = torch.abs(F_fft_shifted)
        mean_mag = torch.mean(mag)
        std_mag = torch.std(mag)
        clip_threshold = mean_mag + 5 * std_mag
        F_fft_shifted = torch.where(
            mag > clip_threshold,
            (clip_threshold) * torch.exp(1j * torch.angle(F_fft_shifted)),
            F_fft_shifted
        )

        # 应用高频掩码
        high_freq_mask = self._create_high_freq_mask(H, W, device)
        F_fft_high = F_fft_shifted * high_freq_mask

        # 逆傅里叶变换并限制范围
        F_high = torch.fft.ifftshift(F_fft_high)
        F_high = torch.fft.ifft2(F_high).real
        F_high = torch.clamp(F_high, min=-1e3, max=1e3)  # 防止极端值

        # 转回原始数据类型（如果之前进行了转换）
        if need_conversion:
            F = F.to(orig_dtype)
            F_high = F_high.to(orig_dtype)

        # 特征融合与归一化（关键稳定步骤）
        F_fused = (F * (1 - self.high_freq_weight)) + (F_high * self.high_freq_weight)
        F_fused = F_fused / (torch.norm(F_fused, dim=1, keepdim=True) + self.eps)  # L2归一化

        # 计算特征熵（避免log(0)）
        F_sq = F_fused ** 2
        F_norm_sq = torch.sum(F_sq, dim=1, keepdim=True)
        p_f = F_sq / (F_norm_sq + self.eps)
        p_f = torch.clamp(p_f, min=self.eps, max=1 - self.eps)  # 确保p_f在(0,1)区间
        return -torch.sum(p_f * torch.log(p_f), dim=1)

    def calculate_prediction_entropy(self, P):
        """计算预测熵（增强数值稳定性）"""
        P_clamped = torch.clamp(P, min=self.eps, max=1 - self.eps)  # 防止P为0或1
        return -torch.sum(P_clamped * torch.log(P_clamped), dim=1)

    def forward(self, F, P):
        """前向传播（应用双熵注意力加权）"""
        B, C, H, W = F.shape
        device = F.device

        # 1. 计算特征熵和预测熵
        H_f = self.calculate_feature_entropy(F)  # (B, H, W)
        H_p = self.calculate_prediction_entropy(P)  # (B, H, W)

        # 2. 中心区域先验（聚焦人脸核心区域）
        # center_size = int(min(H, W) * self.center_ratio)
        # start_h = max(0, (H - center_size) // 2)
        # end_h = start_h + center_size
        # start_w = max(0, (W - center_size) // 2)
        # end_w = start_w + center_size
        # center_mask = torch.zeros(B, H, W, device=device)
        # center_mask[:, start_h:end_h, start_w:end_w] = 1.0  # 中心区域标记

        # 3. 协同不确定性筛选（双阈值过滤）
        # mask = (H_f >= self.T_f) & (H_p >= self.T_p) & (center_mask > 0)
        mask = (H_f >= self.T_f) & (H_p >= self.T_p)

        # 4. 生成注意力权重（限制指数输入）
        U = torch.sqrt(H_f * H_p + self.eps) * mask.float()
        max_U = torch.max(U.view(B, -1), dim=1, keepdim=True)[0].view(B, 1, 1)
        normalized_U = U / (max_U + self.eps)
        normalized_U = torch.clamp(normalized_U, max=self.max_exp_input)  # 限制指数输入

        # 限制beta值，避免权重过大
        beta_clamped = torch.clamp(self.beta, max=self.beta_max)
        A = torch.exp((beta_clamped * normalized_U).unsqueeze(1))  # (B,1,H,W)

        # 5. 特征加权
        return F * A, A.squeeze(1)


# --------------------------
# 配套工具函数（阈值计算）
# --------------------------
def filter_outliers(arr, upper_percentile=99):
    """过滤极端高值，增强阈值计算稳健性"""
    if not arr:
        return arr
    threshold = np.percentile(arr, upper_percentile)
    return [x for x in arr if x <= threshold]


# calculate_tf_tp 函数
def calculate_tf_tp(model, train_dataset, sample_ratio=0.1, device='cuda', percentile=90, focus_face_core=False):
    """
    计算DECAM模块的特征熵和预测熵阈值，支持聚焦面部核心区域

    Args:
        model: 预训练模型
        train_dataset: 训练数据集
        sample_ratio: 采样比例
        device: 计算设备
        percentile: 分位数
        focus_face_core: 是否仅使用面部核心区域计算阈值（新增参数）
    Returns:
        T_f: 特征熵阈值
        T_p: 预测熵阈值
    """
    model.eval()
    # 仅采样真实样本计算阈值
    real_indices = [i for i, sample in enumerate(train_dataset.samples) if sample['label'] == 0]
    if not real_indices:
        raise ValueError("训练集中没有真实样本用于计算DECAM阈值")

    # 随机采样
    sample_size = max(100, int(len(real_indices) * sample_ratio))
    sample_indices = np.random.choice(real_indices, size=sample_size, replace=False)

    Hf_list = []
    Hp_list = []

    with torch.no_grad():
        for idx in tqdm(sample_indices, desc="计算DECAM阈值"):
            image, _ = train_dataset[idx]
            image = image.unsqueeze(0).to(device)

            # 获取特征图和概率图
            _, features, prob_map = model.extract_features(image)  # 模型有此方法返回特征和概率图

            # 计算特征熵
            feat_softmax = F.softmax(features, dim=1)
            feat_logsoftmax = F.log_softmax(features, dim=1)
            H_f = -torch.sum(feat_softmax * feat_logsoftmax, dim=1).cpu().numpy()  # (1, H, W)

            # 计算预测熵
            prob_softmax = F.softmax(prob_map, dim=1)
            prob_logsoftmax = F.log_softmax(prob_map, dim=1)
            H_p = -torch.sum(prob_softmax * prob_logsoftmax, dim=1).cpu().numpy()  # (1, H, W)

            # 如果聚焦面部核心区域，只保留中心区域的熵值
            if focus_face_core:
                h, w = H_f.shape[1], H_f.shape[2]
                center_h, center_w = h // 2, w // 2
                region_size_h = int(h * 0.7 // 2)  # 70%核心区域
                region_size_w = int(w * 0.7 // 2)

                # 提取中心区域
                H_f_core = H_f[:,
                           center_h - region_size_h: center_h + region_size_h,
                           center_w - region_size_w: center_w + region_size_w]
                H_p_core = H_p[:,
                           center_h - region_size_h: center_h + region_size_h,
                           center_w - region_size_w: center_w + region_size_w]

                Hf_list.extend(H_f_core.flatten())
                Hp_list.extend(H_p_core.flatten())
            else:
                Hf_list.extend(H_f.flatten())
                Hp_list.extend(H_p.flatten())

    # 计算指定分位数作为阈值
    T_f = np.percentile(Hf_list, percentile)
    T_p = np.percentile(Hp_list, percentile)

    return T_f, T_p
