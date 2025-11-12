import torch
import numpy as np
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
from .GSFTM import GSFTM
from .CSMIAM import MultiScaleCSMIAM
from .DECAM import DECAM


class G2DMNet(nn.Module):
    def __init__(self,
                 num_classes=2,
                 image_size=(224, 224),
                 pretrain=False,
                 use_gsftm=True,
                 use_csmiam=True,
                 use_decam=True,
                 # 新增：DECAM参数暴露，方便调参
                 decam_Tf=0.5,
                 decam_Tp=0.3,
                 decam_beta_init=1.0,
                 decam_high_freq_weight=0.6,
                 # 新增：GSFTM高频权重参数（解决当前错误）
                 gsftm_high_freq_weight=0.8):  # 新增参数
        super(G2DMNet, self).__init__()
        self.pretrain = pretrain
        self.use_gsftm = use_gsftm
        self.use_csmiam = use_csmiam
        self.use_decam = use_decam

        # 1. Gabor空间-频域联合特征建模模块（传递高频权重）
        self.gsftm = GSFTM(
            image_size=image_size,
            num_scales=3,
            num_orientations=6,
            ksize=21,
            high_freq_weight=gsftm_high_freq_weight  # 传递给GSFTM
        ) if use_gsftm else None

        # 2. 多尺度特征转换层（输入通道动态调整）
        in_channels = 128 if use_gsftm else 3
        self.scale_conv = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=1, stride=1, padding=0),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=2, groups=64, dilation=2),
            nn.Conv2d(64, 64, kernel_size=1),
            nn.ReLU(inplace=True)
        )

        # 3. 多尺度通道-空间互信息注意力模块
        self.csmiam = MultiScaleCSMIAM(
            in_channels=64,
            kernel_sizes=[1, 3, 5]
        ) if use_csmiam else None

        # 4. 特征融合卷积
        self.fusion_conv = nn.Conv2d(64, 128, kernel_size=1)

        # 5. 基础模型（EfficientNet-B0）
        self.base_model = efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)
        self.features = self.base_model.features
        self.avgpool = self.base_model.avgpool

        # 6. 通道投影层（适配EfficientNet输入）
        self.channel_proj = nn.Conv2d(128, 3, 1)

        # 7. 双熵协同不确定性注意力模块
        self.decam = None
        if use_decam and not pretrain:
            self.decam = DECAM(
                T_f=decam_Tf,
                T_p=decam_Tp,
                beta_init=decam_beta_init,
                high_freq_weight=decam_high_freq_weight
            )

        # 8. 辅助概率图生成器
        self.prob_head = None
        if use_decam:
            self.prob_head = nn.Sequential(
                nn.Conv2d(1280, 2, kernel_size=1),
                nn.Softmax(dim=1)
            )

        # 9. 分类头
        self.classifier = nn.Linear(1280, num_classes)

    def forward(self, x):
        original_x = x  # 保存原始输入

        # 阶段1：Gabor空间-频域特征提取
        if self.use_gsftm and self.gsftm is not None:
            gsftm_feat = self.gsftm(x)
        else:
            gsftm_feat = original_x

        # 阶段2：多尺度特征转换
        multi_scale_feat = self.scale_conv(gsftm_feat)

        # 阶段3：通道-空间互信息注意力
        if self.use_csmiam and self.csmiam is not None:
            att_feat = self.csmiam(multi_scale_feat)
        else:
            att_feat = multi_scale_feat

        # 阶段4：特征融合
        fused_feat = self.fusion_conv(att_feat)

        # 阶段5：基础模型特征提取
        base_input = self.channel_proj(fused_feat)
        base_feat = self.features(base_input)  # (B, 1280, 7, 7)

        # 阶段6：生成预测概率图（仅当DECAM启用时）
        prob_map = None
        if self.use_decam and self.prob_head is not None:
            prob_map = self.prob_head(base_feat)  # (B, 2, 7, 7)

        # 阶段7：DECAM注意力加权（仅正式训练且启用时）
        decam_feat = base_feat  # 默认使用基础特征
        if (not self.pretrain) and self.use_decam and self.decam is not None:
            assert prob_map is not None, "DECAM启用时，prob_map必须非空"
            decam_feat, _ = self.decam(base_feat, prob_map)

        # 阶段8：分类
        x = self.avgpool(decam_feat)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        return logits, decam_feat

    # 新增：用于提取特征和概率图的方法（供DECAM阈值计算使用）
    def extract_features(self, x):
        """
        提取计算DECAM阈值所需的特征图和概率图
        返回：logits, features, prob_map
        """
        original_x = x  # 保存原始输入

        # 阶段1：Gabor空间-频域特征提取
        if self.use_gsftm and self.gsftm is not None:
            gsftm_feat = self.gsftm(x)
        else:
            gsftm_feat = original_x

        # 阶段2：多尺度特征转换
        multi_scale_feat = self.scale_conv(gsftm_feat)

        # 阶段3：通道-空间互信息注意力
        if self.use_csmiam and self.csmiam is not None:
            att_feat = self.csmiam(multi_scale_feat)
        else:
            att_feat = multi_scale_feat

        # 阶段4：特征融合
        fused_feat = self.fusion_conv(att_feat)

        # 阶段5：基础模型特征提取
        base_input = self.channel_proj(fused_feat)
        base_feat = self.features(base_input)  # (B, 1280, 7, 7)

        # 阶段6：生成预测概率图（仅当DECAM启用时）
        prob_map = None
        if self.use_decam and self.prob_head is not None:
            prob_map = self.prob_head(base_feat)  # (B, 2, 7, 7)

        # 阶段7：分类头输出（用于保持接口一致性）
        x = self.avgpool(base_feat)
        x = torch.flatten(x, 1)
        logits = self.classifier(x)

        # 返回分类结果、特征图、概率图（与calculate_tf_tp的调用要求匹配）
        return logits, base_feat, prob_map
    