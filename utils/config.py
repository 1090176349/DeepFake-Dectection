# config.py
"""训练配置参数文件，强化伪造共性特征学习与跨数据集泛化能力"""


def get_config(
        pretrain_datasets=None,
        train_datasets=None,
        val_datasets=None,
        save_name="Deepfakes",
        contrast_loss_weight=0.3
):
    """
    获取训练配置参数，优化跨数据集泛化能力，强化伪造共性特征学习
    """
    # 基础数据根目录
    base_data_root = r'F:/STAR/dataSet/DataSets_image'

    # 初始化默认路径
    if pretrain_datasets is None:
        pretrain_datasets = [
            f"{base_data_root}/Deepfakes",
            f"{base_data_root}/Face2Face",
            f"{base_data_root}/FaceSwap"
        ]
    if train_datasets is None:
        train_datasets = [f"{base_data_root}/Deepfakes"]
    if val_datasets is None:
        val_datasets = [
            f"{base_data_root}/Face2Face",
            f"{base_data_root}/FaceSwap",
            f"{base_data_root}/NeuralTextures"
        ]

    return {
        # 数据配置
        'pretrain_datasets': pretrain_datasets,
        'train_datasets': train_datasets,
        'val_datasets': val_datasets,
        'save_name': save_name,
        'resize_size': (224, 224),
        'pretrain_real_ratio': 0.7,
        'hard_sample_ratio': 0.3,

        # 模型配置
        'use_gsftm': True,
        'gsftm_high_freq_weight': 0.8,
        'use_csmiam': True,
        'use_decam': True,
        'decam_center_ratio': 0.7,
        'decam_high_freq_weight': 0.8,

        # 训练策略
        'batch_size': 16,
        'pretrain_epochs': 10,
        'train_epochs': 20,
        'pretrain_lr': 1.5e-4,
        'train_lr': 8e-6,
        'lr_scheduler': 'cosine',
        'contrast_loss_weight': contrast_loss_weight,
        'threshold_sample_ratio': 0.1,
        'threshold_percentile': 90,

        # 路径配置
        'model_save_dir': f'model/{save_name}',
        'log_dir': f'./logs/{save_name}',
        'artifact_log_dir': f'./artifact_logs/{save_name}'
    }
