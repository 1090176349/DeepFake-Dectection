import torch
from torch.optim import AdamW
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss, TripletMarginLoss
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.tensorboard import SummaryWriter
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score
from tqdm import tqdm
import os
import gc
import numpy as np

# 导入自定义模块
from dataset.dataset import DeepFakeDataset, get_pretrain_loader, get_train_loader, get_valid_loader, get_test_loader
from network.G2DMNet import G2DMNet
from network.DECAM import DECAM, calculate_tf_tp
from utils.config import get_config


# TensorBoard日志记录器
def setup_logger(config, stage, suffix=""):
    log_name = f"{stage}_gsftm_{config['use_gsftm']}_csmiam_{config['use_csmiam']}"
    if stage == 'pretrain':
        dataset_tags = "_".join([os.path.basename(p) for p in config['pretrain_datasets'][:2]])
        log_name += f"_datasets_{dataset_tags}_ratio_{config['pretrain_real_ratio']}"
    if stage == 'train':
        log_name += f"_decam_{config['use_decam']}"
    if suffix:
        log_name += f"_{suffix}"

    log_path = os.path.join(config['log_dir'], log_name)
    os.makedirs(config['log_dir'], exist_ok=True)
    return SummaryWriter(log_dir=log_path)


# 通用模型评估函数
def evaluate_model(model, dataloader, device, desc="评估中"):
    """评估模型性能，支持通过desc参数自定义进度条描述"""
    model.eval()
    all_labels = []
    all_preds = []
    all_probs = []

    with torch.no_grad():
        # 使用tqdm包装数据加载器，显示评估进度
        for images, labels in tqdm(dataloader, desc=desc, unit="batch"):
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)

            all_labels.extend(labels.cpu().numpy())
            all_preds.extend(outputs.argmax(1).cpu().numpy())
            all_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    metrics = {
        'accuracy': accuracy_score(all_labels, all_preds),
        'f1': f1_score(all_labels, all_preds),
        'recall': recall_score(all_labels, all_preds)
    }

    # 避免单类别时AUC计算报错
    if len(set(all_labels)) > 1:
        metrics['auc'] = roc_auc_score(all_labels, all_probs)
    else:
        metrics['auc'] = 0.0

    return metrics, all_labels


# 对比损失计算（用于增强特征区分性）
def compute_contrast_loss(features, labels, margin=0.5):
    """
    计算三元组损失，增强真实与伪造特征的区分性
    修复：确保negative维度与anchor/positive一致
    """
    # 确保有足够的正负样本
    if len(torch.unique(labels)) < 2:
        return torch.tensor(0.0, device=features.device)
        
    triplet_loss = TripletMarginLoss(margin=margin)
    loss = 0.0
    count = 0
    
    # 处理4D特征张量 (B, C, H, W) -> 2D特征 (B, C)
    if features.dim() == 4:
        features = F.adaptive_avg_pool2d(features, (1, 1)).squeeze(-1).squeeze(-1)  # 输出形状: (B, C)
    
    # 构建三元组：anchor（真实）, positive（真实）, negative（伪造）
    real_indices = torch.where(labels == 0)[0]
    fake_indices = torch.where(labels == 1)[0]
    
    if len(real_indices) < 2 or len(fake_indices) < 1:
        return torch.tensor(0.0, device=features.device)
    
    # 随机选择部分三元组计算损失
    num_triplets = min(16, len(real_indices) // 2)
    for i in range(num_triplets):
        # 随机选择anchor和positive（同类别）
        anchor_idx, positive_idx = torch.randperm(len(real_indices))[:2]
        anchor_idx = real_indices[anchor_idx]
        positive_idx = real_indices[positive_idx]
        
        # 随机选择negative（不同类别）- 修复索引方式
        negative_idx = fake_indices[torch.randint(0, len(fake_indices), (1,))[0]]  # 注意这里加了[0]移除冗余维度
        
        # 提取三元组并确保维度一致
        anchor = features[anchor_idx].unsqueeze(0)  # (1, C)
        positive = features[positive_idx].unsqueeze(0)  # (1, C)
        negative = features[negative_idx].unsqueeze(0)  # (1, C)  # 修复后
        
        # 强制挤压冗余维度（双重保险）
        anchor = anchor.squeeze(1) if anchor.dim() == 3 else anchor
        positive = positive.squeeze(1) if positive.dim() == 3 else positive
        negative = negative.squeeze(1) if negative.dim() == 3 else negative
        
        # 再次检查维度
        if anchor.shape != positive.shape or anchor.shape != negative.shape:
            print(f"修复后仍维度不匹配: anchor={anchor.shape}, positive={positive.shape}, negative={negative.shape}")
            continue
            
        loss += triplet_loss(anchor, positive, negative)
        count += 1
    
    return loss / count if count > 0 else torch.tensor(0.0, device=features.device)
    

# 第一阶段：预训练
def pretrain_model(config, device):
    model = G2DMNet(
        num_classes=2,
        pretrain=True,
        use_gsftm=False,
        use_csmiam=False,
        use_decam=False,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    train_loader = get_pretrain_loader(
        root_paths=config['pretrain_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size'],
        real_ratio=config['pretrain_real_ratio'],
        hard_sample_ratio=config['hard_sample_ratio']
    )
    valid_loader = get_valid_loader(
        root_paths=config['val_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size']
    )

    # 损失函数和优化器
    criterion_cls = CrossEntropyLoss(weight=torch.tensor([1.0, 2.0], device=device))
    optimizer = AdamW(model.parameters(), lr=config['pretrain_lr'], weight_decay=1e-5)
    
    # 学习率调度器
    scheduler = None
    if config['lr_scheduler'] == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config['pretrain_epochs'], eta_min=1e-6)

    writer = setup_logger(config, stage='pretrain')
    os.makedirs(config['model_save_dir'], exist_ok=True)
    dataset_tags = "_".join([os.path.basename(p) for p in config['pretrain_datasets'][:2]])
    model_path = os.path.join(
        config['model_save_dir'],
        f"pretrained_{dataset_tags}_gsftm{'False'}_csmiam{'False'}_decam{'False'}_ratio{config['pretrain_real_ratio']}.pth"
    )
    best_val_auc = 0.0
    print(f"\n===== 开始预训练阶段（多数据集：{[os.path.basename(p) for p in config['pretrain_datasets']]}） =====")
    print(
        f"配置: 真实样本比例={config['pretrain_real_ratio']}, GSFTM={'False'}, "
        f"CSMIAM={'False'}, DECAM={'False'}, 对比损失权重={config['contrast_loss_weight']}"
    )

    for epoch in range(config['pretrain_epochs']):
        model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        train_labels = []
        train_preds = []

        # 训练过程进度条
        for images, labels in tqdm(
                train_loader,
                desc=f'预训练 Epoch [{epoch + 1}/{config["pretrain_epochs"]}]',
                unit='batch'
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs, features = model(images)  # (B, 2), (B, C)
            
            # 计算分类损失
            cls_loss = criterion_cls(outputs, labels)
            
            # 计算对比损失（增强特征区分性）
            contrast_loss = compute_contrast_loss(features, labels) if config['contrast_loss_weight'] > 0 else 0
            
            # 总损失
            loss = cls_loss + config['contrast_loss_weight'] * contrast_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            if config['contrast_loss_weight'] > 0:
                total_contrast_loss += contrast_loss.item()
                
            train_labels.extend(labels.cpu().numpy())
            train_preds.extend(outputs.argmax(1).cpu().numpy())

        # 学习率调度
        if scheduler is not None:
            scheduler.step()

        # 计算训练指标
        avg_loss = total_loss / len(train_loader)
        avg_cls_loss = total_cls_loss / len(train_loader)
        avg_contrast_loss = total_contrast_loss / len(train_loader) if config['contrast_loss_weight'] > 0 else 0
        train_acc = accuracy_score(train_labels, train_preds)
        real_ratio = sum(1 for l in train_labels if l == 0) / len(train_labels)

        # 验证过程添加进度条
        val_metrics, _ = evaluate_model(
            model,
            valid_loader,
            device,
            desc=f"预训练 Epoch [{epoch + 1}/{config['pretrain_epochs']}] 验证集评估"
        )

        # 打印当前epoch结果
        print(f"Epoch [{epoch + 1}/{config['pretrain_epochs']}]")
        print(f"  训练: 总损失={avg_loss:.4f}, 分类损失={avg_cls_loss:.4f}, "
              f"对比损失={avg_contrast_loss:.4f}, 准确率={train_acc:.4f}, 真实样本占比={real_ratio:.2f}")
        print(f"  验证: 准确率={val_metrics['accuracy']:.4f}, AUC={val_metrics['auc']:.4f}")

        # 写入TensorBoard日志
        writer.add_scalar('Loss/total', avg_loss, epoch)
        writer.add_scalar('Loss/classification', avg_cls_loss, epoch)
        if config['contrast_loss_weight'] > 0:
            writer.add_scalar('Loss/contrast', avg_contrast_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('RealRatio/train', real_ratio, epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('AUC/val', val_metrics['auc'], epoch)

        # 保存最佳模型
        if val_metrics['auc'] > best_val_auc:
            best_val_auc = val_metrics['auc']
            torch.save(model.state_dict(), model_path)
            print(f"  保存最佳预训练模型 (AUC={best_val_auc:.4f})")

    writer.close()
    print(f"===== 预训练阶段结束 =====")
    return model_path


# 第二阶段：计算DECAM阈值
def calculate_decam_thresholds(config, pretrained_model_path, device):
    print(f"\n===== 开始计算DECAM阈值 =====")

    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=False,
        use_csmiam=False,
        use_decam=True,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    model.load_state_dict(
        torch.load(pretrained_model_path, map_location=device),
        strict=False
    )

    train_dataset = DeepFakeDataset(
        root_paths=config['pretrain_datasets'],
        mode='train',
        split='train',
        resize_size=config['resize_size'],
        pretrain_mode=True,
        real_ratio=config['pretrain_real_ratio']
    )

    # 计算DECAM阈值
    T_f, T_p = calculate_tf_tp(
        model=model,
        train_dataset=train_dataset,
        sample_ratio=config['threshold_sample_ratio'],
        device=device,
        percentile=config['threshold_percentile'],
        focus_face_core=True  # 聚焦面部核心区域计算阈值
    )

    print(f"计算得到DECAM阈值: T_f={T_f:.4f}, T_p={T_p:.4f}")
    print(f"===== 阈值计算结束 =====")
    return T_f, T_p


# 第三阶段：正式训练
def train_model(config, pretrained_model_path, T_f, T_p, device):
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
        decam_Tf=T_f,
        decam_Tp=T_p,
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)

    # 关键修复：安全加载权重并过滤不匹配的参数
    pretrained_state = torch.load(pretrained_model_path, map_location=device, weights_only=True)
    model_state = model.state_dict()

    # 过滤形状不匹配的参数（主要是scale_conv层）
    filtered_state = {}
    for k, v in pretrained_state.items():
        # 跳过scale_conv层（预训练和当前模型的输入通道不同）
        if k.startswith('scale_conv.'):
            continue
        # 其他层只保留形状匹配的
        if k in model_state and model_state[k].shape == v.shape:
            filtered_state[k] = v

    # 更新模型参数
    model_state.update(filtered_state)
    model.load_state_dict(model_state)

    # 初始化DECAM模块（保持不变）
    if config['use_decam'] and hasattr(model, 'decam') and model.decam is not None:
        model.decam = DECAM(
            T_f=T_f,
            T_p=T_p,
            beta_init=1.0,
            high_freq_weight=config['decam_high_freq_weight'],
            center_ratio=config['decam_center_ratio']
        ).to(device)
        print(f"DECAM模块初始化完成（阈值: T_f={T_f:.4f}, T_p={T_p:.4f}, 核心区域比例={config['decam_center_ratio']}）")


    train_loader = get_train_loader(
        root_paths=config['train_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size'],
        hard_sample_ratio=config['hard_sample_ratio']
    )
    valid_loader = get_valid_loader(
        root_paths=config['val_datasets'],
        batch_size=config['batch_size'],
        resize_size=config['resize_size']
    )

    # 损失函数和优化器
    criterion_cls = CrossEntropyLoss(weight=torch.tensor([1.0, 2.0], device=device))
    optimizer = AdamW(model.parameters(), lr=config['train_lr'], weight_decay=1e-5)
    
    # 学习率调度器
    scheduler = None
    if config['lr_scheduler'] == 'cosine':
        scheduler = CosineAnnealingLR(optimizer, T_max=config['train_epochs'], eta_min=1e-7)

    writer = setup_logger(config, stage='train')
    os.makedirs(config['model_save_dir'], exist_ok=True)
    model_path = os.path.join(
        config['model_save_dir'],
        f"best_{os.path.basename(config['train_datasets'][0])}_gsftm{config['use_gsftm']}"
        f"_csmiam{config['use_csmiam']}_decam{config['use_decam']}.pth"
    )

    best_auc = 0.0
    print(f"\n===== 开始正式训练阶段（主数据集：{[os.path.basename(p) for p in config['train_datasets']]}） =====")
    print(f"配置: DECAM={config['use_decam']}, 学习率={config['train_lr']}, "
          f"对比损失权重={config['contrast_loss_weight']}")

    for epoch in range(config['train_epochs']):
        model.train()
        total_loss = 0.0
        total_cls_loss = 0.0
        total_contrast_loss = 0.0
        train_labels = []
        train_preds = []

        # 训练进度条
        for images, labels in tqdm(
                train_loader,
                desc=f'正式训练 Epoch [{epoch + 1}/{config["train_epochs"]}]',
                unit='batch'
        ):
            images, labels = images.to(device), labels.to(device)
            optimizer.zero_grad()

            outputs, features = model(images)  # (B, 2), (B, C)
            
            # 计算分类损失
            cls_loss = criterion_cls(outputs, labels)
            
            # 计算对比损失
            contrast_loss = compute_contrast_loss(features, labels) if config['contrast_loss_weight'] > 0 else 0
            
            # 总损失
            loss = cls_loss + config['contrast_loss_weight'] * contrast_loss
            
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            total_loss += loss.item()
            total_cls_loss += cls_loss.item()
            if config['contrast_loss_weight'] > 0:
                total_contrast_loss += contrast_loss.item()
                
            train_labels.extend(labels.cpu().numpy())
            train_preds.extend(outputs.argmax(1).cpu().numpy())

        # 学习率调度
        if scheduler is not None:
            scheduler.step()

        # 计算训练指标
        avg_loss = total_loss / len(train_loader)
        avg_cls_loss = total_cls_loss / len(train_loader)
        avg_contrast_loss = total_contrast_loss / len(train_loader) if config['contrast_loss_weight'] > 0 else 0
        train_acc = accuracy_score(train_labels, train_preds)
        train_recall = recall_score(train_labels, train_preds)

        # 验证评估（带进度条）
        val_metrics, _ = evaluate_model(
            model,
            valid_loader,
            device,
            desc=f"正式训练 Epoch [{epoch + 1}/{config['train_epochs']}] 验证集评估"
        )

        # 打印结果
        print(f"Epoch [{epoch + 1}/{config['train_epochs']}]")
        print(f"  训练: 总损失={avg_loss:.4f}, 分类损失={avg_cls_loss:.4f}, "
              f"对比损失={avg_contrast_loss:.4f}, 准确率={train_acc:.4f}, 召回率={train_recall:.4f}")
        print(f"  验证: 准确率={val_metrics['accuracy']:.4f}, AUC={val_metrics['auc']:.4f}, "
              f"F1={val_metrics['f1']:.4f}, 召回率={val_metrics['recall']:.4f}")

        # 写入日志
        writer.add_scalar('Loss/total', avg_loss, epoch)
        writer.add_scalar('Loss/classification', avg_cls_loss, epoch)
        if config['contrast_loss_weight'] > 0:
            writer.add_scalar('Loss/contrast', avg_contrast_loss, epoch)
        writer.add_scalar('Accuracy/train', train_acc, epoch)
        writer.add_scalar('Recall/train', train_recall, epoch)
        writer.add_scalar('Accuracy/val', val_metrics['accuracy'], epoch)
        writer.add_scalar('AUC/val', val_metrics['auc'], epoch)
        writer.add_scalar('F1/val', val_metrics['f1'], epoch)
        writer.add_scalar('Recall/val', val_metrics['recall'], epoch)

        # 保存最佳模型
        if val_metrics['auc'] > best_auc:
            best_auc = val_metrics['auc']
            torch.save(model.state_dict(), model_path)
            print(f"  保存最佳模型 (AUC={best_auc:.4f}, F1={val_metrics['f1']:.4f})")

            # 清理显存
            torch.cuda.empty_cache()
            gc.collect()

    writer.close()
    print(f"===== 正式训练阶段结束 =====")
    return model_path


# 模型评估函数（支持多个测试集）
def evaluate_trained_model(config, model_path, device):
    """在多个测试集上评估训练好的模型"""
    print(f"\n===== 开始模型评估 =====")
    
    # 加载模型
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
        gsftm_high_freq_weight=config['gsftm_high_freq_weight']
    ).to(device)
    
    model.load_state_dict(
        torch.load(model_path, map_location=device),
        strict=False
    )
    model.eval()
    
    # 对每个验证数据集进行评估
    all_metrics = {}
    for dataset_path in config['val_datasets']:
        dataset_name = os.path.basename(dataset_path)
        print(f"\n----- 评估数据集: {dataset_name} -----")
        
        test_loader = get_test_loader(
            root_paths=[dataset_path],
            batch_size=config['batch_size'],
            resize_size=config['resize_size']
        )
        
        metrics, _ = evaluate_model(
            model,
            test_loader,
            device,
            desc=f"评估 {dataset_name}"
        )
        
        all_metrics[dataset_name] = metrics
        
        # 打印评估结果
        print(f"Accuracy: {metrics['accuracy']:.4f}")
        print(f"AUC: {metrics['auc']:.4f}")
        print(f"Recall: {metrics['recall']:.4f}")
        print(f"F1 Score: {metrics['f1']:.4f}")
    
    print(f"\n===== 模型评估完成 =====")
    return all_metrics


# 训练单一数据集
def train_multiple_datasets(pretrain_datasets, train_datasets, val_datasets, save_name, device, contrast_loss_weight=0.3):
    config = get_config(
        pretrain_datasets=pretrain_datasets,
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        save_name=save_name,
        contrast_loss_weight=contrast_loss_weight
    )

    print(f"\n\n=====================================")
    print(f"训练标识：{config['save_name']}")
    print(f"预训练数据集：{[os.path.basename(p) for p in config['pretrain_datasets']]}")
    print(f"主训练数据集：{[os.path.basename(p) for p in config['train_datasets']]}")
    print(f"验证数据集：{[os.path.basename(p) for p in config['val_datasets']]}")
    print(f"=====================================")

    os.makedirs(config['model_save_dir'], exist_ok=True)
    os.makedirs(config['artifact_log_dir'], exist_ok=True)

    # # 执行三阶段训练流程
    pretrained_path = pretrain_model(config, device)

    T_f, T_p = 7.1436, 0.6930
    if config['use_decam']:
        T_f, T_p = calculate_decam_thresholds(config, pretrained_path, device)

    best_model_path = train_model(config, pretrained_path, T_f, T_p, device)
    # 训练完成后评估模型

    evaluate_trained_model(config, best_model_path, device)

    print(f"\n{config['save_name']} 训练流程完成!")


if __name__ == '__main__':
    # 设备配置
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 确保中文显示正常（如果需要）
    import matplotlib.pyplot as plt
    plt.rcParams["font.family"] = ["SimHei", "WenQuanYi Micro Hei", "Heiti TC"]

    # 数据集路径（根据实际情况修改）
    pretrain_datasets = [
        # "F:/STAR/dataSet/DataSets_image/Deepfakes",
        # "F:/STAR/dataSet/DataSets_image/Face2Face",
        # "F:/STAR/dataSet/DataSets_image/FaceSwap",
        # "F:/STAR/dataSet/DataSets_image/NeuralTextures",
        "F:/STAR/dataSet/DataSets_image/DFDC",
        "F:/STAR/dataSet/DataSets_image/DFDC_P",
        "F:/STAR/dataSet/DataSets_image/CDF",
    ]
    train_datasets = [
        "F:/STAR/dataSet/DataSets_image/Deepfakes",
        # "F:/STAR/dataSet/DataSets_image/Face2Face",
        # "F:/STAR/dataSet/DataSets_image/FaceSwap",
        # "F:/STAR/dataSet/DataSets_image/NeuralTextures"
    ]
    val_datasets = [
        "F:/STAR/dataSet/DataSets_image/Deepfakes",
        "F:/STAR/dataSet/DataSets_image/Face2Face",
        "F:/STAR/dataSet/DataSets_image/FaceSwap",
        "F:/STAR/dataSet/DataSets_image/NeuralTextures"
    ]

    # 启动训练
    train_multiple_datasets(
        pretrain_datasets=pretrain_datasets,
        train_datasets=train_datasets,
        val_datasets=val_datasets,
        save_name="Deepfakes_pretrain_multi",
        device=device,
        contrast_loss_weight=0.3
    )

    print("\n所有训练流程已完成!")
