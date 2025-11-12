import os
import json
import torch
from sklearn.metrics import accuracy_score, roc_auc_score, f1_score, recall_score, confusion_matrix, \
    ConfusionMatrixDisplay
from dataset.dataset import get_test_loader  # 确保参数名与定义一致
from tqdm import tqdm
import matplotlib.pyplot as plt
from network.G2DMNet import G2DMNet
from utils.config import get_config


def evaluate(model, test_loader, device, dataset_name):
    """评估模型并保存结果（按数据集名称区分）"""
    model.eval()
    test_labels = []
    test_preds = []
    test_probs = []

    with torch.no_grad():
        # 处理空数据加载器的情况
        if len(test_loader) == 0:
            print(f"警告：测试数据集 {dataset_name} 无数据，跳过评估")
            return None

        for images, labels in tqdm(test_loader, desc=f'Testing {dataset_name}', unit='batch'):
            images, labels = images.to(device), labels.to(device)
            outputs, _ = model(images)
            test_labels.extend(labels.cpu().numpy())
            test_preds.extend(outputs.argmax(1).cpu().numpy())
            test_probs.extend(torch.softmax(outputs, dim=1)[:, 1].cpu().numpy())

    # 计算评估指标（处理单类别情况）
    try:
        auc = roc_auc_score(test_labels, test_probs) if len(set(test_labels)) > 1 else 0.0
        f1 = f1_score(test_labels, test_preds)
        acc = accuracy_score(test_labels, test_preds)
        recall = recall_score(test_labels, test_preds)
    except Exception as e:
        print(f"计算指标失败（{dataset_name}）：{str(e)}")
        return None

    # 打印结果
    print(f"\n===== 测试数据集 {dataset_name} 评估结果 =====")
    print(f"Accuracy: {acc:.4f}")
    print(f"AUC: {auc:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1 Score: {f1:.4f}")

    # 保存混淆矩阵
    os.makedirs('picture', exist_ok=True)
    try:
        cm = confusion_matrix(test_labels, test_preds)
        disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=['Real', 'Fake'])
        disp.plot(cmap=plt.cm.Blues)
        plt.title(f'Confusion Matrix - {dataset_name}')
        plt.savefig(f'picture/{dataset_name}_confusion_matrix.png', bbox_inches='tight')
        plt.close()
    except Exception as e:
        print(f"保存混淆矩阵失败（{dataset_name}）：{str(e)}")

    return {
        'dataset': dataset_name,
        'accuracy': acc,
        'auc': auc,
        'recall': recall,
        'f1': f1
    }


def evaluate_multiple_datasets(test_datasets, model_save_name, device, train_datasets):
    """评估多个测试数据集（新增train_datasets参数用于匹配模型路径）"""
    # 获取配置（保持与训练阶段一致的参数）
    config = get_config(
        pretrain_datasets=[],
        train_datasets=train_datasets,  # 传入训练数据集路径用于路径构建
        val_datasets=[],
        save_name=model_save_name
    )

    # 构建与训练阶段完全一致的模型路径
    # 核心修改：匹配train_model函数中保存的模型文件名格式
    train_dataset_basename = os.path.basename(train_datasets[0])  # 获取训练数据集的基础名称
    model_filename = (f"best_{train_dataset_basename}_gsftm{config['use_gsftm']}"
                      f"_csmiam{config['use_csmiam']}_decam{config['use_decam']}.pth")
    model_path = os.path.join(config['model_save_dir'], model_filename)
    batch_size = config['batch_size']
    resize_size = config['resize_size']

    print(f"\n=====================================")
    print(f"开始评估模型：{model_save_name}")
    print(f"模型加载路径：{model_path}")
    print(f"测试数据集列表：{[os.path.basename(p) for p in test_datasets]}")
    print(f"=====================================")

    # 检查模型文件是否存在
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在：{model_path}，请检查路径是否正确")

    # 初始化模型（与训练阶段配置一致）
    model = G2DMNet(
        num_classes=2,
        pretrain=False,
        use_gsftm=config['use_gsftm'],
        use_csmiam=config['use_csmiam'],
        use_decam=config['use_decam'],
    ).to(device)

    # 加载模型权重
    try:
        model.load_state_dict(torch.load(model_path, map_location=device,weights_only=True))
    except Exception as e:
        raise RuntimeError(f"加载模型权重失败：{str(e)}")
    model.eval()

    # 打印模型参数量
    param_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"模型可训练参数: {param_count:,}")

    # 逐个评估测试数据集
    all_results = []
    for test_path in test_datasets:
        if not os.path.exists(test_path):
            print(f"警告：测试数据集路径不存在 {test_path}，跳过")
            continue

        dataset_name = os.path.basename(test_path)
        # 统一参数名为root_paths（适配数据集加载函数）
        test_loader = get_test_loader(
            root_paths=[test_path],  # 用列表形式传入，匹配函数定义
            batch_size=batch_size,
            resize_size=resize_size
        )
        result = evaluate(model, test_loader, device, dataset_name)
        if result is not None:
            all_results.append(result)

    # 汇总并保存结果
    if all_results:
        print("\n===== 所有测试数据集汇总结果 =====")
        for res in all_results:
            print(f"{res['dataset']}: "
                  f"Acc={res['accuracy']:.4f}, "
                  f"AUC={res['auc']:.4f}, "
                  f"Recall={res['recall']:.4f}, "
                  f"F1={res['f1']:.4f}")

        # 保存结果到JSON文件
        os.makedirs('evaluation_results', exist_ok=True)
        with open(f"evaluation_results/{model_save_name}_results.json", 'w', encoding='utf-8') as f:
            json.dump(all_results, f, ensure_ascii=False, indent=2)
        print(f"\n评估结果已保存至：evaluation_results/{model_save_name}_results.json")
    else:
        print("\n警告：未获取任何有效评估结果")

    return all_results


if __name__ == '__main__':
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"使用设备: {device}")

    # 测试数据集路径（可根据实际情况修改）
    test_datasets = [
        # "F:/STAR/dataSet/DataSets_image/Deepfakes"
        # "F:/STAR/dataSet/DataSets_image/Face2Face",
        # "F:/STAR/dataSet/DataSets_image/FaceSwap",
        # "F:/STAR/dataSet/DataSets_image/NeuralTextures",
        "F:/STAR/dataSet/DataSets_image/CDF",
        # "F:/STAR/dataSet/DataSets_image/DFDC_P,
        # "F:/STAR/dataSet/DataSets_image/DFDC"
        # 可添加更多测试数据集
    ]

    # 关键修改：定义与训练阶段一致的训练数据集路径（用于匹配模型路径）
    train_datasets = [
        "F:/STAR/dataSet/DataSets_image/Deepfakes"
    ]

    # 模型保存名称（需与训练时的save_name一致）
    model_save_name = "Deepfakes_pretrain_multi"

    # 执行评估（传入训练数据集路径）
    try:
        evaluate_multiple_datasets(
            test_datasets=test_datasets,
            model_save_name=model_save_name,
            device=device,
            train_datasets=train_datasets  # 传入训练数据集路径用于构建模型路径
        )
        print("\n所有数据集评估完成!")
    except Exception as e:
        print(f"评估过程出错：{str(e)}")


