import os
import csv
import random
from tqdm import tqdm  # 引入进度条库

# 设置随机种子以保证划分一致
random.seed(42)

def get_image_paths(folder_paths):
    """
    获取指定文件夹列表下的所有图片路径，带进度条。

    参数:
        folder_paths (list): 包含多个文件夹路径的列表。

    返回:
        list: 包含所有图片路径的列表。
    """
    image_extensions = {'.jpg', '.jpeg', '.png', '.bmp', '.tif', '.tiff'}
    image_paths = []
    for folder in tqdm(folder_paths, desc="Collecting image paths"):
        for root, _, files in os.walk(folder):
            for file in files:
                if os.path.splitext(file)[1].lower() in image_extensions:
                    image_paths.append(os.path.join(root, file))
    return image_paths

def split_folders(input_paths, label, train_ratio=0.8, val_ratio=0.1, test_ratio=0.1):
    """
    将多个路径下的图片按比例划分为 train, val, test，带进度条。

    参数:
        input_paths (list): 包含多个路径的列表，每个路径下存储文件夹
        label (int): 数据的标签（0 或 1）
        train_ratio (float): 训练集的比例
        val_ratio (float): 验证集的比例
        test_ratio (float): 测试集的比例

    返回:
        dict: 包含 'train', 'val', 'test' 划分的图片路径和标签
    """
    all_images = get_image_paths(input_paths)
    random.shuffle(all_images)

    # 计算每个集合的大小
    total_count = len(all_images)
    train_count = int(total_count * train_ratio)
    val_count = int(total_count * val_ratio)

    # 使用 tqdm 进行划分时的进度显示
    train_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[:train_count], desc="Splitting train data")
    ]
    val_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[train_count:train_count + val_count], desc="Splitting val data")
    ]
    test_data = [
        {'path': image, 'label': label}
        for image in tqdm(all_images[train_count + val_count:], desc="Splitting test data")
    ]

    return {'train': train_data, 'val': val_data, 'test': test_data}

def merge_splits(splits):
    """
    合并多个划分结果，生成完整的 train, val, test 划分。

    参数:
        splits (list): 每个划分结果的列表，每个元素是一个字典，包含 train, val, test

    返回:
        dict: 合并后的 train, val, test 数据
    """
    merged_data = {'train': [], 'val': [], 'test': []}
    for split in splits:
        for key in ['train', 'val', 'test']:
            merged_data[key].extend(split[key])
    return merged_data

def save_split_csvs(merged_data, output_dir):
    """
    将合并后的数据划分保存为 train.csv, val.csv, test.csv，带进度条。

    参数:
        merged_data (dict): 包含 train, val, test 的数据
        output_dir (str): 保存CSV文件的目录
    """
    # 打乱整个数据集
    all_data = merged_data['train'] + merged_data['val'] + merged_data['test']
    random.shuffle(all_data)

    # 按比例重新分配数据
    train_ratio = len(merged_data['train']) / len(all_data)
    val_ratio = len(merged_data['val']) / len(all_data)
    test_ratio = len(merged_data['test']) / len(all_data)

    train_count = int(len(all_data) * train_ratio)
    val_count = int(len(all_data) * val_ratio)

    shuffled_train_data = all_data[:train_count]
    shuffled_val_data = all_data[train_count:train_count + val_count]
    shuffled_test_data = all_data[train_count + val_count:]

    os.makedirs(output_dir, exist_ok=True)
    for split_name, data in zip(['train', 'val', 'test'], [shuffled_train_data, shuffled_val_data, shuffled_test_data]):
        output_path = os.path.join(output_dir, f'{split_name}.csv')
        with open(output_path, 'w', newline='', encoding='utf-8') as csvfile:
            writer = csv.DictWriter(csvfile, fieldnames=['label', 'path'])
            writer.writeheader()  # 写入表头
            writer.writerows(data)  # 写入数据
    print(f"数据已保存到 {output_dir} 文件夹中！")

if __name__ == '__main__':
    # Fake 数据路径
    fake_paths = [
        r"F:/STAR/dataSet/FaceForensics++/manipulated_sequences/Deepfakes/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/Face2Face/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/FaceSwap/c23/images_256",
        "F:/STAR/dataSet/FaceForensics++/manipulated_sequences/NeuralTextures/c23/images_256"
    ]
    # Real 数据路径
    real_path = [
        r"F:/STAR/dataSet/FaceForensics++/original_sequences/youtube/c23/images_256"
        ]

    # 输出目录
    output_dir = r"/home/inspur/STAR/deepFakeImageResnet/data/FaceShifter"

    print("Starting data split process...")

    # 划分 Fake 数据（标签为 0）
    fake_split = split_folders(fake_paths, label=0)

    # 划分 Real 数据（标签为 1）
    real_split = split_folders(real_path, label=1)

    # 合并 Fake 和 Real 数据
    merged_splits = merge_splits([fake_split, real_split])

    # 保存到 train.csv、val.csv、test.csv
    save_split_csvs(merged_splits, output_dir)

    print("Data split and CSV generation complete!")
