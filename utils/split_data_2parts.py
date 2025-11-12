import os  # 用于文件和目录操作
import pandas as pd  # 用于生成CSV文件
from tqdm import tqdm  # 用于显示进度条

# 定义输出CSV的保存路径
output_path = r"/home/inspur/STAR/deepFakeImage/data/HFFD_256"

# 确保保存路径存在
os.makedirs(output_path, exist_ok=True)

# 定义函数生成CSV文件
def generate_csv(data_type, folder_path):
    """
    生成指定数据集的CSV文件
    :param data_type: 数据集类型（如'test', 'train', 'valid'）
    :param folder_path: 对应数据集的文件夹路径
    """
    # 用于存储图片路径和标签
    data = []

    # 遍历'real'文件夹
    real_folder = os.path.join(folder_path, "real")
    if os.path.exists(real_folder):
        real_files = [f for f in os.listdir(real_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for file_name in tqdm(real_files, desc=f"Processing real in {data_type}", unit="file"):
            data.append({
                "label": 1,  # real标签为1
                "path": os.path.join(real_folder, file_name)  # 拼接图片路径
            })

    # 遍历'fake'文件夹
    fake_folder = os.path.join(folder_path, "fake")
    if os.path.exists(fake_folder):
        fake_files = [f for f in os.listdir(fake_folder) if f.endswith(('.png', '.jpg', '.jpeg'))]
        for file_name in tqdm(fake_files, desc=f"Processing fake in {data_type}", unit="file"):
            data.append({
                "label": 0,  # fake标签为0
                "path": os.path.join(fake_folder, file_name)  # 拼接图片路径
            })

    # 将数据转换为DataFrame
    df = pd.DataFrame(data)

    # 打乱数据顺序
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # 保存为CSV文件
    csv_file_path = os.path.join(output_path, f"{data_type}.csv")
    df.to_csv(csv_file_path, index=False)  # 不保存索引
    print(f"{data_type}.csv 文件已保存到 {csv_file_path}")

if __name__ == '__main__':
    # 定义数据集的路径
    data_paths = {
        "test": r"/home/inspur/STAR/deepFakeImage/data/HFFD_256/test",
        "train": r"/home/inspur/STAR/deepFakeImage/data/HFFD_256/train",
        #"valid": r"/home/inspur/STAR/deepFakeImage/data/real-vs-fake/valid"
    }

    # 遍历每个数据集生成对应的CSV文件
    for data_type, folder_path in data_paths.items():
        generate_csv(data_type, folder_path)
