import os
import random
import csv
from tqdm import tqdm


def get_image_paths():
    fake_dir = r"F:/STAR/dataSet/WildDeepfake/fake_train"
    real_dir = r"F:/STAR/dataSet/WildDeepfake/real_train"
    data = []
    # 遍历 fake 文件夹
    for root, dirs, files in tqdm(os.walk(fake_dir), desc="Processing fake images"):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(root, file)
                data.append(("0", path))
    # 遍历 real 文件夹
    for root, dirs, files in tqdm(os.walk(real_dir), desc="Processing real images"):
        for file in files:
            if file.endswith(('.jpg', '.png', '.jpeg')):
                path = os.path.join(root, file)
                data.append(("1", path))
    return data


def main():
    # 获取图像路径和标签
    data = get_image_paths()
    # 打乱数据
    random.shuffle(data)
    # 指定 CSV 文件的存储路径
    csv_file_path = r"/home/inspur/STAR/deepFakeImageResnet/data/wild/train.csv"
    # 检查目录是否存在，如果不存在则创建目录
    directory = os.path.dirname(csv_file_path)
    if not os.path.exists(directory):
        os.makedirs(directory)
    # 写入 CSV 文件
    with open(csv_file_path, 'w', newline='') as csvfile:
        writer = csv.writer(csvfile)
        writer.writerow(['label', 'path'])
        for label, path in data:
            writer.writerow([label, path])


if __name__ == "__main__":
    main()