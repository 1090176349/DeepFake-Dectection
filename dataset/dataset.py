# dataset.py
import os
import random
import torch
import numpy as np
from PIL import Image, ImageFilter, ImageDraw
from torchvision import transforms
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import dlib
from functools import partial

from torchvision.transforms import functional as F


# 数据增强函数
def func_enhance_facial_regions(img, detector):
    """增强面部区域，突出真实人脸细节"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            x1 = max(0, face.left() - 20)
            y1 = max(0, face.top() - 20)
            x2 = min(img.width, face.right() + 20)
            y2 = min(img.height, face.bottom() + 20)

            face_region = img.crop((x1, y1, x2, y2))
            enhanced_face = face_region.filter(ImageFilter.SHARPEN)
            enhanced_face = F.adjust_contrast(enhanced_face, 1.2)
            img.paste(enhanced_face, (x1, y1, x2, y2))
        else:
            # 检测失败时增强中心区域
            h, w = img.height, img.width
            x1, y1 = max(0, w//4), max(0, h//4)
            x2, y2 = min(w, 3*w//4), min(h, 3*h//4)
            face_region = img.crop((x1, y1, x2, y2))
            face_region = face_region.filter(ImageFilter.SHARPEN)
            img.paste(face_region, (x1, y1, x2, y2))
    except Exception as e:
        pass  # 不中断程序，跳过增强
    return img


def func_enhance_edges(img):
    """增强边缘特征，突出真实人脸轮廓"""
    edges = img.filter(ImageFilter.FIND_EDGES).convert('L')
    edges = edges.convert('RGB')
    return Image.blend(img, edges, alpha=0.15)


def func_enhance_real_texture(img, detector, predictor):
    """增强真实人脸的自然纹理（皮肤、虹膜等）"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            # 增强脸颊皮肤纹理
            cheek_left = landmarks[1:4] + landmarks[31:34]
            cheek_right = landmarks[13:16] + landmarks[31:34]
            for cheek in [cheek_left, cheek_right]:
                x1 = min(p[0] for p in cheek) - 10
                y1 = min(p[1] for p in cheek) - 10
                x2 = max(p[0] for p in cheek) + 10
                y2 = max(p[1] for p in cheek) + 10

                cheek_region = img.crop((x1, y1, x2, y2))
                cheek_region = cheek_region.filter(ImageFilter.UnsharpMask(radius=1, percent=120))
                img.paste(cheek_region, (x1, y1, x2, y2))

            # 增强虹膜细节
            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            for eye in [left_eye, right_eye]:
                x1 = min(p[0] for p in eye) - 3
                y1 = min(p[1] for p in eye) - 3
                x2 = max(p[0] for p in eye) + 3
                y2 = max(p[1] for p in eye) + 3

                eye_region = img.crop((x1, y1, x2, y2))
                eye_region = eye_region.filter(ImageFilter.SHARPEN)
                img.paste(eye_region, (x1, y1, x2, y2))
        else:
            # 检测失败时增强中心区域
            h, w = img.height, img.width
            x1, y1 = max(0, w//3), max(0, h//3)
            x2, y2 = min(w, 2*w//3), min(h, 2*h//3)
            region = img.crop((x1, y1, x2, y2))
            region = region.filter(ImageFilter.UnsharpMask(radius=1, percent=120))
            img.paste(region, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_simulate_universal_fake_artifacts(img, detector, predictor):
    """模拟所有伪造类型共有的伪影"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            # 模拟边缘不连续（所有伪造类型共有特征）
            if random.random() < 0.3:
                jawline = landmarks[0:17]
                draw = ImageDraw.Draw(img)
                for i in range(len(jawline) - 1):
                    if random.random() < 0.25:
                        offset = random.randint(-2, 2)
                        draw.line(
                            [(jawline[i][0] + offset, jawline[i][1] + offset),
                             (jawline[i + 1][0] + offset, jawline[i + 1][1] + offset)],
                            width=1,
                            fill=(255, 255, 255, 30)
                        )

            # 模拟眼睛区域异常（所有伪造类型共有特征）
            if random.random() < 0.3:
                left_eye = landmarks[36:42]
                right_eye = landmarks[42:48]
                for eye in [left_eye, right_eye]:
                    x1 = min(p[0] for p in eye) - 5
                    y1 = min(p[1] for p in eye) - 5
                    x2 = max(p[0] for p in eye) + 5
                    y2 = max(p[1] for p in eye) + 5

                    eye_region = img.crop((x1, y1, x2, y2))
                    if random.random() < 0.5:
                        eye_region = eye_region.filter(ImageFilter.GaussianBlur(radius=random.uniform(1, 1.8)))
                    else:
                        eye_region = F.adjust_hue(eye_region, random.uniform(-0.05, 0.05))
                    img.paste(eye_region, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_enhance_eye_mouth_regions(img, detector, predictor):
    """增强眼睛和嘴巴区域的真实特征细节"""
    try:
        img_np = np.array(img)
        dets = detector(img_np, 1)
        if dets:
            face = dets[0]
            shape = predictor(img_np, face)
            landmarks = [(p.x, p.y) for p in shape.parts()]

            left_eye = landmarks[36:42]
            right_eye = landmarks[42:48]
            mouth = landmarks[48:68]

            for region in [left_eye, right_eye, mouth]:
                x1 = min(p[0] for p in region) - 3
                y1 = min(p[1] for p in region) - 3
                x2 = max(p[0] for p in region) + 3
                y2 = max(p[1] for p in region) + 3

                roi = img.crop((x1, y1, x2, y2))
                roi = F.adjust_contrast(roi, 1.1)
                roi = roi.filter(ImageFilter.SHARPEN)
                img.paste(roi, (x1, y1, x2, y2))
    except Exception as e:
        pass
    return img


def func_enhance_frequency_features(img, label):
    """增强频域特征，突出真实与伪造的差异"""
    try:
        img_np = np.array(img).astype(np.float32)
        img_np = img_np / 255.0
        
        # 对每个通道进行傅里叶变换
        enhanced_channels = []
        for c in range(3):
            channel = img_np[:, :, c]
            
            # 傅里叶变换
            fft = np.fft.fft2(channel)
            fft_shift = np.fft.fftshift(fft)
            
            # 高频区域掩码（中心为低频，边缘为高频）
            h, w = channel.shape
            h_center, w_center = h // 2, w // 2
            mask = np.ones((h, w), dtype=np.float32)
            mask[h_center-15:h_center+15, w_center-15:w_center+15] = 0.7  # 削弱低频
            
            # 真实样本增强高频纹理，伪造样本增强高频异常
            if label == 0:  # 真实样本
                fft_shift *= (1 + 0.2 * mask)  # 增强高频纹理
            else:  # 伪造样本
                fft_shift += 0.03 * np.random.randn(*fft_shift.shape) * mask  # 添加高频噪声
            
            # 逆变换回空间域
            fft_inv = np.fft.ifftshift(fft_shift)
            channel_enhanced = np.fft.ifft2(fft_inv).real
            enhanced_channels.append(channel_enhanced)
        
        # 合并通道并转换回图像格式
        img_enhanced = np.stack(enhanced_channels, axis=2)
        img_enhanced = np.clip(img_enhanced * 255, 0, 255).astype(np.uint8)
        return Image.fromarray(img_enhanced)
    except Exception as e:
        return img


def clamp_image(x):
    """限制图像张量范围"""
    return torch.clamp(x, min=-5.0, max=5.0)


# 数据集类
class DeepFakeDataset(Dataset):
    def __init__(self,
                 root_paths,
                 mode='train',
                 split='train',
                 samples=None,
                 resize_size=(224, 224),
                 pretrain_mode=False,
                 real_ratio=0.7,
                 hard_sample_ratio=0.3):
        super(DeepFakeDataset, self).__init__()
        self.mode = mode
        self.split = split
        self.resize_size = resize_size
        self.root_paths = root_paths
        self.pretrain_mode = pretrain_mode
        self.real_ratio = real_ratio
        self.hard_sample_ratio = hard_sample_ratio

        # dlib模型路径
        self.predictor_path = os.path.abspath("shape_predictor_68_face_landmarks.dat")
        self.detector = None  # 延迟初始化
        self.predictor = None

        # 检查预测器文件是否存在
        if not os.path.exists(self.predictor_path):
            raise FileNotFoundError(f"未找到dlib预测器文件，请确保路径正确：{self.predictor_path}")

        # 检查所有数据文件夹
        required_folders = ['FAKE', 'REAL']
        for root_path in root_paths:
            for folder in required_folders:
                folder_path = os.path.join(root_path, folder)
                if not os.path.exists(folder_path):
                    raise ValueError(f"数据文件夹不存在: {folder_path}")

        # 加载所有数据集的样本
        self.full_samples = []
        for root_path in root_paths:
            for label_str in ['REAL', 'FAKE']:
                label = 0 if label_str == 'REAL' else 1  # 0:真实，1:伪造
                label_folder = os.path.join(root_path, label_str)
                for subfolder in os.listdir(label_folder):
                    subfolder_path = os.path.join(label_folder, subfolder)
                    if not os.path.isdir(subfolder_path):
                        continue
                    # 收集图像文件
                    image_files = [
                        os.path.join(subfolder_path, f)
                        for f in os.listdir(subfolder_path)
                        if f.lower().endswith(('.jpg', '.png', '.jpeg', '.bmp', '.gif'))
                    ]
                    for img_file in image_files:
                        self.full_samples.append({
                            'image_path': img_file,
                            'label': label,
                            'source': root_path
                        })

        if not self.full_samples:
            raise ValueError(f"在 {root_paths} 中未找到任何图像文件")

        # 样本处理逻辑
        if samples is not None:
            self.samples = samples
        else:
            # 预训练模式：高比例真实样本
            if self.pretrain_mode and self.mode == 'train' and self.split == 'train':
                real_samples = [s for s in self.full_samples if s['label'] == 0]
                fake_samples = [s for s in self.full_samples if s['label'] == 1]

                if not real_samples or not fake_samples:
                    raise ValueError("预训练模式需要同时包含真实样本和伪造样本")

                # 按比例计算样本数量
                target_real = int(self.real_ratio * len(self.full_samples))
                target_fake = len(self.full_samples) - target_real

                # 采样（优先保证真实样本多样性）
                selected_real = real_samples[:min(target_real, len(real_samples))]
                selected_fake = fake_samples[:min(target_fake, len(fake_samples))]

                # 样本不足时补充
                if len(selected_real) < target_real:
                    selected_real += random.choices(real_samples, k=target_real - len(selected_real))
                if len(selected_fake) < target_fake:
                    selected_fake += random.choices(fake_samples, k=target_fake - len(selected_fake))

                self.samples = selected_real + selected_fake
                random.shuffle(self.samples)

            # 普通训练模式：平衡样本但保留真实样本主导
            else:
                if self.mode == 'train' and self.split == 'train':
                    real_samples = [s for s in self.full_samples if s['label'] == 0]
                    fake_samples = [s for s in self.full_samples if s['label'] == 1]
                    # 控制伪造样本数量不超过真实样本
                    target_fake_count = min(len(fake_samples), len(real_samples))
                    self.samples = real_samples + random.sample(fake_samples, target_fake_count)
                    random.shuffle(self.samples)

                # 分割训练集和验证集
                if self.mode == 'train':
                    train_samples, val_samples = train_test_split(
                        self.full_samples,
                        test_size=0.2,
                        random_state=42,
                        stratify=[s['label'] for s in self.full_samples]
                    )
                    self.samples = train_samples if self.split == 'train' else val_samples
                else:
                    self.samples = self.full_samples

        # 添加labels属性（加速真实样本筛选）
        self.labels = [s['label'] for s in self.samples]

        # 初始化增强函数（绑定参数）
        self.enhance_facial = partial(func_enhance_facial_regions, detector=self.detector)
        self.enhance_real_texture = partial(func_enhance_real_texture,
                                            detector=self.detector,
                                            predictor=self.predictor)
        self.simulate_artifact = partial(func_simulate_universal_fake_artifacts,
                                         detector=self.detector,
                                         predictor=self.predictor)
        self.enhance_eye_mouth = partial(func_enhance_eye_mouth_regions,
                                         detector=self.detector,
                                         predictor=self.predictor)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        # 多进程安全的dlib模型初始化
        if self.detector is None or self.predictor is None:
            try:
                # 每个进程单独初始化，避免多进程冲突
                self.detector = dlib.get_frontal_face_detector()
                self.predictor = dlib.shape_predictor(self.predictor_path)
            except Exception as e:
                # 初始化失败时禁用增强（避免程序崩溃）
                self.detector = None
                self.predictor = None
                print(f"警告：dlib模型初始化失败，禁用面部增强: {e}")

        sample = self.samples[idx]
        image_path = sample['image_path']
        label = sample['label']

        try:
            image = Image.open(image_path).convert('RGB')
        except Exception as e:
            # 加载失败时使用随机备用样本
            fallback_idx = random.randint(0, len(self.samples) - 1)
            fallback_sample = self.samples[fallback_idx]
            image = Image.open(fallback_sample['image_path']).convert('RGB')
            label = fallback_sample['label']
            print(f"警告：图像 {image_path} 加载失败，使用备用样本: {fallback_sample['image_path']}")

        # 分样本类型应用差异化增强
        if self.mode == 'train':
            # 真实样本：强化真实特征多样性和细节
            if label == 0:
                transform = transforms.Compose([
                    transforms.Resize((self.resize_size[0] + 32, self.resize_size[1] + 32)),
                    transforms.RandomCrop(self.resize_size),
                    transforms.RandomApply([transforms.Lambda(self.enhance_facial)], p=0.8),
                    transforms.RandomApply([transforms.Lambda(self.enhance_real_texture)], p=0.7),
                    transforms.RandomApply([transforms.Lambda(self.enhance_eye_mouth)], p=0.7),
                    transforms.RandomApply([transforms.Lambda(lambda x: func_enhance_frequency_features(x, label))], p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=(-15, 15)),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.Lambda(clamp_image)
                ])

            # 伪造样本：适度增强
            else:
                transform = transforms.Compose([
                    transforms.Resize((self.resize_size[0] + 32, self.resize_size[1] + 32)),
                    transforms.RandomCrop(self.resize_size),
                    transforms.RandomApply([transforms.Lambda(self.enhance_facial)], p=0.5),
                    transforms.RandomApply([transforms.Lambda(func_enhance_edges)], p=0.4),
                    transforms.RandomApply([transforms.Lambda(self.simulate_artifact)], p=0.3),
                    transforms.RandomApply([transforms.Lambda(lambda x: func_enhance_frequency_features(x, label))], p=0.5),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.RandomRotation(degrees=(-10, 10)),
                    transforms.ColorJitter(brightness=0.15, contrast=0.15),
                    transforms.ToTensor(),
                    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
                    transforms.Lambda(clamp_image)
                ])
            image = transform(image)
        else:
            # 测试/验证模式：仅基础预处理
            transform = transforms.Compose([
                transforms.Resize(self.resize_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
            image = transform(image)

        return image, label


# 数据加载函数
def get_pretrain_loader(root_paths,
                        batch_size,
                        resize_size=(224, 224),
                        real_ratio=0.7,
                        hard_sample_ratio=0.3):
    """获取预训练数据加载器（高比例真实样本）"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size,
        pretrain_mode=True,
        real_ratio=real_ratio,
        hard_sample_ratio=hard_sample_ratio
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )


def get_train_loader(root_paths,
                     batch_size,
                     resize_size=(224, 224),
                     hard_sample_ratio=0.3):
    """获取普通训练数据加载器"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size,
        pretrain_mode=False,
        hard_sample_ratio=hard_sample_ratio
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=8,
        pin_memory=True
    )


def get_valid_loader(root_paths,
                     batch_size,
                     resize_size=(224, 224)):
    """获取验证集数据加载器"""
    full_dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='train',
        resize_size=resize_size
    )
    _, val_samples = train_test_split(
        full_dataset.samples,
        test_size=0.2,
        random_state=42,
        stratify=full_dataset.labels  # 用预存的labels加速分层抽样
    )
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='train',
        split='val',
        samples=val_samples,
        resize_size=resize_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )


def get_test_loader(root_paths,
                    batch_size,
                    resize_size=(224, 224)):
    """获取测试集数据加载器（支持多测试集）"""
    dataset = DeepFakeDataset(
        root_paths=root_paths,
        mode='test',
        resize_size=resize_size
    )
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=8,
        pin_memory=True
    )


# 测试代码
if __name__ == "__main__":
    try:
        # 测试预训练加载器（高比例真实样本）
        pretrain_loader = get_pretrain_loader(
            root_paths=[
                "F:/STAR/dataSet/DataSets_image/Deepfakes",
                "F:/STAR/dataSet/DataSets_image/Face2Face"
            ],
            batch_size=16,
            real_ratio=0.7
        )
        print(f"预训练数据集样本数: {len(pretrain_loader.dataset)}")

        # 验证labels属性是否生效
        dataset = pretrain_loader.dataset
        print(f"labels属性长度: {len(dataset.labels)}（应与样本数一致）")
        real_count = sum(1 for l in dataset.labels if l == 0)
        fake_count = len(dataset.labels) - real_count
        print(f"预训练集真实样本比例: {real_count / len(dataset.labels):.2f}（应接近0.7）")

        # 测试批次加载
        images, labels = next(iter(pretrain_loader))
        print(f"批次形状: 图像{images.shape}, 标签{labels.shape}")

        # 测试测试加载器（多路径支持）
        test_loader = get_test_loader(
            root_paths=["F:/STAR/dataSet/DataSets_image/Face2Face"],
            batch_size=8
        )
        print(f"测试数据集样本数: {len(test_loader.dataset)}")

        print("数据集测试通过")
    except Exception as e:
        print(f"数据集测试失败: {str(e)}")
