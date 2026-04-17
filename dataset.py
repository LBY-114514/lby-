import os
import torch
import random
import hashlib
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms
from datetime import datetime


class AIGCDataset(Dataset):
    """AIGC内容数据集（支持图像类AIGC内容）"""
    def __init__(self, data_dir, img_size=32, watermark_len=128):
        self.data_dir = data_dir
        self.img_size = img_size
        self.watermark_len = watermark_len
        
        # 获取所有图像路径
        self.img_paths = []
        for ext in ['*.png', '*.jpg', '*.jpeg']:
            self.img_paths.extend([
                os.path.join(root, f) 
                for root, _, files in os.walk(data_dir)
                for f in files if f.lower().endswith(ext.split('.')[-1])
            ])
        
        if not self.img_paths:
            raise ValueError(f"未在{data_dir}找到图像文件")
        
        # 数据增强（适配AIGC内容特点）
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(degrees=(-15, 15)),
            transforms.ColorJitter(brightness=0.2, contrast=0.2),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])
        ])
        
        # 固定盐值（保证同内容水印一致性）
        self.salt = "aigc_watermark_2025"
        self.fixed_timestamp = datetime.now().strftime("%Y%m%d")

    def __len__(self):
        return len(self.img_paths)

    def generate_watermark(self, content_id):
        """生成与AIGC内容绑定的唯一水印"""
        # 基于内容ID（路径哈希）生成唯一水印
        hash_obj = hashlib.sha256((content_id + self.salt).encode())
        hash_str = hash_obj.hexdigest()
        
        # 水印结构：时间戳_内容标识_随机后缀（适配科创项目溯源需求）
        watermark_str = f"{self.fixed_timestamp}_{hash_str[:8]}_{random.randint(1000, 9999)}"
        
        # 转为二进制张量
        binary = []
        for c in watermark_str:
            binary.extend([int(bit) for bit in bin(ord(c))[2:].zfill(8)])
        
        # 调整长度
        if len(binary) > self.watermark_len:
            binary = binary[:self.watermark_len]
        else:
            binary += [0] * (self.watermark_len - len(binary))
        
        return torch.tensor(binary, dtype=torch.float32)

    def __getitem__(self, idx):
        img_path = self.img_paths[idx]
        image = Image.open(img_path).convert("RGB")
        image = self.transform(image)
        
        # 用图像路径作为唯一标识生成水印
        watermark = self.generate_watermark(img_path)
        
        return {
            "content": image,
            "watermark": watermark,
            "path": img_path
        }
