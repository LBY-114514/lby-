import os
import torch
import torch.nn as nn  
import torch.optim as optim
from torch.utils.data import DataLoader, Dataset
import torch.nn.functional as F
from tqdm import tqdm
from torchvision import transforms
from torchvision.models import vgg16
import pickle
import numpy as np

from model import WatermarkEmbedder, WatermarkExtractor  # 导入模型


# 配置参数（修改为CIFAR-10适配）
class Config:
    # CIFAR-10数据集路径（你的本地路径）
    cifar10_path = "C:/Users/30268/Desktop/cifar-10-python/cifar-10-batches-py"
    model_save_dir = "saved_models"
    img_size = 32  # CIFAR-10图像尺寸正好是32×32，无需修改
    watermark_len = 128
    batch_size = 64
    epochs = 50
    lr = 3e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # 损失权重
    recon_weight = 0.5
    percep_weight = 0.3
    watermark_weight = 0.2


# 自定义CIFAR-10数据集加载器
class CIFAR10Dataset(Dataset):
    def __init__(self, data_path, train=True, transform=None):
        self.transform = transform
        self.images = []
        self.labels = []
        
        # 加载训练集或测试集
        if train:
            # 训练集包含data_batch_1到data_batch_5
            for i in range(1, 6):
                batch_path = os.path.join(data_path, f"data_batch_{i}")
                with open(batch_path, 'rb') as f:
                    batch = pickle.load(f, encoding='latin1')  # CIFAR-10用latin1编码
                    self.images.extend(batch['data'])
                    self.labels.extend(batch['labels'])
        else:
            # 测试集是test_batch
            test_path = os.path.join(data_path, "test_batch")
            with open(test_path, 'rb') as f:
                batch = pickle.load(f, encoding='latin1')
                self.images = batch['data']
                self.labels = batch['labels']
        
        # 转换图像格式：CIFAR-10的data是(10000, 3072)，需转为(3, 32, 32)
        self.images = np.array(self.images).reshape(-1, 3, 32, 32)
        self.images = self.images.transpose(0, 2, 3, 1)  # 转为(样本数, 32, 32, 3)，便于后续处理

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        # 获取图像并转换为PIL格式
        img = self.images[idx]
        img = img.astype(np.uint8)
        img = transforms.ToPILImage()(img)
        
        # 应用预处理
        if self.transform:
            img = self.transform(img)
        
        # 生成随机水印（0/1二进制）
        watermark = torch.randint(0, 2, (Config.watermark_len,), dtype=torch.float32)
        
        return {
            "content": img,  # 图像张量
            "watermark": watermark  # 水印张量
        }


class PerceptualLoss(nn.Module):
    """保持原有的感知损失计算"""
    def __init__(self):
        super().__init__()
        vgg = vgg16(pretrained=True).features[:10]
        self.features = nn.Sequential(*vgg).eval()
        for param in self.features.parameters():
            param.requires_grad = False
        
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def forward(self, x, y):
        x_norm = self.normalize(x)
        y_norm = self.normalize(y)
        x_feat = self.features(x_norm)
        y_feat = self.features(y_norm)
        return F.mse_loss(x_feat, y_feat)


def train():
    os.makedirs(Config.model_save_dir, exist_ok=True)
    
    # 图像预处理（无需Resize，因为CIFAR-10已是32×32）
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5])  # 归一化到[-1,1]
    ])
    
    # 加载CIFAR-10训练集
    train_dataset = CIFAR10Dataset(
        data_path=Config.cifar10_path,
        train=True,
        transform=transform
    )
    dataloader = DataLoader(
        train_dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=0  #  Windows系统建议设为0，避免多线程问题
    )
    print(f"CIFAR-10训练集加载完成，共{len(train_dataset)}个样本")

    # 初始化模型
    embedder = WatermarkEmbedder(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)
    
    extractor = WatermarkExtractor(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)

    # 损失函数和优化器
    mse_loss = torch.nn.MSELoss()
    perceptual_loss = PerceptualLoss().to(Config.device)
    optimizer = optim.Adam(
        list(embedder.parameters()) + list(extractor.parameters()),
        lr=Config.lr
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=Config.epochs)

    # 训练循环
    embedder.train()
    extractor.train()
    for epoch in range(Config.epochs):
        total_loss = 0.0
        total_recon_loss = 0.0
        total_percep_loss = 0.0
        total_watermark_loss = 0.0
        
        with tqdm(dataloader, unit="batch") as pbar:
            pbar.set_description(f"Epoch {epoch+1}/{Config.epochs}")
            
            for batch_idx, batch in enumerate(pbar):
                aigc_content = batch["content"].to(Config.device)
                watermark = batch["watermark"].to(Config.device)
                
                # 前向传播
                watermarked_content = embedder(aigc_content, watermark)
                extracted_watermark = extractor(watermarked_content)
                
                # 计算损失
                recon_loss = mse_loss(watermarked_content, aigc_content)
                percep_loss = perceptual_loss(
                    (watermarked_content + 1) / 2,
                    (aigc_content + 1) / 2
                )
                watermark_loss = mse_loss(extracted_watermark, watermark)
                
                # 总损失
                loss = (Config.recon_weight * recon_loss +
                        Config.percep_weight * percep_loss +
                        Config.watermark_weight * watermark_loss)
                
                # 反向传播
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                # 累计损失
                total_loss += loss.item()
                total_recon_loss += recon_loss.item()
                total_percep_loss += percep_loss.item()
                total_watermark_loss += watermark_loss.item()
                
                pbar.set_postfix({
                    "总损失": f"{loss.item():.6f}",
                    "重构损失": f"{recon_loss.item():.6f}",
                    "感知损失": f"{percep_loss.item():.6f}",
                    "水印损失": f"{watermark_loss.item():.6f}"
                })

        scheduler.step()
        
        # 打印 epoch 总结
        avg_loss = total_loss / len(dataloader)
        avg_recon_loss = total_recon_loss / len(dataloader)
        avg_percep_loss = total_percep_loss / len(dataloader)
        avg_watermark_loss = total_watermark_loss / len(dataloader)
        print(f"\nEpoch {epoch+1} 总结:")
        print(f"平均总损失: {avg_loss:.6f}")
        print(f"平均重构损失: {avg_recon_loss:.6f}")
        print(f"平均感知损失: {avg_percep_loss:.6f}")
        print(f"平均水印损失: {avg_watermark_loss:.6f}\n")

        # 保存模型
        if (epoch + 1) % 5 == 0:
            embedder_path = os.path.join(Config.model_save_dir, f"embedder_epoch_{epoch+1}.pth")
            extractor_path = os.path.join(Config.model_save_dir, f"extractor_epoch_{epoch+1}.pth")
            torch.save(embedder.state_dict(), embedder_path)
            torch.save(extractor.state_dict(), extractor_path)
            print(f"模型已保存至: {embedder_path} 和 {extractor_path}")

    # 保存最终模型
    final_embedder_path = os.path.join(Config.model_save_dir, "embedder_final.pth")
    final_extractor_path = os.path.join(Config.model_save_dir, "extractor_final.pth")
    torch.save(embedder.state_dict(), final_embedder_path)
    torch.save(extractor.state_dict(), final_extractor_path)
    print(f"最终模型已保存至: {final_embedder_path} 和 {final_extractor_path}")


if __name__ == "__main__":
    train()
