import os
import torch.nn as nn  
from torchvision import transforms
import torch
import torch.optim as optim
from torch.utils.data import DataLoader
import torch.nn.functional as F
from tqdm import tqdm
from torchvision.models import vgg16  # 用VGG16替代LPIPS计算感知损失

from model import WatermarkEmbedder, WatermarkExtractor  # 新增提取器导入
from dataset import AIGCDataset


# 配置参数
class Config:
    data_dir = "sd_images"  # AIGC内容数据集目录
    model_save_dir = "saved_models"
    img_size = 32
    watermark_len = 128
    batch_size = 64
    epochs = 50
    lr = 3e-4
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log_interval = 100  # 每100批次打印一次日志
    # 损失权重
    recon_weight = 0.5       # 图像重构损失权重
    percep_weight = 0.3      # 感知损失权重
    watermark_weight = 0.2   # 水印提取损失权重


class PerceptualLoss(nn.Module):
    """用VGG16特征替代LPIPS的感知损失"""
    def __init__(self):
        super().__init__()
        # 加载预训练VGG16，取前10层提取特征
        vgg = vgg16(pretrained=True).features[:10]
        self.features = nn.Sequential(*vgg).eval()
        # 冻结参数
        for param in self.features.parameters():
            param.requires_grad = False
        
        # 图像归一化（VGG训练时的均值和标准差）
        self.normalize = transforms.Normalize(
            mean=[0.485, 0.456, 0.406],
            std=[0.229, 0.224, 0.225]
        )

    def forward(self, x, y):
        # 归一化输入
        x_norm = self.normalize(x)
        y_norm = self.normalize(y)
        
        # 提取特征
        x_feat = self.features(x_norm)
        y_feat = self.features(y_norm)
        
        # 计算特征MSE
        return F.mse_loss(x_feat, y_feat)


def train():
    # 创建保存目录
    os.makedirs(Config.model_save_dir, exist_ok=True)
    
    # 初始化数据集和加载器
    dataset = AIGCDataset(
        data_dir=Config.data_dir,
        img_size=Config.img_size,
        watermark_len=Config.watermark_len
    )
    dataloader = DataLoader(
        dataset,
        batch_size=Config.batch_size,
        shuffle=True,
        num_workers=0
    )
    print(f"数据集加载完成，共{len(dataset)}个样本")

    # 初始化模型（嵌入器+提取器）
    embedder = WatermarkEmbedder(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)
    
    extractor = WatermarkExtractor(
        watermark_len=Config.watermark_len,
        img_size=Config.img_size
    ).to(Config.device)

    # 损失函数
    mse_loss = torch.nn.MSELoss()  # 图像重构损失/水印提取损失
    perceptual_loss = PerceptualLoss().to(Config.device)  # 感知损失

    # 优化器（联合训练两个模型）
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
                watermarked_content = embedder(aigc_content, watermark)  # 嵌入水印
                extracted_watermark = extractor(watermarked_content)     # 提取水印
                
                # 计算损失
                recon_loss = mse_loss(watermarked_content, aigc_content)  # 图像重构损失
                percep_loss = perceptual_loss(
                    (watermarked_content + 1) / 2,  # 转换到[0,1]范围
                    (aigc_content + 1) / 2
                )
                watermark_loss = mse_loss(extracted_watermark, watermark)  # 水印提取损失
                
                # 总损失（加权求和）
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
                
                # 日志输出
                pbar.set_postfix({
                    "总损失": f"{loss.item():.6f}",
                    "重构损失": f"{recon_loss.item():.6f}",
                    "感知损失": f"{percep_loss.item():.6f}",
                    "水印损失": f"{watermark_loss.item():.6f}"
                })

        # 每轮结束后更新学习率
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
            embedder_path = os.path.join(
                Config.model_save_dir,
                f"embedder_epoch_{epoch+1}.pth"
            )
            extractor_path = os.path.join(
                Config.model_save_dir,
                f"extractor_epoch_{epoch+1}.pth"
            )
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